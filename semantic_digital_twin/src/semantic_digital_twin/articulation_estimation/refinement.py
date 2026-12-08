"""
The refinement of a motion along a screw axis by robust least squares, optionally pulled
towards a prior on its axis: damped Gauss-Newton steps that solve for the shared pose
and screw axis first and then for each position on its own.
"""

from __future__ import annotations

# %% Imports
from dataclasses import dataclass, replace

import numpy as np
import numpy.typing as npt
from typing_extensions import TYPE_CHECKING, Self

from semantic_digital_twin.articulation_estimation import screw_motion_least_squares
from semantic_digital_twin.articulation_estimation.observations import (
    ObservationNoise,
    PoseObservations,
)

if TYPE_CHECKING:
    from semantic_digital_twin.articulation_estimation.fits import (
        ScrewMotionParameters,
    )
    from semantic_digital_twin.articulation_estimation.priors import (
        ArticulationPrior,
    )


# %% The robust loss
@dataclass(kw_only=True)
class SoftL1Loss:
    r"""
    The cost :math:`c(r) = s^2 (\sqrt{1 + (r / s)^2} - 1)` of an error :math:`r`:
    about :math:`r^2 / 2` for small errors and growing only linearly beyond the scale
    :math:`s`, so that a few outliers do not dominate the sum.
    """

    scale: float
    """
    The error :math:`s` beyond which the cost grows only linearly.
    """

    def costs(self, *, errors: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """
        :param errors: The errors.
        :return: The cost of each.
        """
        return screw_motion_least_squares.soft_l1_cost(errors, self.scale)

    def slopes(self, *, errors: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        r"""
        :param errors: The errors.
        :return: The derivative :math:`c'(r) = r / \sqrt{1 + (r / s)^2}` at each.
        """
        return screw_motion_least_squares.soft_l1_slope(errors, self.scale)

    def curvatures(self, *, errors: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        r"""
        :param errors: The errors.
        :return: The second derivative :math:`c''(r) = (1 + (r / s)^2)^{-3/2}` at each,
            always positive.
        """
        return screw_motion_least_squares.soft_l1_curvature(errors, self.scale)


# %% The Gauss-Newton equations
@dataclass(kw_only=True)
class NormalEquations:
    r"""
    The Gauss-Newton equations of the summed loss, in blocks: the twelve shared numbers
    :math:`a` and the positions :math:`p`, of which each error depends on one only.

    .. math::
        \begin{bmatrix} H_{aa} & H_{ap} \\ H_{ap}^T & H_{pp} \end{bmatrix}
        \begin{bmatrix} \delta a \\ \delta p \end{bmatrix} =
        -\begin{bmatrix} g_a \\ g_p \end{bmatrix}

    with :math:`H_{pp}` diagonal, so that a step costs time linear in the observations.
    """

    shared_hessian: npt.NDArray[np.float64]
    """
    :math:`H_{aa}`, shape (12, 12).
    """

    shared_gradient: npt.NDArray[np.float64]
    """
    :math:`g_a`, shape (12,).
    """

    position_hessians: npt.NDArray[np.float64]
    """
    The diagonal of :math:`H_{pp}`, shape (n,).
    """

    coupling: npt.NDArray[np.float64]
    """
    :math:`H_{ap}`, shape (12, n).
    """

    position_gradients: npt.NDArray[np.float64]
    """
    :math:`g_p`, shape (n,).
    """

    @property
    def reduced_hessian(self) -> npt.NDArray[np.float64]:
        r"""
        The Schur complement :math:`H_{aa} - H_{ap} H_{pp}^{-1} H_{ap}^T`, shape (12, 12):
        the equations of the shared numbers with each position solved for.
        """
        eliminated_hessian = np.empty((12, 12))
        screw_motion_least_squares.eliminate_positions(
            self.coupling,
            self.position_hessians,
            self.position_gradients,
            eliminated_hessian,
            np.empty(12),
        )
        return self.shared_hessian - eliminated_hessian


# %% Linearized errors
@dataclass(kw_only=True)
class LinearizedPoseErrors:
    """
    The standardized errors of each observation and their derivatives, see
    :meth:`ScrewMotionParameters.linearized_errors`.
    """

    errors: npt.NDArray[np.float64]
    """
    The position and then the orientation errors of each observation, shape (n, 6).
    """

    shared_jacobians: npt.NDArray[np.float64]
    """
    The derivatives of each observation's errors by the twist that moves the pose at
    position zero in the parent frame and then by the screw axis entries, the twelve
    numbers every observation depends on, shape (n, 6, 12).
    """

    position_jacobians: npt.NDArray[np.float64]
    """
    The derivatives of each observation's errors by its own position, shape (n, 6).
    """

    normal_equations: NormalEquations
    """
    The Gauss-Newton equations of the summed loss of these errors.
    """

    @property
    def reference_pose_jacobians(self) -> npt.NDArray[np.float64]:
        """
        The derivatives by the twist of the pose at position zero, shape (n, 6, 6).
        """
        return self.shared_jacobians[:, :, :6]

    @property
    def screw_axis_jacobians(self) -> npt.NDArray[np.float64]:
        """
        The derivatives by the screw axis entries, shape (n, 6, 6).
        """
        return self.shared_jacobians[:, :, 6:]


# %% The refinement
@dataclass(kw_only=True)
class ScrewMotionRefinement:
    """
    Levenberg-Marquardt on the summed :class:`SoftL1Loss` of the standardized errors,
    plus :attr:`prior_weight` times the robust cost of the screw axis against
    :attr:`prior`.

    All positions are free; after each step the motion is reparametrized to the first
    position zero and a screw axis of unit length, which changes no prediction.
    """

    observations: PoseObservations
    """
    The poses the motion explains.
    """

    noise: ObservationNoise
    """
    The noise the observations carry.
    """

    loss: SoftL1Loss
    """
    The loss of each standardized error.
    """

    prior: ArticulationPrior | None = None
    """
    The belief about the screw axis the refinement is pulled towards, if any.
    """

    prior_weight: float = 0.0
    """
    The factor on the prior's cost: the correlation time of the observations' errors.
    """

    relative_cost_tolerance: float = 1e-8
    """
    The refinement stops once a step lowers the cost by less than this fraction.
    """

    screening_iteration_count: int = 10
    """
    The steps :meth:`refine_lowest` takes from each start before it goes on with only
    the lowest.
    """

    maximum_iteration_count: int = 1000
    """
    The most steps :meth:`refine_lowest` takes from the lowest start, whether or not it
    converged.
    """

    initial_damping: float = 1e-3
    """
    The damping of the first step.
    """

    damping_decrease: float = 3.0
    """
    The factor the damping shrinks by after a step that lowered the cost.
    """

    damping_increase: float = 4.0
    """
    The factor the damping grows by after a step that did not.
    """

    smallest_damping: float = 1e-10
    """
    The damping never shrinks below this, which keeps the equations solvable although
    the free positions leave the motion's parametrization ambiguous.
    """

    largest_damping: float = 1e12
    """
    Once no step with up to this damping lowers the cost, the refinement has converged.
    """

    def refine_lowest(
        self, *, starts: list[ScrewMotionParameters]
    ) -> ScrewMotionParameters:
        """
        :param starts: The motions to start from.
        :return: The refinement of the start that is lowest after
            :attr:`screening_iteration_count` steps each: different starts can end in
            different minima.
        """
        screened = [
            self.refine(
                parameters=start, iteration_count=self.screening_iteration_count
            )
            for start in starts
        ]
        return self.refine(
            parameters=min(
                screened, key=lambda parameters: self.summed_loss(parameters=parameters)
            ),
            iteration_count=self.maximum_iteration_count,
        )

    def refine(
        self, *, parameters: ScrewMotionParameters, iteration_count: int
    ) -> ScrewMotionParameters:
        """
        :param parameters: The motion to start from.
        :param iteration_count: The most steps to take.
        :return: The motion at which the refinement stopped, with the first position
            zero, the last not negative, the screw axis entries, divided by
            :attr:`ObservationNoise.exponential_coordinate_standard_deviations`, of
            length one, and at most half a revolution between consecutive positions.
        """
        refined = self.take_damped_steps(
            parameters=parameters, iteration_count=iteration_count
        )
        within_half_a_revolution = refined.copy_with_steps_within_half_a_revolution()
        if np.array_equal(within_half_a_revolution.positions, refined.positions):
            return refined
        return self.take_damped_steps(
            parameters=within_half_a_revolution, iteration_count=iteration_count
        ).copy_with_steps_within_half_a_revolution()

    def take_damped_steps(
        self, *, parameters: ScrewMotionParameters, iteration_count: int
    ) -> ScrewMotionParameters:
        """
        :param parameters: The motion to start from.
        :param iteration_count: The most steps to take.
        :return: The motion at which the damped steps stopped, normalized as
            :meth:`refine` returns it but with any number of revolutions between
            consecutive positions.
        """
        reference, positions, screw_axis, _ = screw_motion_least_squares.refine(
            self.observations.parent_T_child_stack,
            parameters.reference_parent_T_child,
            parameters.positions,
            parameters.screw_axis_entries,
            self.noise.position_standard_deviation,
            self.noise.orientation_standard_deviations,
            self.noise.exponential_coordinate_standard_deviations,
            self.loss.scale,
            iteration_count,
            self.relative_cost_tolerance,
            self.initial_damping,
            self.damping_decrease,
            self.damping_increase,
            self.smallest_damping,
            self.largest_damping,
            *self.prior_term.to_tuple(),
        )
        return replace(
            parameters,
            reference_parent_T_child=reference,
            positions=positions,
            screw_axis_entries=screw_axis,
        )

    def summed_loss(self, *, parameters: ScrewMotionParameters) -> float:
        """
        :param parameters: A motion.
        :return: The summed loss of its standardized errors, plus :attr:`prior_weight`
            times the prior's cost.
        """
        return screw_motion_least_squares.summed_cost(
            self.observations.parent_T_child_stack,
            parameters.reference_parent_T_child,
            parameters.positions,
            parameters.screw_axis_entries,
            self.noise.position_standard_deviation,
            self.noise.orientation_standard_deviations,
            self.loss.scale,
            *self.prior_term.to_tuple(),
        )

    @property
    def prior_term(self) -> PriorTerm:
        """
        The prior's part of the summed loss, stated at the child's first observed
        position.
        """
        child_point = self.observations.parent_T_child_stack[0, :3, 3]
        if self.prior is None:
            return PriorTerm.absent(child_point=child_point)
        return PriorTerm(
            is_present=True,
            is_revolute=self.prior.is_revolute,
            direction=self.prior.direction,
            axis_point=self.prior.axis_point,
            pitch=self.prior.pitch,
            tangent_basis=self.prior.tangent_basis,
            standard_deviations=self.prior.standard_deviations,
            child_point=child_point,
            robust_scale=self.prior.robust_scale,
            weight=self.prior_weight,
        )


# %% The prior's part of the loss
@dataclass(kw_only=True)
class PriorTerm:
    """
    The numbers of a prior's part of the summed loss, see :func:`~semantic_digital_twin.

    articulation_estimation.screw_motion_least_squares.prior_cost`.
    """

    is_present: bool
    """
    Whether the loss has a prior's part at all.
    """

    is_revolute: bool
    """
    See :attr:`ArticulationPrior.is_revolute`.
    """

    direction: npt.NDArray[np.float64]
    """
    See :attr:`ArticulationPrior.direction`.
    """

    axis_point: npt.NDArray[np.float64]
    """
    See :attr:`ArticulationPrior.axis_point`.
    """

    pitch: float
    """
    See :attr:`ArticulationPrior.pitch`.
    """

    tangent_basis: npt.NDArray[np.float64]
    """
    See :attr:`ArticulationPrior.tangent_basis`.
    """

    standard_deviations: npt.NDArray[np.float64]
    """
    See :attr:`ArticulationPrior.standard_deviations`.
    """

    child_point: npt.NDArray[np.float64]
    """
    The point of the child whose motion the prior's residuals compare, in the parent
    frame.
    """

    robust_scale: float
    """
    See :attr:`ArticulationPrior.robust_scale`.
    """

    weight: float
    """
    The factor on the prior's cost.
    """

    @classmethod
    def absent(cls, *, child_point: npt.NDArray[np.float64]) -> Self:
        """
        :param child_point: The child's first observed position.
        :return: The part of a loss without a prior, which adds nothing.
        """
        return cls(
            is_present=False,
            is_revolute=False,
            direction=np.zeros(3),
            axis_point=np.zeros(3),
            pitch=0.0,
            tangent_basis=np.zeros((2, 3)),
            standard_deviations=np.ones(4),
            child_point=child_point,
            robust_scale=1.0,
            weight=0.0,
        )

    def to_tuple(
        self,
    ) -> tuple[
        bool,
        bool,
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        float,
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        float,
        float,
    ]:
        """
        :return: The numbers in the order the compiled functions of
            :mod:`~semantic_digital_twin.articulation_estimation.screw_motion_least_squares`
            take them, which accept no keywords.
        """
        return (
            self.is_present,
            self.is_revolute,
            self.direction,
            self.axis_point,
            self.pitch,
            self.tangent_basis,
            self.standard_deviations,
            self.child_point,
            self.robust_scale,
            self.weight,
        )
