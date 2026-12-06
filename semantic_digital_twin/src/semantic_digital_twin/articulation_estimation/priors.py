"""
Beliefs about how a child moves relative to its parent before it is observed, such as
the hinge or the sliding direction a semantic digital twin expects, and how much they
count against the observations.
"""

from __future__ import annotations

# %% Imports
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import numpy.typing as npt
from krrood_spatial_math.spatial_types import ScrewAxis

from semantic_digital_twin.articulation_estimation import screw_motion_least_squares
from semantic_digital_twin.exceptions import UnnormalizedScrewAxisError


# %% The prior
@dataclass(kw_only=True)
class ArticulationPrior:
    """
    A belief about the screw axis of a motion, as normally distributed residuals of the
    axis against :attr:`screw_axis` whose cost grows only logarithmically beyond
    :attr:`robust_scale` standard deviations, so that observations can overrule it.
    """

    screw_axis: ScrewAxis
    """
    The screw axis the child is believed to move along, in the parent frame and
    normalized like a
    :class:`~semantic_digital_twin.world_description.connections.ScrewAxisConnection`'s.
    """

    direction_standard_deviation: float
    """
    The spread of the direction the child turns about or, if it does not turn, slides
    along, in rad.
    """

    line_standard_deviation: float
    """
    The spread of the line the child turns about, perpendicular to it, in m; unused if
    it does not turn.
    """

    pitch_standard_deviation: float
    """
    The spread of the advance along the line per radian, in m/rad; unused if the child
    does not turn.
    """

    rotation_rate_standard_deviation: float
    """
    How much a sliding child may turn, per meter of sliding, in rad/m; unused if it
    turns.

    It is what keeps a belief in a slide from becoming a hinge far away.
    """

    robust_scale: float = 5.0
    """
    The residual, in standard deviations, beyond which the prior's cost grows only
    logarithmically, so that a belief the observations overrule costs little more.
    """

    def __post_init__(self) -> None:
        """
        :raises UnnormalizedScrewAxisError: if :attr:`screw_axis` is not normalized.
        """
        if not self.screw_axis.is_normalized:
            raise UnnormalizedScrewAxisError(screw_axis=self.screw_axis)

    @cached_property
    def screw_axis_entries(self) -> npt.NDArray[np.float64]:
        """
        The entries of :attr:`screw_axis`, its rotation then its translation per unit of
        position.
        """
        return np.asarray(self.screw_axis.to_np(), dtype=np.float64).ravel()[:6]

    @cached_property
    def is_revolute(self) -> bool:
        """
        Whether the child is believed to turn, about a line with any pitch, rather than
        only to slide.
        """
        return bool(self.screw_axis.turns_body())

    @cached_property
    def direction(self) -> npt.NDArray[np.float64]:
        """
        The unit direction the child turns about or, if it does not turn, slides along.
        """
        rotation, translation = self.screw_axis_entries[:3], self.screw_axis_entries[3:]
        if self.is_revolute:
            return rotation / np.linalg.norm(rotation)
        return translation / np.linalg.norm(translation)

    @cached_property
    def axis_point(self) -> npt.NDArray[np.float64]:
        """
        The point of the line the child turns about that is closest to the origin; zero
        if it does not turn, as its axis then has no line.
        """
        if not self.is_revolute:
            return np.zeros(3)
        rotation, translation = self.screw_axis_entries[:3], self.screw_axis_entries[3:]
        return np.cross(rotation, translation) / (rotation @ rotation)

    @cached_property
    def pitch(self) -> float:
        """
        The advance along the line per radian, in m/rad; zero if the child does not
        turn.
        """
        if not self.is_revolute:
            return 0.0
        rotation, translation = self.screw_axis_entries[:3], self.screw_axis_entries[3:]
        return float(rotation @ translation / (rotation @ rotation))

    @property
    def standard_deviations(self) -> npt.NDArray[np.float64]:
        """
        The spreads of the direction in rad, of the line in m, of the pitch in m/rad and
        of the rotation per meter of sliding in rad/m.
        """
        return np.array(
            [
                self.direction_standard_deviation,
                self.line_standard_deviation,
                self.pitch_standard_deviation,
                self.rotation_rate_standard_deviation,
            ]
        )

    @cached_property
    def tangent_basis(self) -> npt.NDArray[np.float64]:
        """
        Two unit vectors perpendicular to :attr:`direction` and to each other, shape (2,
        3), along which the residuals of the direction and the line are measured.
        """
        helper = np.eye(3)[np.argmin(np.abs(self.direction))]
        first = np.cross(self.direction, helper)
        first /= np.linalg.norm(first)
        return np.stack([first, np.cross(self.direction, first)])

    def cost(
        self,
        *,
        screw_axis_entries: npt.NDArray[np.float64],
        child_point: npt.NDArray[np.float64],
    ) -> float:
        """
        :param screw_axis_entries: A screw axis, its rotation then its translation.
        :param child_point: The child's position the residuals are stated at.
        :return: The summed Cauchy cost of the axis's residuals against the belief.
        """
        return screw_motion_least_squares.prior_cost(
            screw_axis_entries,
            self.is_revolute,
            self.direction,
            self.axis_point,
            self.pitch,
            self.tangent_basis,
            self.standard_deviations,
            child_point,
            self.robust_scale,
        )

    def linearized_residuals(
        self,
        *,
        screw_axis_entries: npt.NDArray[np.float64],
        child_point: npt.NDArray[np.float64],
    ) -> LinearizedPriorResiduals:
        """
        :param screw_axis_entries: A screw axis, its rotation then its translation.
        :param child_point: The child's position the residuals are stated at.
        :return: The axis's residuals against the belief and their derivatives.
        """
        residuals = np.empty(5)
        jacobian = np.empty((5, 6))
        screw_motion_least_squares.linearize_prior(
            np.asarray(screw_axis_entries, dtype=np.float64),
            self.is_revolute,
            self.direction,
            self.axis_point,
            self.pitch,
            self.tangent_basis,
            self.standard_deviations,
            np.asarray(child_point, dtype=np.float64),
            residuals,
            jacobian,
        )
        return LinearizedPriorResiduals(
            residuals=residuals, jacobian=jacobian, robust_scale=self.robust_scale
        )


# %% The prior near an axis
@dataclass(kw_only=True)
class LinearizedPriorResiduals:
    """
    The residuals of a screw axis against an :class:`ArticulationPrior` and their
    derivatives by its entries.
    """

    residuals: npt.NDArray[np.float64]
    """
    The five residuals, in standard deviations, shape (5,).
    """

    jacobian: npt.NDArray[np.float64]
    """
    Their derivatives by the rotation then the translation of the axis, shape (5, 6).
    """

    robust_scale: float
    """
    The prior's :attr:`ArticulationPrior.robust_scale`.
    """

    @property
    def cost(self) -> float:
        """
        The prior's Cauchy cost of the residuals.
        """
        return float(
            np.sum(
                0.5
                * self.robust_scale**2
                * np.log1p((self.residuals / self.robust_scale) ** 2)
            )
        )

    @property
    def cost_hessian(self) -> npt.NDArray[np.float64]:
        """
        The Gauss-Newton curvature of :attr:`cost` by the axis entries, with the Cauchy
        loss's iteratively reweighted curvature, shape (6, 6).
        """
        reweighting = 1 / (1 + (self.residuals / self.robust_scale) ** 2)
        return self.jacobian.T @ (reweighting[:, None] * self.jacobian)

    @property
    def log_normalization(self) -> float:
        """
        Half the log determinant of :math:`J^T J` over the five changes of the axis
        that change a residual: the log of the factor that turns the residuals' density
        into the density of the axis.
        """
        return float(np.sum(np.log(np.linalg.svd(self.jacobian, compute_uv=False))))
