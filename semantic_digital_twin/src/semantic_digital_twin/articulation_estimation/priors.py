"""
Beliefs about how a child moves relative to its parent before it is observed, such as
the hinge or the sliding direction a semantic digital twin expects, and how much they
count against the observations.
"""

from __future__ import annotations

# %% Imports
from dataclasses import dataclass, replace
from functools import cached_property

import numpy as np
import numpy.typing as npt
from krrood_spatial_math.spatial_types import ScrewAxis, Vector3Dimensional
from typing_extensions import Self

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
    along, in rad; infinite for a belief in the kind of motion alone, whose direction is
    equally likely on the half sphere.
    """

    line_standard_deviation: float
    """
    The spread of the line the child turns about, perpendicular to it, in m; unused if
    it does not turn.

    With a free direction, the spread of the line around the child's point.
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

    @classmethod
    def from_kind(
        cls,
        *,
        turns: bool,
        line_standard_deviation: float = 2.0,
        pitch_standard_deviation: float = 0.001,
        rotation_rate_standard_deviation: float = 0.02,
    ) -> Self:
        """
        :param turns: Whether the child is believed to turn without advancing, rather
            than to slide.
        :return: A belief in that kind of motion with a free direction and, if the child
            turns, a line within ``line_standard_deviation`` of the child's point.
        """
        return cls(
            screw_axis=ScrewAxis(
                rotation_per_unit_position=Vector3Dimensional(0.0, 0.0, float(turns)),
                translation_per_unit_position=Vector3Dimensional(
                    0.0, 0.0, float(not turns)
                ),
            ),
            direction_standard_deviation=np.inf,
            line_standard_deviation=line_standard_deviation,
            pitch_standard_deviation=pitch_standard_deviation,
            rotation_rate_standard_deviation=rotation_rate_standard_deviation,
        )

    @property
    def has_free_direction(self) -> bool:
        """
        Whether the belief states only the kind of motion, not its direction.
        """
        return bool(np.isinf(self.direction_standard_deviation))

    def nearest_axis_of_its_kind(
        self,
        *,
        screw_axis_entries: npt.NDArray[np.float64],
        child_point: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """
        :param screw_axis_entries: A screw axis, its rotation then its translation.
        :param child_point: The child's position.
        :return: The normalized axis of the believed kind closest to it: without its
            advance along the line if the child turns, else the motion of the child's
            point alone.
        """
        rotation, translation = screw_axis_entries[:3], screw_axis_entries[3:]
        if self.is_revolute:
            squared_rate = rotation @ rotation
            return np.concatenate(
                [
                    rotation,
                    translation - rotation * (rotation @ translation) / squared_rate,
                ]
            ) / np.sqrt(squared_rate)
        velocity = translation + np.cross(rotation, child_point)
        return np.concatenate([np.zeros(3), velocity]) / np.linalg.norm(velocity)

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
        if not self.has_free_direction:
            return LinearizedPriorResiduals(
                residuals=residuals, jacobian=jacobian, robust_scale=self.robust_scale
            )
        nearest = self.nearest_axis_of_its_kind(
            screw_axis_entries=screw_axis_entries, child_point=child_point
        )
        agreeing = replace(
            self,
            screw_axis=ScrewAxis(
                rotation_per_unit_position=Vector3Dimensional(*nearest[:3]),
                translation_per_unit_position=Vector3Dimensional(*nearest[3:]),
            ),
            direction_standard_deviation=1.0,
        )
        return LinearizedPriorResiduals(
            residuals=residuals,
            jacobian=jacobian,
            robust_scale=self.robust_scale,
            normalization_jacobian=np.vstack(
                [
                    agreeing.linearized_residuals(
                        screw_axis_entries=screw_axis_entries, child_point=child_point
                    ).jacobian[:2],
                    jacobian[2:],
                ]
            ),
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

    normalization_jacobian: npt.NDArray[np.float64] | None = None
    """
    The derivatives :attr:`log_normalization` counts, shape (5, 6), if they differ from
    :attr:`jacobian`: for a free direction, those of a belief one radian wide that
    agrees with the axis's direction, as a direction equally likely on the half sphere
    has that density.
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
        jacobian = (
            self.jacobian
            if self.normalization_jacobian is None
            else self.normalization_jacobian
        )
        return float(np.sum(np.log(np.linalg.svd(jacobian, compute_uv=False))))
