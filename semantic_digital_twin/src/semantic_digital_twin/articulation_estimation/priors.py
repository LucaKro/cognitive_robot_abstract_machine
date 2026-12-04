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
from typing_extensions import Self
from krrood_spatial_math.spatial_types import ScrewAxis

from semantic_digital_twin.articulation_estimation import screw_motion_least_squares
from semantic_digital_twin.articulation_estimation.uncertainty import (
    ErrorCorrelation,
    EstimatedErrorCorrelation,
)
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

    line_standard_deviation: float = 0.05
    """
    The spread of the line the child turns about, perpendicular to it, in m; unused if
    it does not turn.
    """

    pitch_standard_deviation: float = 0.005
    """
    The spread of the advance along the line per radian, in m/rad; unused if the child
    does not turn.
    """

    rotation_rate_standard_deviation: float = 0.15
    """
    The spread of the child's rotation per meter of sliding around zero, in rad/m;
    unused if it turns.

    On the RBO dataset, 0.15 predicted slides better than 0.5.
    """

    robust_scale: float = 5.0
    """
    The residual, in standard deviations, beyond which the prior's cost grows only
    logarithmically.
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


# %% How much a prior counts
@dataclass(kw_only=True)
class PriorWeight:
    """
    The factor on a prior's cost that makes it count against the observations as it
    would against independent observations whose errors were as small as assumed.
    """

    error_correlation: ErrorCorrelation
    """
    How the errors of consecutive observations are correlated.
    """

    covariance_factor: float
    """
    How much more a fit of real recordings errs than its covariance predicts.
    """

    @classmethod
    def motion_capture(cls) -> Self:
        """
        :return: The weight chosen on the RBO dataset's motion capture: the correlation
            time estimated from the errors, times 10. Among competing beliefs, a factor
            of 30 or more made a belief 10° and 10 cm off pull the fit away.
        """
        return cls(
            error_correlation=EstimatedErrorCorrelation(), covariance_factor=10.0
        )

    def weight(self, *, standardized_errors: npt.NDArray[np.float64]) -> float:
        """
        :param standardized_errors: The errors of a fit to the observations, shape (n,
            6), in the order observed.
        :return: Their correlation time times :attr:`covariance_factor`.
        """
        return (
            self.error_correlation.correlation_time(errors=standardized_errors)
            * self.covariance_factor
        )
