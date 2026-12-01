"""
Beliefs about how a child moves relative to its parent before it is observed, such as
the hinge or the sliding direction a semantic digital twin expects, and how much they
count against the observations.
"""

from __future__ import annotations

# %% Imports
from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import numpy.typing as npt

from semantic_digital_twin.articulation_estimation import screw_motion_least_squares
from semantic_digital_twin.articulation_estimation.uncertainty import (
    UncertaintyCalibration,
)


# %% The prior
@dataclass(kw_only=True)
class ArticulationPrior(ABC):
    """
    A belief about the screw axis of a motion, as normally distributed residuals of the
    axis against it whose cost grows only logarithmically beyond :attr:`robust_scale`
    standard deviations, so that observations can overrule a belief that is wrong.
    """

    direction: npt.NDArray[np.float64]
    """
    The unit direction of the axis a revolute connection turns about, or the one a
    prismatic connection slides along, in the parent frame.
    """

    direction_standard_deviation: float
    """
    The spread of :attr:`direction`, in rad.
    """

    robust_scale: float = 5.0
    """
    The residual, in standard deviations, beyond which the prior's cost grows only
    logarithmically.
    """

    @property
    @abstractmethod
    def is_revolute(self) -> bool:
        """
        Whether the belief is a revolute connection rather than a prismatic one.
        """

    @property
    @abstractmethod
    def axis_point(self) -> npt.NDArray[np.float64]:
        """
        A point on the axis a revolute connection turns about, in the parent frame; zero
        for a prismatic connection, whose axis has no place.
        """

    @property
    @abstractmethod
    def standard_deviations(self) -> npt.NDArray[np.float64]:
        """
        The spreads of the direction in rad, of the line in m, of the pitch in m/rad and
        of the rotation per meter of sliding in rad/m, shape (4,).
        """

    @property
    @abstractmethod
    def calibration(self) -> UncertaintyCalibration:
        """
        How much more a fit of this kind of motion errs than its covariance predicts,
        see :meth:`weight`.
        """

    @property
    @abstractmethod
    def screw_axis_entries(self) -> npt.NDArray[np.float64]:
        """
        The screw axis the belief expects, its rotation then its translation per unit of
        position.
        """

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
            self.tangent_basis,
            self.standard_deviations,
            child_point,
            self.robust_scale,
        )

    def weight(self, *, standardized_errors: npt.NDArray[np.float64]) -> float:
        """
        :param standardized_errors: The errors of a fit to the observations, shape (n,
            6), in the order observed.
        :return: The factor on the prior's cost that makes it count as much as it would
            against observations whose errors were independent and as small as assumed:
            the errors' correlation time times :attr:`UncertaintyCalibration.covariance_factor`.
        """
        return (
            screw_motion_least_squares.correlation_time(standardized_errors)
            * self.calibration.covariance_factor
        )


@dataclass(kw_only=True)
class RevolutePrior(ArticulationPrior):
    """
    The belief that the child turns about a line, with little advance along it.
    """

    point: npt.NDArray[np.float64]
    """
    A point on the line, in the parent frame.
    """

    line_standard_deviation: float
    """
    The spread of the line perpendicular to it, in m.
    """

    pitch_standard_deviation: float = 0.005
    """
    The spread of the advance along the line per radian around zero, in m/rad.
    """

    @property
    def is_revolute(self) -> bool:
        return True

    @property
    def axis_point(self) -> npt.NDArray[np.float64]:
        return self.point

    @property
    def standard_deviations(self) -> npt.NDArray[np.float64]:
        return np.array(
            [
                self.direction_standard_deviation,
                self.line_standard_deviation,
                self.pitch_standard_deviation,
                1.0,
            ]
        )

    @property
    def calibration(self) -> UncertaintyCalibration:
        return UncertaintyCalibration.axis_line_on_motion_capture()

    @property
    def screw_axis_entries(self) -> npt.NDArray[np.float64]:
        return np.concatenate([self.direction, np.cross(self.point, self.direction)])


@dataclass(kw_only=True)
class PrismaticPrior(ArticulationPrior):
    """
    The belief that the child slides along a direction without turning.
    """

    rotation_rate_standard_deviation: float = 0.5
    """
    The spread of the child's rotation per meter of sliding around zero, in rad/m.
    """

    @property
    def is_revolute(self) -> bool:
        return False

    @property
    def axis_point(self) -> npt.NDArray[np.float64]:
        return np.zeros(3)

    @property
    def standard_deviations(self) -> npt.NDArray[np.float64]:
        return np.array(
            [
                self.direction_standard_deviation,
                1.0,
                1.0,
                self.rotation_rate_standard_deviation,
            ]
        )

    @property
    def calibration(self) -> UncertaintyCalibration:
        return UncertaintyCalibration.sliding_direction_on_motion_capture()

    @property
    def screw_axis_entries(self) -> npt.NDArray[np.float64]:
        return np.concatenate([np.zeros(3), self.direction])
