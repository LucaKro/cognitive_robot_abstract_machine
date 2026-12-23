"""
Observed poses of a child relative to its parent, and the noise they carry.
"""

from __future__ import annotations

# %% Imports
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy.spatial.transform import Rotation
from typing_extensions import Self

from krrood.patterns.classproperty import classproperty
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from semantic_digital_twin.articulation_estimation import screw_motion_least_squares
from semantic_digital_twin.articulation_estimation.exceptions import (
    InvalidStandardDeviationError,
    NotHomogeneousTransformationError,
    TooFewObservationsError,
)


# %% Observed poses
@dataclass(kw_only=True)
class PoseObservations:
    """
    Poses of a child relative to its parent, in the order they were observed.

    Consecutive poses are less than half a revolution apart, so that the rotation
    between them is unambiguous.
    """

    parent_T_child_stack: npt.NDArray[np.float64]
    """
    One homogeneous transformation matrix per observation, stacked to shape (n, 4, 4).

    A copy of the given poses, with each last row set to exactly [0, 0, 0, 1], as
    :class:`scipy.spatial.transform.RigidTransform` requires.
    """

    def __post_init__(self) -> None:
        """
        :raises TooFewObservationsError: if fewer than
            :attr:`required_observation_count` poses are given.
        :raises NotHomogeneousTransformationError: if the last row of a pose is not
            [0, 0, 0, 1], to within :func:`numpy.isclose`'s default tolerance.
        """
        if len(self.parent_T_child_stack) < self.required_observation_count:
            raise TooFewObservationsError(
                observation_count=len(self.parent_T_child_stack),
                required_observation_count=self.required_observation_count,
            )
        homogeneous_row = np.array([0.0, 0.0, 0.0, 1.0])
        inexact_indices = np.flatnonzero(
            ~np.all(
                np.isclose(self.parent_T_child_stack[:, 3], homogeneous_row), axis=1
            )
        )
        if len(inexact_indices) > 0:
            raise NotHomogeneousTransformationError(
                observation_indices=inexact_indices.tolist()
            )
        self.parent_T_child_stack = np.array(self.parent_T_child_stack, dtype=float)
        self.parent_T_child_stack[:, 3] = homogeneous_row

    @classproperty
    def required_observation_count(cls) -> int:
        """
        The fewest poses that can show whether the child moves.
        """
        return 2

    @classmethod
    def from_transformations(
        cls, *, transformations: list[HomogeneousTransformationMatrix3Dimensional]
    ) -> Self:
        """
        :param transformations: The observed poses of the child relative to its parent.
        :return: The observations of those poses.
        """
        return cls(
            parent_T_child_stack=np.stack(
                [transformation.to_np() for transformation in transformations]
            )
        )

    @property
    def displacements_between_observations(self) -> npt.NDArray[np.float64]:
        """
        The step to each observation from the one before, stacked to shape (n - 1, 4, 4).

        Each is the transformation in the parent frame between the two poses.
        """
        return self.parent_T_child_stack[1:] @ np.linalg.inv(
            self.parent_T_child_stack[:-1]
        )


# %% Observation noise
@dataclass(kw_only=True, eq=False)
class ObservationNoise:
    """
    How far an observed pose may lie from the true one, as independent normal errors.

    An infinite orientation standard deviation marks an axis whose orientation is not
    observed, such as the axis a grasp turns freely about: one such axis, or all three.
    """

    position_standard_deviation: float
    """
    The standard deviation of each coordinate of an observed position, in meters.
    """

    orientation_standard_deviations: npt.NDArray[np.float64]
    """
    The standard deviation of each component of the rotation vector between the true
    orientation and an observed one, in radians, along the x, y and z axes of the
    child's frame, shape (3,).
    """

    def __post_init__(self) -> None:
        """
        :raises InvalidStandardDeviationError: if a standard deviation is negative or
            not a number, the position's is infinite, there are not three orientation
            standard deviations, or exactly two of them are infinite.
        """
        self.orientation_standard_deviations = np.array(
            self.orientation_standard_deviations, dtype=float
        ).ravel()
        deviations = np.append(
            self.orientation_standard_deviations, self.position_standard_deviation
        )
        if (
            len(self.orientation_standard_deviations) != 3
            or not np.all(deviations >= 0.0)
            or not np.isfinite(self.position_standard_deviation)
            or np.sum(np.isinf(self.orientation_standard_deviations)) == 2
        ):
            raise InvalidStandardDeviationError(standard_deviations=deviations.tolist())

    def __eq__(self, other: object) -> bool:
        """
        :return: Whether ``other`` is noise with the same standard deviations.
        """
        if not isinstance(other, ObservationNoise):
            return NotImplemented
        return self.position_standard_deviation == (
            other.position_standard_deviation
        ) and np.array_equal(
            self.orientation_standard_deviations, other.orientation_standard_deviations
        )

    @classmethod
    def isotropic(
        cls,
        *,
        position_standard_deviation: float,
        orientation_standard_deviation: float,
    ) -> Self:
        """
        :param orientation_standard_deviation: The standard deviation of the
            orientation about every axis.
        :return: The noise with the same orientation standard deviation about each axis.
        """
        return cls(
            position_standard_deviation=position_standard_deviation,
            orientation_standard_deviations=np.full(3, orientation_standard_deviation),
        )

    @classproperty
    def unobserved_orientation_scale(cls) -> float:
        """
        The standard deviation in radians an unobserved orientation counts as in
        :attr:`finite_orientation_standard_deviations`.
        """
        return 1.0

    @property
    def observes_every_orientation_axis(self) -> bool:
        """
        Whether the orientation about each axis of the child's frame is observed.
        """
        return bool(np.all(np.isfinite(self.orientation_standard_deviations)))

    def compute_unobserved_rotation_twists(
        self, *, parent_T_child: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        """
        :param parent_T_child: A pose of the child, shape (4, 4).
        :return: The twists in the parent frame that turn that pose about each axis of
            the child whose orientation is not observed, through the child's origin,
            shape (k, 6) with the rotation first.
        """
        directions = parent_T_child[:3, :3][
            :, ~np.isfinite(self.orientation_standard_deviations)
        ].T
        return np.hstack(
            [directions, np.cross(parent_T_child[:3, 3], directions)]
        ).reshape(-1, 6)

    @property
    def finite_orientation_standard_deviations(self) -> npt.NDArray[np.float64]:
        """
        The :attr:`orientation_standard_deviations`, an unobserved one counting as
        :attr:`unobserved_orientation_scale`, shape (3,).
        """
        return np.where(
            np.isfinite(self.orientation_standard_deviations),
            self.orientation_standard_deviations,
            self.unobserved_orientation_scale,
        )

    @property
    def exponential_coordinate_standard_deviations(self) -> npt.NDArray[np.float64]:
        """
        The standard deviations in the order of the exponential coordinates of a
        displacement in the parent frame: three times the largest of
        :attr:`finite_orientation_standard_deviations` for the rotation vector, then
        three times that of the position.
        """
        return np.repeat(
            [
                np.max(self.finite_orientation_standard_deviations),
                self.position_standard_deviation,
            ],
            3,
        )

    def standardized_pose_errors(
        self,
        *,
        observed_stack: npt.NDArray[np.float64],
        predicted_stack: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """
        :param observed_stack: The observed poses, stacked to shape (n, 4, 4).
        :param predicted_stack: The poses a model predicts for the same observations,
            stacked the same way.
        :return: The position and orientation errors of each observation, each divided
            by its standard deviation, flattened to :math:`6 n` numbers; the orientation
            errors as :func:`~semantic_digital_twin.articulation_estimation.screw_motion_least_squares.predict_errors`
            states them.
        """
        position_errors = observed_stack[:, :3, 3] - predicted_stack[:, :3, 3]
        relative = Rotation.from_matrix(predicted_stack[:, :3, :3]).inv() * (
            Rotation.from_matrix(observed_stack[:, :3, :3])
        )
        free_axis = screw_motion_least_squares.find_free_orientation_axis(
            self.orientation_standard_deviations
        )
        orientation_errors = (
            relative.as_rotvec() / self.orientation_standard_deviations
            if free_axis < 0
            else screw_motion_least_squares.compute_free_axis_orientation_errors(
                relative.as_matrix(), self.orientation_standard_deviations, free_axis
            )
        )
        return np.concatenate(
            [position_errors / self.position_standard_deviation, orientation_errors],
            axis=1,
        ).ravel()
