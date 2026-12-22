"""
The uncertainty of a fitted screw motion: the covariance of the numbers all observations
share, with errors correlated over time, and of the axis it describes.

It follows from the observations alone and is too small for a real joint, which is not
an exact screw.
"""

from __future__ import annotations

# %% Imports
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace

import numpy as np
import numpy.typing as npt
from typing_extensions import Self

from semantic_digital_twin.articulation_estimation.exceptions import (
    TooFewObservationsForUncertaintyError,
)
from semantic_digital_twin.articulation_estimation import screw_motion_least_squares
from semantic_digital_twin.articulation_estimation.observations import ObservationNoise
from semantic_digital_twin.articulation_estimation.refinement import (
    LinearizedPoseErrors,
    SoftL1Loss,
)


# %% Vectors
@dataclass(kw_only=True)
class Vector3Stack:
    """
    Vectors of three entries, stacked along the last axis to shape (..., 3).
    """

    entries: npt.NDArray[np.float64]
    """
    The vectors.
    """

    @property
    def skew_symmetric_matrices(self) -> npt.NDArray[np.float64]:
        r"""
        The matrix :math:`a^\wedge` of each vector :math:`a`, with
        :math:`a^\wedge x = a \times x`, stacked to shape (..., 3, 3).
        """
        x, y, z = np.moveaxis(self.entries, -1, 0)
        zero = np.zeros_like(x)
        return np.stack(
            [
                np.stack([zero, -z, y], axis=-1),
                np.stack([z, zero, -x], axis=-1),
                np.stack([-y, x, zero], axis=-1),
            ],
            axis=-2,
        )


# %% How the errors of consecutive observations are correlated
@dataclass(kw_only=True)
class ErrorCorrelation(ABC):
    """
    How many consecutive observations carry about as much as one independent
    observation: a property of the sensor, or estimated from a fit's errors.
    """

    @abstractmethod
    def correlation_time(self, *, errors: npt.NDArray[np.float64]) -> float:
        """
        :param errors: A fit's errors in the order the observations were made, shape
            (n, 6).
        :return: The correlation time, at least one, in observations.
        """

    @abstractmethod
    def convert_to_stride(self, *, stride: int) -> ErrorCorrelation:
        """
        :return: The correlation of the errors of every ``stride``-th observation.
        """


@dataclass(kw_only=True)
class ModelErrorCorrelation(ABC):
    """
    How long the errors of a :class:`ModelError` stay correlated over a run.
    """

    @abstractmethod
    def run_correlation_time(self, *, stride: int, used_count: int) -> float:
        """
        :param stride: The stride of the used observations.
        :param used_count: How many observations of the run are used so far.
        :return: The correlation time, at least one, in observations at ``stride``.
        """


@dataclass(kw_only=True)
class ConstantErrorCorrelation(ModelErrorCorrelation):
    """
    Errors that stay the same for a whole run, such as an offset every pose shares: all
    observations used so far carry about as much as one.
    """

    def run_correlation_time(self, *, stride: int, used_count: int) -> float:
        return float(max(used_count, 1))


@dataclass(kw_only=True)
class EstimatedErrorCorrelation(ErrorCorrelation):
    r"""
    The correlation time :math:`\tau = (1 + \phi) / (1 - \phi)` were each error correlated
    with the one before by :math:`\phi`, the errors' correlation at lag one. It is too
    short for errors that stay correlated much longer than from one observation to the
    next, or that drift slowly.
    """

    def correlation_time(self, *, errors: npt.NDArray[np.float64]) -> float:
        return screw_motion_least_squares.correlation_time(errors)

    def convert_to_stride(self, *, stride: int) -> Self:
        return self


@dataclass(kw_only=True)
class KnownErrorCorrelation(ErrorCorrelation, ModelErrorCorrelation):
    """
    The correlation of the sensor's noise, measured where nothing moves, and the rate at
    which the observations arrive.
    """

    correlation_seconds: float
    """
    How long the sensor's noise stays correlated: the summed autocorrelation, in
    seconds.
    """

    observation_rate: float
    """
    How many observations arrive per second.
    """

    def correlation_time(self, *, errors: npt.NDArray[np.float64]) -> float:
        return self.correlation_observations

    @property
    def correlation_observations(self) -> float:
        """
        The correlation time, at least one, in observations.
        """
        return max(self.correlation_seconds * self.observation_rate, 1.0)

    def convert_to_stride(self, *, stride: int) -> Self:
        return replace(self, observation_rate=self.observation_rate / stride)

    def run_correlation_time(self, *, stride: int, used_count: int) -> float:
        return self.convert_to_stride(stride=stride).correlation_observations

    @classmethod
    def motion_capture_at_100_hz(cls) -> Self:
        """
        :return: The correlation of the motion capture of the RBO dataset at 100 Hz,
            measured by the variance of one-second means in the 27 stretches of at least
            4 s before a part starts to move: a median of 0.18 s for positions and 0.20 s
            for orientations.
        """
        return cls(correlation_seconds=0.2, observation_rate=100.0)


# %% How far a real joint strays from a screw motion
@dataclass(kw_only=True)
class ModelError:
    """
    How far a real joint strays from any screw motion, such as a drawer wobbling in a
    hand: errors that add to the sensor's noise and stay correlated far longer, so that
    a fit learns much less from them than from as many independent errors.
    """

    standard_deviations: ObservationNoise
    """
    The spread of the errors at each observation.
    """

    error_correlation: ModelErrorCorrelation
    """
    How long the errors stay correlated.
    """

    def noise_added_to(
        self,
        *,
        noise: ObservationNoise,
        noise_correlation_time: float,
        stride: int,
        used_count: int,
    ) -> ObservationNoise:
        r"""
        :param noise: The sensor's noise.
        :param noise_correlation_time: How long it stays correlated, in observations at
            ``stride``, by which a fit tempers its loss.
        :param used_count: How many observations of the run are used so far.
        :return: The noise :math:`\sigma` with :math:`\sigma^2 \tau = \sigma_n^2 \tau +
            \sigma_m^2 \tau_m` for this error's correlation time :math:`\tau_m` at
            ``stride``: the variance of the used errors' mean, tempered the same way.
            Each orientation axis adds on its own, and one the sensor does not observe
            stays unobserved.
        """
        ratio = (
            self.error_correlation.run_correlation_time(
                stride=stride, used_count=used_count
            )
            / noise_correlation_time
        )
        return ObservationNoise(
            position_standard_deviation=float(
                np.hypot(
                    noise.position_standard_deviation,
                    np.sqrt(ratio)
                    * self.standard_deviations.position_standard_deviation,
                )
            ),
            orientation_standard_deviations=np.hypot(
                noise.orientation_standard_deviations,
                np.sqrt(ratio)
                * self.standard_deviations.orientation_standard_deviations,
            ),
        )

    @classmethod
    def none(cls) -> Self:
        """
        :return: No error: a joint that moves exactly along a screw axis.
        """
        return cls(
            standard_deviations=ObservationNoise.isotropic(
                position_standard_deviation=0.0, orientation_standard_deviation=0.0
            ),
            error_correlation=KnownErrorCorrelation(
                correlation_seconds=0.0, observation_rate=1.0
            ),
        )


# %% The covariance of the shared numbers
@dataclass(kw_only=True)
class SharedParameterCovariance:
    r"""
    The covariance of the twist of the pose at position zero and of the screw axis change at
    a fit: :attr:`independent_covariance_matrix`, the M-estimator's sandwich, which does not
    rely on the assumed noise, times the errors' :attr:`correlation_time`.
    """

    error_correlation: ErrorCorrelation
    """
    How the errors of consecutive observations are correlated.
    """

    linearized_errors: LinearizedPoseErrors
    """
    The errors and their derivatives at the fit, in the order the observations were
    made.
    """

    loss: SoftL1Loss
    """
    The loss the fit minimized.
    """

    screw_axis_entries: npt.NDArray[np.float64]
    """
    The fitted screw axis entries, which give the directions in which the fit's numbers
    can move without changing any prediction.
    """

    unobserved_rotation_twists: npt.NDArray[np.float64] = field(
        default_factory=lambda: np.zeros((0, 6))
    )
    """
    The twists of the pose at position zero about the axes of the child whose
    orientation is not observed, shape (k, 6), see
    :meth:`ObservationNoise.compute_unobserved_rotation_twists`.
    """

    @property
    def unobservable_pose_twists(self) -> npt.NDArray[np.float64]:
        """
        The twists of the pose at position zero that change no prediction once the
        positions follow, shape (1 + k, 6): the screw axis, then the
        :attr:`unobserved_rotation_twists`.
        """
        return np.vstack([self.screw_axis_entries, self.unobserved_rotation_twists])

    @property
    def unobservable_directions(self) -> npt.NDArray[np.float64]:
        """
        An orthonormal basis, shape (12, 2 + k), of the changes of the shared numbers that
        change no prediction once the positions follow: moving the pose at position zero
        by each of the :attr:`unobservable_pose_twists`, and scaling the screw axis while
        dividing the positions by the same factor.
        """
        zero = np.zeros(6)
        directions = np.column_stack(
            [
                *(
                    np.concatenate([twist, zero])
                    for twist in self.unobservable_pose_twists
                ),
                np.concatenate([zero, self.screw_axis_entries]),
            ]
        )
        return np.linalg.qr(directions)[0]

    @property
    def profiled_scores(self) -> npt.NDArray[np.float64]:
        """
        The gradient :math:`s_i` of each observation's loss by the shared numbers once
        its position is solved for, shape (n, 12).
        """
        slopes = self.loss.slopes(errors=self.linearized_errors.errors)
        curvatures = self.loss.curvatures(errors=self.linearized_errors.errors)
        shared_jacobians = self.linearized_errors.shared_jacobians
        position_jacobians = self.linearized_errors.position_jacobians
        coupling = np.sum(
            shared_jacobians * (curvatures * position_jacobians)[:, :, None], axis=1
        )
        position_hessians = np.sum(curvatures * position_jacobians**2, axis=1)
        position_gradients = np.sum(slopes * position_jacobians, axis=1)
        return (
            np.einsum("kic,ki->kc", shared_jacobians, slopes)
            - coupling * (position_gradients / position_hessians)[:, None]
        )

    @property
    def correlation_time(self) -> float:
        """
        How many consecutive observations carry about as much as one independent
        observation, see :attr:`error_correlation`.
        """
        return self.error_correlation.correlation_time(
            errors=self.linearized_errors.errors
        )

    @property
    def reduced_hessian_pseudo_inverse(self) -> npt.NDArray[np.float64]:
        """
        :math:`H^{+}`, shape (12, 12): the inverse of :math:`H` on the changes that
        change predictions, and zero along :attr:`unobservable_directions`, in which
        :math:`H` is singular.
        """
        hessian = self.linearized_errors.normal_equations.reduced_hessian
        directions = self.unobservable_directions
        scale = np.trace(hessian) / len(hessian)
        return (
            np.linalg.inv(hessian + scale * directions @ directions.T)
            - directions @ directions.T / scale
        )

    @property
    def observable_parameter_count(self) -> int:
        """
        The number of shared numbers that change a prediction: all of them but the
        :attr:`unobservable_directions`.
        """
        return (
            self.unobservable_directions.shape[0]
            - self.unobservable_directions.shape[1]
        )

    @property
    def small_sample_factor(self) -> float:
        """
        :math:`n / (n - p)` for :math:`n` observations and :math:`p`
        :attr:`observable_parameter_count`, which corrects the sandwich for errors that
        come out smaller than the noise because the fit adapted to them.

        :raises TooFewObservationsForUncertaintyError: if :math:`n \\le p`.
        """
        count = len(self.linearized_errors.errors)
        if count <= self.observable_parameter_count:
            raise TooFewObservationsForUncertaintyError(
                observation_count=count,
                observable_parameter_count=self.observable_parameter_count,
            )
        return count / (count - self.observable_parameter_count)

    @property
    def independent_covariance_matrix(self) -> npt.NDArray[np.float64]:
        r"""
        :math:`\Sigma / \tau`, shape (12, 12): the covariance were the observations'
        errors independent, with the :attr:`small_sample_factor`.
        """
        scores = self.profiled_scores
        inverse = self.reduced_hessian_pseudo_inverse
        return self.small_sample_factor * inverse @ (scores.T @ scores) @ inverse

    @property
    def covariance_matrix(self) -> npt.NDArray[np.float64]:
        r"""
        :math:`\Sigma`, shape (12, 12): the twist of the pose at position zero in the
        parent frame, then the screw axis entries.

        Only quantities that do not change along :attr:`unobservable_directions`, such
        as the axis's line, direction or pitch, have a meaningful variance.
        """
        return self.correlation_time * self.independent_covariance_matrix

    @property
    def screw_axis_covariance_matrix(self) -> npt.NDArray[np.float64]:
        """
        The block of :attr:`covariance_matrix` of the screw axis entries, shape (6, 6).
        """
        return self.covariance_matrix[6:, 6:]


# %% The axis
def perpendicular_projection(
    *, direction: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """
    :param direction: A unit vector.
    :return: The matrix that removes the component along ``direction``, shape (3, 3).
    """
    return np.eye(3) - np.outer(direction, direction)


@dataclass(kw_only=True)
class AxisLineEstimate:
    r"""
    The line a fit turns the child about, its direction and its pitch, with their joint
    covariance: the quantities a prior on a revolute or helical connection states, which do
    not depend on how the fit scales its screw axis.
    """

    direction: npt.NDArray[np.float64]
    r"""
    The unit direction of the axis, :math:`\omega / \lVert\omega\rVert`.
    """

    point: npt.NDArray[np.float64]
    """
    The point of the axis closest to the reference point it was estimated for.
    """

    pitch: float
    r"""
    How far the child advances along the axis per radian, :math:`\omega \cdot v /
    \lVert\omega\rVert^2` in m/rad.
    """

    covariance_matrix: npt.NDArray[np.float64]
    """
    The covariance of :attr:`direction`, :attr:`point` and :attr:`pitch` in this order,
    shape (7, 7).
    """

    @classmethod
    def from_screw_axis(
        cls,
        *,
        screw_axis_entries: npt.NDArray[np.float64],
        screw_axis_covariance: npt.NDArray[np.float64],
        reference_point: npt.NDArray[np.float64],
    ) -> Self:
        """
        :param screw_axis_entries: The rotation :math:`\\omega` then the translation
            :math:`v` per unit position.
        :param screw_axis_covariance: Their covariance, shape (6, 6).
        :param reference_point: The point next to which the line's position is stated,
            such as the child's origin.
        :return: The axis's line, direction and pitch, propagated to first order.
        """
        rotation, translation = screw_axis_entries[:3], screw_axis_entries[3:]
        squared_norm = rotation @ rotation
        direction = rotation / np.sqrt(squared_norm)
        pitch = float(rotation @ translation / squared_norm)
        closest_to_origin = np.cross(rotation, translation) / squared_norm
        projection = perpendicular_projection(direction=direction)
        offset = reference_point - closest_to_origin
        point = projection @ closest_to_origin + np.outer(direction, direction) @ (
            reference_point
        )

        direction_by_rotation = projection / np.sqrt(squared_norm)
        closest_by_rotation = (
            -Vector3Stack(entries=translation).skew_symmetric_matrices
            - 2 * np.outer(closest_to_origin, rotation)
        ) / squared_norm
        closest_by_translation = (
            Vector3Stack(entries=rotation).skew_symmetric_matrices / squared_norm
        )
        jacobian = np.zeros((7, 6))
        jacobian[:3, :3] = direction_by_rotation
        jacobian[3:6, :3] = (
            projection @ closest_by_rotation
            + ((direction @ offset) * np.eye(3) + np.outer(direction, offset))
            @ direction_by_rotation
        )
        jacobian[3:6, 3:] = projection @ closest_by_translation
        jacobian[6, :3] = (translation - 2 * pitch * rotation) / squared_norm
        jacobian[6, 3:] = rotation / squared_norm

        return cls(
            direction=direction,
            point=point,
            pitch=pitch,
            covariance_matrix=jacobian @ screw_axis_covariance @ jacobian.T,
        )


@dataclass(kw_only=True)
class SlidingDirectionEstimate:
    """
    The direction in which a fit moves a point of the child, with its covariance: what a
    prior on a prismatic connection states.
    """

    direction: npt.NDArray[np.float64]
    r"""
    The unit direction of :math:`v + \omega \times p` at the point :math:`p`.
    """

    covariance_matrix: npt.NDArray[np.float64]
    """
    The covariance of :attr:`direction`, shape (3, 3).
    """

    @classmethod
    def from_screw_axis(
        cls,
        *,
        screw_axis_entries: npt.NDArray[np.float64],
        screw_axis_covariance: npt.NDArray[np.float64],
        child_point: npt.NDArray[np.float64],
    ) -> Self:
        r"""
        :param screw_axis_entries: The rotation :math:`\omega` then the translation
            :math:`v` per unit position.
        :param screw_axis_covariance: Their covariance, shape (6, 6).
        :param child_point: The point :math:`p` of the child whose motion is meant, such
            as its origin: once the fit turns at all, each point moves differently.
        :return: The sliding direction, propagated to first order.
        """
        velocity = screw_axis_entries[3:] + np.cross(
            screw_axis_entries[:3], child_point
        )
        speed = np.linalg.norm(velocity)
        direction = velocity / speed
        projection = perpendicular_projection(direction=direction)
        jacobian = (
            projection
            @ np.hstack(
                [-Vector3Stack(entries=child_point).skew_symmetric_matrices, np.eye(3)]
            )
            / speed
        )
        return cls(
            direction=direction,
            covariance_matrix=jacobian @ screw_axis_covariance @ jacobian.T,
        )
