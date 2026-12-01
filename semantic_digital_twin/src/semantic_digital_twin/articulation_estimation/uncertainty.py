"""
The uncertainty of a fitted screw motion: the covariance of the twelve numbers all
observations share, with errors that may be correlated between observations close in
time, and the uncertainty of the axis it describes.
"""

from __future__ import annotations

# %% Imports
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from typing_extensions import Self

from semantic_digital_twin.articulation_estimation.exceptions import (
    TooFewObservationsForUncertaintyError,
)
from semantic_digital_twin.articulation_estimation import screw_motion_least_squares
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


# %% The covariance of the shared numbers
@dataclass(kw_only=True)
class SharedParameterCovariance:
    r"""
    The covariance of the twist of the pose at position zero and of the screw axis change at
    a fit: :attr:`independent_covariance_matrix`, the M-estimator's sandwich, which does not
    rely on the assumed noise, times the errors' :attr:`correlation_time`.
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

    @property
    def unobservable_directions(self) -> npt.NDArray[np.float64]:
        """
        An orthonormal basis, shape (12, 2), of the two changes of the shared numbers that
        change no prediction once the positions follow: moving the pose at position zero
        along the screw axis while shifting every position back, and scaling the screw
        axis while dividing the positions by the same factor.
        """
        zero = np.zeros(6)
        directions = np.stack(
            [
                np.concatenate([self.screw_axis_entries, zero]),
                np.concatenate([zero, self.screw_axis_entries]),
            ],
            axis=1,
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
        r"""
        :math:`\tau = (1 + \phi) / (1 - \phi)`, how many consecutive observations carry
        about as much as one independent observation, were each error correlated with
        the one before by :math:`\phi`: the errors' correlation at lag one, over all six
        entries. One when they are not positively correlated.
        """
        return screw_motion_least_squares.correlation_time(
            self.linearized_errors.errors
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


# %% The calibration
@dataclass(kw_only=True)
class UncertaintyCalibration:
    """
    How much more a fit of real recordings errs than :class:`SharedParameterCovariance`
    predicts: a factor on the covariance, a spread that does not shrink with more
    observations, such as the play of a hinge, and less correlation between the axis's
    direction, line and pitch than a short arc of motion suggests.
    """

    covariance_factor: float
    """
    The factor on the predicted covariance.
    """

    direction_floor: float
    """
    The spread in rad of the direction that remains with any number of observations.
    """

    line_floor: float
    """
    The spread in m of the axis line, perpendicular to it, that remains with any number
    of observations.
    """

    pitch_floor: float
    """
    The spread in m/rad of the pitch that remains with any number of observations.
    """

    block_correlation_shrinkage: float
    """
    The share, from zero to one, by which the covariances between the direction, the
    line and the pitch shrink, while each one's own covariance stays.
    """

    @classmethod
    def uncalibrated(cls) -> Self:
        """
        :return: The calibration that keeps the predicted covariance as it is.
        """
        return cls(
            covariance_factor=1.0,
            direction_floor=0.0,
            line_floor=0.0,
            pitch_floor=0.0,
            block_correlation_shrinkage=0.0,
        )

    def shrunk_across_blocks(
        self, *, covariance: npt.NDArray[np.float64], block_sizes: list[int]
    ) -> npt.NDArray[np.float64]:
        """
        :param covariance: A covariance of quantities in consecutive blocks.
        :param block_sizes: The number of quantities in each block.
        :return: ``covariance`` with its entries between blocks shrunk by
            :attr:`block_correlation_shrinkage`, which keeps it positive semidefinite.
        """
        block_indices = np.repeat(np.arange(len(block_sizes)), block_sizes)
        same_block = block_indices[:, None] == block_indices[None, :]
        return np.where(
            same_block, covariance, (1 - self.block_correlation_shrinkage) * covariance
        )

    @classmethod
    def axis_line_on_motion_capture(cls) -> Self:
        """
        :return: The calibration of :class:`AxisLineEstimate` measured on the revolute
            joints of the RBO dataset, recorded by motion capture at 100 Hz. On objects it
            was not measured on, 66-74 % of quantities lay within their spread, from fits
            of a tenth of a motion to fits of all of it.
        """
        return cls(
            covariance_factor=7.7,
            direction_floor=0.0145,
            line_floor=0.0013,
            pitch_floor=0.00023,
            block_correlation_shrinkage=1.0,
        )

    @classmethod
    def sliding_direction_on_motion_capture(cls) -> Self:
        """
        :return: The calibration of :class:`SlidingDirectionEstimate` measured on the
            prismatic joints of the RBO dataset, as for
            :meth:`axis_line_on_motion_capture`: 60 % within their spread for fits of a
            tenth of a motion, 71-77 % for longer ones.
        """
        return cls(
            covariance_factor=12.4,
            direction_floor=0.0063,
            line_floor=0.0,
            pitch_floor=0.0,
            block_correlation_shrinkage=0.0,
        )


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
        calibration: UncertaintyCalibration,
    ) -> Self:
        """
        :param screw_axis_entries: The rotation :math:`\\omega` then the translation
            :math:`v` per unit position.
        :param screw_axis_covariance: Their covariance, shape (6, 6).
        :param reference_point: The point next to which the line's position is stated,
            such as the child's origin.
        :param calibration: How much more the fit errs than its covariance predicts.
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

        floor = np.zeros((7, 7))
        floor[:3, :3] = calibration.direction_floor**2 * projection
        floor[3:6, 3:6] = calibration.line_floor**2 * projection
        floor[6, 6] = calibration.pitch_floor**2
        return cls(
            direction=direction,
            point=point,
            pitch=pitch,
            covariance_matrix=calibration.shrunk_across_blocks(
                covariance=calibration.covariance_factor
                * jacobian
                @ screw_axis_covariance
                @ jacobian.T,
                block_sizes=[3, 3, 1],
            )
            + floor,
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
        calibration: UncertaintyCalibration,
    ) -> Self:
        r"""
        :param screw_axis_entries: The rotation :math:`\omega` then the translation
            :math:`v` per unit position.
        :param screw_axis_covariance: Their covariance, shape (6, 6).
        :param child_point: The point :math:`p` of the child whose motion is meant, such
            as its origin: once the fit turns at all, each point moves differently.
        :param calibration: How much more the fit errs than its covariance predicts.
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
            covariance_matrix=calibration.covariance_factor
            * jacobian
            @ screw_axis_covariance
            @ jacobian.T
            + calibration.direction_floor**2 * projection,
        )
