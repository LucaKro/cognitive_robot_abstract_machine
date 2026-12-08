"""
The arithmetic of the robust least squares fit of a screw motion, compiled with numba:
the predicted poses and their standardized errors, their derivatives, the Gauss-Newton
equations of the shared numbers and the positions, the Levenberg-Marquardt refinement and
the robust prior on the screw axis.
"""

from __future__ import annotations

# %% Imports
from enum import Enum

import numpy as np
import numpy.typing as npt
from numba import njit


# %% Thresholds
class SeriesThreshold(float, Enum):
    """
    Angles below which a quotient of trigonometric functions is replaced by its Taylor
    series, whose truncation error there lies below double precision.
    """

    SMALL_ANGLE = 0.1
    """
    The rotation angle in radians below which the coefficients of the exponential map and
    its Jacobians are evaluated as series.
    """


class RotationLogarithmThreshold(float, Enum):
    """
    The branches of :func:`rotation_logarithm`.
    """

    NEAR_HALF_REVOLUTION = 0.1
    """
    How close in radians to a half revolution the logarithm reads the axis from the
    symmetric part of the rotation matrix, where dividing by the sine loses precision.
    """


# %% Small matrices
@njit(cache=True)
def skew_symmetric_matrix(
    vector: npt.NDArray[np.float64], out: npt.NDArray[np.float64]
) -> None:
    """
    Writes the matrix of the cross product with ``vector`` into ``out``, shape (3, 3).
    """
    out[0, 0] = 0.0
    out[0, 1] = -vector[2]
    out[0, 2] = vector[1]
    out[1, 0] = vector[2]
    out[1, 1] = 0.0
    out[1, 2] = -vector[0]
    out[2, 0] = -vector[1]
    out[2, 1] = vector[0]
    out[2, 2] = 0.0


@njit(cache=True)
def multiply_into(
    first: npt.NDArray[np.float64],
    second: npt.NDArray[np.float64],
    out: npt.NDArray[np.float64],
) -> None:
    """
    Writes the matrix product of ``first`` and ``second`` into ``out``.
    """
    for row in range(first.shape[0]):
        for column in range(second.shape[1]):
            total = 0.0
            for inner in range(first.shape[1]):
                total += first[row, inner] * second[inner, column]
            out[row, column] = total


@njit(cache=True)
def exponential_coefficients(
    angle: float,
) -> tuple[float, float, float, float, float]:
    r"""
    :return: :math:`\sin t / t`, :math:`(1 - \cos t) / t^2`, :math:`(t - \sin t) / t^3`,
        :math:`(t^2 + 2 \cos t - 2) / (2 t^4)` and :math:`(2t - 3 \sin t + t \cos t) /
        (2 t^5)` at the angle :math:`t`, the coefficients of the exponential map of
        :math:`SE(3)` and of its left Jacobian.
    """
    if angle < SeriesThreshold.SMALL_ANGLE.value:
        square = angle * angle
        fourth = square * square
        return (
            1 - square / 6 + fourth / 120,
            0.5 - square / 24 + fourth / 720,
            1 / 6 - square / 120 + fourth / 5040,
            1 / 24 - square / 720 + fourth / 40320,
            1 / 120 - square / 2520 + fourth / 120960,
        )
    sine = np.sin(angle)
    cosine = np.cos(angle)
    return (
        sine / angle,
        (1 - cosine) / angle**2,
        (angle - sine) / angle**3,
        (angle * angle + 2 * cosine - 2) / (2 * angle**4),
        (2 * angle - 3 * sine + angle * cosine) / (2 * angle**5),
    )


@njit(cache=True)
def transformation_exponential(
    exponential_coordinates: npt.NDArray[np.float64],
    out: npt.NDArray[np.float64],
    first_scratch: npt.NDArray[np.float64],
    second_scratch: npt.NDArray[np.float64],
) -> None:
    """
    Writes the homogeneous transformation of the exponential coordinates, the rotation
    vector then the translation, into ``out``, shape (4, 4). The scratch matrices are
    (3, 3).
    """
    rotation_vector = exponential_coordinates[:3]
    angle = np.sqrt(
        rotation_vector[0] ** 2 + rotation_vector[1] ** 2 + rotation_vector[2] ** 2
    )
    sine_term, cosine_term, cubic_term, _, _ = exponential_coefficients(angle)
    skew_symmetric_matrix(rotation_vector, first_scratch)
    multiply_into(first_scratch, first_scratch, second_scratch)
    for row in range(3):
        for column in range(3):
            identity = 1.0 if row == column else 0.0
            out[row, column] = (
                identity
                + sine_term * first_scratch[row, column]
                + cosine_term * second_scratch[row, column]
            )
    for row in range(3):
        total = 0.0
        for column in range(3):
            identity = 1.0 if row == column else 0.0
            total += (
                identity
                + cosine_term * first_scratch[row, column]
                + cubic_term * second_scratch[row, column]
            ) * exponential_coordinates[3 + column]
        out[row, 3] = total
    out[3, 0] = 0.0
    out[3, 1] = 0.0
    out[3, 2] = 0.0
    out[3, 3] = 1.0


@njit(cache=True)
def rotation_logarithm(
    rotation: npt.NDArray[np.float64], out: npt.NDArray[np.float64]
) -> None:
    """
    Writes the rotation vector of the rotation matrix into ``out``, shape (3,), its angle
    between zero and a half revolution.
    """
    cosine = min(
        1.0, max(-1.0, (rotation[0, 0] + rotation[1, 1] + rotation[2, 2] - 1) / 2)
    )
    angle = np.arccos(cosine)
    if angle < SeriesThreshold.SMALL_ANGLE.value:
        factor = 0.5 + angle * angle / 12 + 7 * angle**4 / 720
    elif angle < np.pi - RotationLogarithmThreshold.NEAR_HALF_REVOLUTION.value:
        factor = angle / (2 * np.sin(angle))
    else:
        largest = 0
        for index in range(1, 3):
            if rotation[index, index] > rotation[largest, largest]:
                largest = index
        # (R + R^T) / 2 - cos(angle) I is the axis's outer product times 1 - cos(angle)
        for index in range(3):
            out[index] = (rotation[index, largest] + rotation[largest, index]) / 2
        out[largest] = rotation[largest, largest] - cosine
        antisymmetric_dot = (
            out[0] * (rotation[2, 1] - rotation[1, 2])
            + out[1] * (rotation[0, 2] - rotation[2, 0])
            + out[2] * (rotation[1, 0] - rotation[0, 1])
        )
        norm = np.sqrt(out[0] ** 2 + out[1] ** 2 + out[2] ** 2)
        sign = -1.0 if antisymmetric_dot < 0 else 1.0
        for index in range(3):
            out[index] *= sign * angle / norm
        return
    out[0] = factor * (rotation[2, 1] - rotation[1, 2])
    out[1] = factor * (rotation[0, 2] - rotation[2, 0])
    out[2] = factor * (rotation[1, 0] - rotation[0, 1])


# %% The robust loss
@njit(cache=True)
def soft_l1_cost(
    error: npt.NDArray[np.float64], scale: float
) -> npt.NDArray[np.float64]:
    r"""
    :return: :math:`s^2 (\sqrt{1 + (r / s)^2} - 1)` of each error :math:`r` and scale
        :math:`s`, see :class:`SoftL1Loss`.
    """
    return scale * scale * (np.sqrt(1 + (error / scale) ** 2) - 1)


@njit(cache=True)
def soft_l1_slope(
    error: npt.NDArray[np.float64], scale: float
) -> npt.NDArray[np.float64]:
    r"""
    :return: The derivative :math:`r / \sqrt{1 + (r / s)^2}` of :func:`soft_l1_cost`.
    """
    return error / np.sqrt(1 + (error / scale) ** 2)


@njit(cache=True)
def soft_l1_curvature(
    error: npt.NDArray[np.float64], scale: float
) -> npt.NDArray[np.float64]:
    r"""
    :return: The second derivative :math:`(1 + (r / s)^2)^{-3/2}` of :func:`soft_l1_cost`.
    """
    return (1 + (error / scale) ** 2) ** -1.5


@njit(cache=True)
def summed_soft_l1_cost(errors: npt.NDArray[np.float64], scale: float) -> float:
    """
    :return: The sum of :func:`soft_l1_cost` over all errors.
    """
    total = 0.0
    for error in errors.ravel():
        total += soft_l1_cost(error, scale)
    return total


@njit(cache=True)
def correlation_time(errors: npt.NDArray[np.float64]) -> float:
    r"""
    :return: :math:`(1 + \phi) / (1 - \phi)` for the correlation :math:`\phi` at lag one
        of the errors, shape (n, 6), over all six entries; one when they are not
        positively correlated.
    """
    centered = errors - np.sum(errors, axis=0) / errors.shape[0]
    correlation = np.sum(centered[1:] * centered[:-1]) / np.sum(centered * centered)
    return max((1 + correlation) / (1 - correlation), 1.0)


# %% Predicted poses and their errors
@njit(cache=True)
def free_orientation_axis(orientation_deviations: npt.NDArray[np.float64]) -> int:
    """
    :return: The axis of the child's frame whose orientation standard deviation is
        infinite, or -1 unless exactly one is.
    """
    free_axis = -1
    for axis in range(3):
        if np.isinf(orientation_deviations[axis]):
            if free_axis >= 0:
                return -1
            free_axis = axis
    return free_axis


@njit(cache=True)
def write_free_axis_orientation_errors(
    relative: npt.NDArray[np.float64],
    orientation_deviations: npt.NDArray[np.float64],
    free_axis: int,
    out: npt.NDArray[np.float64],
) -> None:
    """
    Writes the orientation errors of the rotation ``relative`` from a predicted to an
    observed orientation, shape (3, 3), into ``out``, shape (3,), while the orientation
    about ``free_axis`` is unobserved: zero about that axis and, about each other axis,
    how far the free axis tilts about it, divided by its standard deviation.
    """
    second = (free_axis + 1) % 3
    third = (free_axis + 2) % 3
    out[free_axis] = 0.0
    out[second] = -relative[third, free_axis] / orientation_deviations[second]
    out[third] = relative[second, free_axis] / orientation_deviations[third]


@njit(cache=True)
def free_axis_orientation_errors(
    relative_stack: npt.NDArray[np.float64],
    orientation_deviations: npt.NDArray[np.float64],
    free_axis: int,
) -> npt.NDArray[np.float64]:
    """
    :return: The errors of :func:`write_free_axis_orientation_errors` for each rotation
        of ``relative_stack``, shape (n, 3, 3), stacked to shape (n, 3).
    """
    errors = np.empty((relative_stack.shape[0], 3))
    for index in range(relative_stack.shape[0]):
        write_free_axis_orientation_errors(
            relative_stack[index], orientation_deviations, free_axis, errors[index]
        )
    return errors


@njit(cache=True)
def write_free_axis_orientation_jacobian(
    relative: npt.NDArray[np.float64],
    predicted: npt.NDArray[np.float64],
    orientation_deviations: npt.NDArray[np.float64],
    free_axis: int,
    out: npt.NDArray[np.float64],
) -> None:
    """
    Writes the derivative of :func:`write_free_axis_orientation_errors` by the rotation
    of a twist of the predicted pose ``predicted``, shape (4, 4), in the parent frame
    into ``out``, shape (3, 3).
    """
    tilted = np.empty(3)
    for axis in range(3):
        tilted[axis] = relative[axis, free_axis]
    tilted_skew = np.empty((3, 3))
    skew_symmetric_matrix(tilted, tilted_skew)
    second = (free_axis + 1) % 3
    third = (free_axis + 2) % 3
    for column in range(3):
        second_total = 0.0
        third_total = 0.0
        for inner in range(3):
            second_total += tilted_skew[second, inner] * predicted[column, inner]
            third_total += tilted_skew[third, inner] * predicted[column, inner]
        out[free_axis, column] = 0.0
        out[second, column] = -third_total / orientation_deviations[second]
        out[third, column] = second_total / orientation_deviations[third]


@njit(cache=True)
def predict_errors(
    observed: npt.NDArray[np.float64],
    reference: npt.NDArray[np.float64],
    positions: npt.NDArray[np.float64],
    screw_axis: npt.NDArray[np.float64],
    position_deviation: float,
    orientation_deviations: npt.NDArray[np.float64],
    errors: npt.NDArray[np.float64],
    relative_rotations: npt.NDArray[np.float64],
    predicted: npt.NDArray[np.float64],
) -> None:
    """
    Writes the predicted pose of each observation into ``predicted``, shape (n, 4, 4), the
    rotation from its predicted to its observed orientation into
    ``relative_rotations``, shape (n, 3, 3), and its position and then orientation
    errors, divided by their standard deviations, into ``errors``, shape (n, 6). The
    orientation errors are the rotation vector in the predicted pose's frame, or, while
    one axis is unobserved, :func:`write_free_axis_orientation_errors`.
    """
    free_axis = free_orientation_axis(orientation_deviations)
    coordinates = np.empty(6)
    displacement = np.empty((4, 4))
    pose = np.empty((4, 4))
    relative = np.empty((3, 3))
    rotation_vector = np.empty(3)
    first_scratch = np.empty((3, 3))
    second_scratch = np.empty((3, 3))
    for index in range(observed.shape[0]):
        for entry in range(6):
            coordinates[entry] = positions[index] * screw_axis[entry]
        transformation_exponential(
            coordinates, displacement, first_scratch, second_scratch
        )
        multiply_into(displacement, reference, pose)
        predicted[index] = pose
        for axis in range(3):
            errors[index, axis] = (
                observed[index, axis, 3] - pose[axis, 3]
            ) / position_deviation
        for row in range(3):
            for column in range(3):
                total = 0.0
                for inner in range(3):
                    total += pose[inner, row] * observed[index, inner, column]
                relative[row, column] = total
        relative_rotations[index] = relative
        if free_axis >= 0:
            write_free_axis_orientation_errors(
                relative, orientation_deviations, free_axis, errors[index, 3:]
            )
            continue
        rotation_logarithm(relative, rotation_vector)
        for axis in range(3):
            errors[index, 3 + axis] = (
                rotation_vector[axis] / orientation_deviations[axis]
            )


# %% Derivatives and the Gauss-Newton equations
@njit(cache=True)
def linearize(
    predicted: npt.NDArray[np.float64],
    errors: npt.NDArray[np.float64],
    relative_rotations: npt.NDArray[np.float64],
    positions: npt.NDArray[np.float64],
    screw_axis: npt.NDArray[np.float64],
    position_deviation: float,
    orientation_deviations: npt.NDArray[np.float64],
    loss_scale: float,
    keep_jacobians: bool,
    shared_jacobians: npt.NDArray[np.float64],
    position_jacobians: npt.NDArray[np.float64],
    shared_hessian: npt.NDArray[np.float64],
    shared_gradient: npt.NDArray[np.float64],
    position_hessians: npt.NDArray[np.float64],
    coupling: npt.NDArray[np.float64],
    position_gradients: npt.NDArray[np.float64],
) -> None:
    """
    Computes each observation's derivatives by the twelve shared numbers and by its
    position (see :meth:`ScrewMotionParameters.linearized_errors`) from the errors and
    relative rotations :func:`predict_errors` wrote, adds them to the
    Gauss-Newton equations of the summed soft-L1 loss (see :class:`NormalEquations`) and,
    if ``keep_jacobians``, writes them into shapes (n, 6, 12) and (n, 6).
    """
    shared_hessian[:] = 0.0
    shared_gradient[:] = 0.0
    coordinates = np.empty(6)
    displacement = np.empty((4, 4))
    first_scratch = np.empty((3, 3))
    second_scratch = np.empty((3, 3))
    twist_jacobian = np.zeros((6, 6))
    adjoint = np.zeros((6, 6))
    left_jacobian = np.zeros((6, 6))
    shared = np.empty((6, 12))
    by_position = np.empty(6)
    inverse_left = np.empty((3, 3))
    orientation_skew = np.empty((3, 3))
    translation_skew = np.empty((3, 3))
    rotation_translation = np.empty((3, 3))
    translation_rotation = np.empty((3, 3))
    sandwiched = np.empty((3, 3))
    coupled = np.empty((3, 3))
    first_product = np.empty((3, 3))
    second_product = np.empty((3, 3))
    third_product = np.empty((3, 3))
    fourth_product = np.empty((3, 3))
    orientation_error = np.empty(3)
    vector = np.empty(3)
    free_axis = free_orientation_axis(orientation_deviations)
    for index in range(predicted.shape[0]):
        position = positions[index]
        for entry in range(6):
            coordinates[entry] = position * screw_axis[entry]
        transformation_exponential(
            coordinates, displacement, first_scratch, second_scratch
        )
        # derivative of the errors by a twist of the predicted pose in the parent frame
        for axis in range(3):
            vector[axis] = predicted[index, axis, 3]
        skew_symmetric_matrix(vector, translation_skew)
        for row in range(3):
            for column in range(3):
                twist_jacobian[row, column] = (
                    translation_skew[row, column] / position_deviation
                )
                twist_jacobian[row, 3 + column] = (
                    -1.0 if row == column else 0.0
                ) / position_deviation
                twist_jacobian[3 + row, 3 + column] = 0.0
        if free_axis >= 0:
            write_free_axis_orientation_jacobian(
                relative_rotations[index],
                predicted[index],
                orientation_deviations,
                free_axis,
                twist_jacobian[3:, :3],
            )
        else:
            rotation_logarithm(relative_rotations[index], orientation_error)
            angle = np.sqrt(
                orientation_error[0] ** 2
                + orientation_error[1] ** 2
                + orientation_error[2] ** 2
            )
            skew_symmetric_matrix(orientation_error, orientation_skew)
            if angle < SeriesThreshold.SMALL_ANGLE.value:
                quadratic = 1 / 12 + angle**2 / 720 + angle**4 / 30240
            else:
                quadratic = 1 / angle**2 - np.cos(angle / 2) / (
                    2 * angle * np.sin(angle / 2)
                )
            for row in range(3):
                for column in range(3):
                    total = 0.0
                    for inner in range(3):
                        total += (
                            orientation_skew[row, inner]
                            * orientation_skew[inner, column]
                        )
                    inverse_left[row, column] = (
                        (1.0 if row == column else 0.0)
                        - orientation_skew[row, column] / 2
                        + quadratic * total
                    )
            for row in range(3):
                for column in range(3):
                    total = 0.0
                    for inner in range(3):
                        total += (
                            inverse_left[row, inner] * predicted[index, column, inner]
                        )
                    twist_jacobian[3 + row, column] = (
                        -total / orientation_deviations[row]
                    )
        # adjoint of the displacement, which carries a twist of the reference pose
        for axis in range(3):
            vector[axis] = displacement[axis, 3]
        skew_symmetric_matrix(vector, translation_skew)
        for row in range(3):
            for column in range(3):
                adjoint[row, column] = displacement[row, column]
                adjoint[3 + row, 3 + column] = displacement[row, column]
                adjoint[row, 3 + column] = 0.0
                total = 0.0
                for inner in range(3):
                    total += translation_skew[row, inner] * displacement[inner, column]
                adjoint[3 + row, column] = total
        # left Jacobian of the exponential coordinates, which carries a change of the axis
        rotation_angle = np.sqrt(
            coordinates[0] ** 2 + coordinates[1] ** 2 + coordinates[2] ** 2
        )
        _, cosine_term, cubic_term, fourth_term, fifth_term = exponential_coefficients(
            rotation_angle
        )
        for axis in range(3):
            orientation_error[axis] = coordinates[axis]
            vector[axis] = coordinates[3 + axis]
        skew_symmetric_matrix(orientation_error, first_scratch)
        skew_symmetric_matrix(vector, translation_skew)
        multiply_into(first_scratch, translation_skew, rotation_translation)
        multiply_into(translation_skew, first_scratch, translation_rotation)
        multiply_into(rotation_translation, first_scratch, sandwiched)
        multiply_into(first_scratch, first_scratch, second_scratch)
        multiply_into(first_scratch, rotation_translation, first_product)
        multiply_into(translation_rotation, first_scratch, second_product)
        multiply_into(sandwiched, first_scratch, third_product)
        multiply_into(first_scratch, sandwiched, fourth_product)
        for row in range(3):
            for column in range(3):
                coupled[row, column] = (
                    translation_skew[row, column] / 2
                    + cubic_term
                    * (
                        rotation_translation[row, column]
                        + translation_rotation[row, column]
                        + sandwiched[row, column]
                    )
                    + fourth_term
                    * (
                        first_product[row, column]
                        + second_product[row, column]
                        - 3 * sandwiched[row, column]
                    )
                    + fifth_term
                    * (third_product[row, column] + fourth_product[row, column])
                )
        for row in range(3):
            for column in range(3):
                rotation_block = (
                    (1.0 if row == column else 0.0)
                    + cosine_term * first_scratch[row, column]
                    + cubic_term * second_scratch[row, column]
                )
                left_jacobian[row, column] = rotation_block * position
                left_jacobian[3 + row, 3 + column] = rotation_block * position
                left_jacobian[3 + row, column] = coupled[row, column] * position
                left_jacobian[row, 3 + column] = 0.0
        # chain rule: the shared numbers' and the position's derivatives
        for row in range(6):
            total = 0.0
            for inner in range(6):
                total += twist_jacobian[row, inner] * screw_axis[inner]
            by_position[row] = total
            for column in range(6):
                reference_total = 0.0
                axis_total = 0.0
                for inner in range(6):
                    reference_total += (
                        twist_jacobian[row, inner] * adjoint[inner, column]
                    )
                    axis_total += (
                        twist_jacobian[row, inner] * left_jacobian[inner, column]
                    )
                shared[row, column] = reference_total
                shared[row, 6 + column] = axis_total
        if keep_jacobians:
            shared_jacobians[index] = shared
            position_jacobians[index] = by_position
        position_hessian = 0.0
        position_gradient = 0.0
        for column in range(12):
            coupling[column, index] = 0.0
        for row in range(6):
            curvature = soft_l1_curvature(errors[index, row], loss_scale)
            slope = soft_l1_slope(errors[index, row], loss_scale)
            position_hessian += curvature * by_position[row] ** 2
            position_gradient += slope * by_position[row]
            for column in range(12):
                weighted = curvature * shared[row, column]
                shared_gradient[column] += shared[row, column] * slope
                coupling[column, index] += weighted * by_position[row]
                for other in range(column, 12):
                    shared_hessian[column, other] += weighted * shared[row, other]
        position_hessians[index] = position_hessian
        position_gradients[index] = position_gradient
    for column in range(12):
        for other in range(column):
            shared_hessian[column, other] = shared_hessian[other, column]


@njit(cache=True)
def eliminate_positions(
    coupling: npt.NDArray[np.float64],
    position_hessians: npt.NDArray[np.float64],
    position_gradients: npt.NDArray[np.float64],
    eliminated_hessian: npt.NDArray[np.float64],
    eliminated_gradient: npt.NDArray[np.float64],
) -> None:
    r"""
    Writes :math:`H_{ap} H_{pp}^{-1} H_{ap}^T`, shape (12, 12), and :math:`H_{ap}
    H_{pp}^{-1} g_p`, shape (12,), the parts of the shared equations that solving for
    each position removes. Damping by :math:`\lambda` only divides both by :math:`1 +
    \lambda`.
    """
    eliminated_hessian[:] = 0.0
    eliminated_gradient[:] = 0.0
    for index in range(position_hessians.shape[0]):
        for column in range(12):
            scaled = coupling[column, index] / position_hessians[index]
            eliminated_gradient[column] += scaled * position_gradients[index]
            for other in range(column, 12):
                eliminated_hessian[column, other] += scaled * coupling[other, index]
    for column in range(12):
        for other in range(column):
            eliminated_hessian[column, other] = eliminated_hessian[other, column]


@njit(cache=True)
def damped_step(
    shared_hessian: npt.NDArray[np.float64],
    shared_gradient: npt.NDArray[np.float64],
    position_hessians: npt.NDArray[np.float64],
    coupling: npt.NDArray[np.float64],
    position_gradients: npt.NDArray[np.float64],
    eliminated_hessian: npt.NDArray[np.float64],
    eliminated_gradient: npt.NDArray[np.float64],
    damping: float,
    shared_change: npt.NDArray[np.float64],
    position_changes: npt.NDArray[np.float64],
) -> None:
    """
    Writes the Levenberg-Marquardt step with Marquardt's ``damping``, which adds it times
    the diagonal to the equations: the twelve shared numbers through the Schur
    complement, then each position from them.
    """
    shrink = 1.0 / (1 + damping)
    reduced = shared_hessian - shrink * eliminated_hessian
    for column in range(12):
        reduced[column, column] += damping * shared_hessian[column, column]
    shared_change[:] = np.linalg.solve(
        reduced, shrink * eliminated_gradient - shared_gradient
    )
    for index in range(position_hessians.shape[0]):
        total = position_gradients[index]
        for column in range(12):
            total += coupling[column, index] * shared_change[column]
        position_changes[index] = -total / (position_hessians[index] * (1 + damping))


@njit(cache=True)
def fixed_gauge(
    reference: npt.NDArray[np.float64],
    positions: npt.NDArray[np.float64],
    screw_axis: npt.NDArray[np.float64],
    standard_deviations: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """
    :return: The same motion with the first position zero, the last not negative, and the
        screw axis divided by ``standard_deviations``, those of its exponential
        coordinates, of length one: the reference pose, the positions and the screw axis.
    """
    displacement = np.empty((4, 4))
    first_scratch = np.empty((3, 3))
    second_scratch = np.empty((3, 3))
    transformation_exponential(
        positions[0] * screw_axis, displacement, first_scratch, second_scratch
    )
    scale = np.sqrt(np.sum((screw_axis / standard_deviations) ** 2))
    if positions[-1] - positions[0] < 0:
        scale = -scale
    return (
        displacement @ reference,
        (positions - positions[0]) * scale,
        screw_axis / scale,
    )


# %% The prior on the screw axis
@njit(cache=True)
def prior_residuals(
    screw_axis: npt.NDArray[np.float64],
    is_revolute: bool,
    direction: npt.NDArray[np.float64],
    point: npt.NDArray[np.float64],
    pitch: float,
    tangent_basis: npt.NDArray[np.float64],
    standard_deviations: npt.NDArray[np.float64],
    child_point: npt.NDArray[np.float64],
    out: npt.NDArray[np.float64],
) -> None:
    """
    Writes the five residuals of the screw axis against a prior over their standard
    deviations (see :class:`ArticulationPrior`): if it turns, the direction and line
    along ``tangent_basis`` and the pitch less ``pitch``; else the direction the child
    point moves in and the rotation per meter.
    """
    rotation = screw_axis[:3]
    translation = screw_axis[3:]
    if is_revolute:
        squared_norm = rotation @ rotation
        axis_direction = rotation / np.sqrt(squared_norm)
        closest_to_origin = np.cross(rotation, translation) / squared_norm
        line_point = closest_to_origin + axis_direction * (
            axis_direction @ (child_point - closest_to_origin)
        )
        sign = 1.0 if axis_direction @ direction >= 0 else -1.0
        prior_line_point = point + direction * ((child_point - point) @ direction)
        line_offset = line_point - prior_line_point
        for index in range(2):
            out[index] = (
                sign * (tangent_basis[index] @ axis_direction) / standard_deviations[0]
            )
            out[2 + index] = (tangent_basis[index] @ line_offset) / standard_deviations[
                1
            ]
        out[4] = (
            (rotation @ translation) / squared_norm - pitch
        ) / standard_deviations[2]
        return
    velocity = translation + np.cross(rotation, child_point)
    speed = np.sqrt(velocity @ velocity)
    motion_direction = velocity / speed
    sign = 1.0 if motion_direction @ direction >= 0 else -1.0
    for index in range(2):
        out[index] = (
            sign * (tangent_basis[index] @ motion_direction) / standard_deviations[0]
        )
    for index in range(3):
        out[2 + index] = rotation[index] / speed / standard_deviations[3]


@njit(cache=True)
def prior_cost(
    screw_axis: npt.NDArray[np.float64],
    is_revolute: bool,
    direction: npt.NDArray[np.float64],
    point: npt.NDArray[np.float64],
    pitch: float,
    tangent_basis: npt.NDArray[np.float64],
    standard_deviations: npt.NDArray[np.float64],
    child_point: npt.NDArray[np.float64],
    robust_scale: float,
) -> float:
    r"""
    :return: The summed Cauchy cost :math:`s^2 / 2 \log(1 + (r / s)^2)` of the
        :func:`prior_residuals`, with :math:`s` the ``robust_scale``.
    """
    residuals = np.empty(5)
    prior_residuals(
        screw_axis,
        is_revolute,
        direction,
        point,
        pitch,
        tangent_basis,
        standard_deviations,
        child_point,
        residuals,
    )
    return float(
        np.sum(0.5 * robust_scale**2 * np.log1p((residuals / robust_scale) ** 2))
    )


@njit(cache=True)
def linearize_prior(
    screw_axis: npt.NDArray[np.float64],
    is_revolute: bool,
    direction: npt.NDArray[np.float64],
    point: npt.NDArray[np.float64],
    pitch: float,
    tangent_basis: npt.NDArray[np.float64],
    standard_deviations: npt.NDArray[np.float64],
    child_point: npt.NDArray[np.float64],
    residuals: npt.NDArray[np.float64],
    jacobian: npt.NDArray[np.float64],
) -> None:
    """
    Writes the :func:`prior_residuals` into ``residuals``, shape (5,), and their
    derivatives by the screw axis entries, taken by central differences, into
    ``jacobian``, shape (5, 6).
    """
    forward = np.empty(5)
    backward = np.empty(5)
    moved = screw_axis.copy()
    prior_residuals(
        screw_axis,
        is_revolute,
        direction,
        point,
        pitch,
        tangent_basis,
        standard_deviations,
        child_point,
        residuals,
    )
    for entry in range(6):
        step = 1e-6 * max(1.0, abs(screw_axis[entry]))
        moved[entry] = screw_axis[entry] + step
        prior_residuals(
            moved,
            is_revolute,
            direction,
            point,
            pitch,
            tangent_basis,
            standard_deviations,
            child_point,
            forward,
        )
        moved[entry] = screw_axis[entry] - step
        prior_residuals(
            moved,
            is_revolute,
            direction,
            point,
            pitch,
            tangent_basis,
            standard_deviations,
            child_point,
            backward,
        )
        moved[entry] = screw_axis[entry]
        for index in range(5):
            jacobian[index, entry] = (forward[index] - backward[index]) / (2 * step)


@njit(cache=True)
def add_prior_equations(
    screw_axis: npt.NDArray[np.float64],
    is_revolute: bool,
    direction: npt.NDArray[np.float64],
    point: npt.NDArray[np.float64],
    pitch: float,
    tangent_basis: npt.NDArray[np.float64],
    standard_deviations: npt.NDArray[np.float64],
    child_point: npt.NDArray[np.float64],
    robust_scale: float,
    weight: float,
    shared_hessian: npt.NDArray[np.float64],
    shared_gradient: npt.NDArray[np.float64],
) -> None:
    """
    Adds ``weight`` times the Gauss-Newton terms of :func:`prior_cost` to the screw axis
    block of the shared equations, with the :func:`linearize_prior` derivatives and the
    Cauchy loss's iteratively reweighted curvature.
    """
    residuals = np.empty(5)
    jacobian = np.empty((5, 6))
    linearize_prior(
        screw_axis,
        is_revolute,
        direction,
        point,
        pitch,
        tangent_basis,
        standard_deviations,
        child_point,
        residuals,
        jacobian,
    )
    for index in range(5):
        reweighting = 1 / (1 + (residuals[index] / robust_scale) ** 2)
        for row in range(6):
            shared_gradient[6 + row] += (
                weight * jacobian[index, row] * reweighting * residuals[index]
            )
            for column in range(6):
                shared_hessian[6 + row, 6 + column] += (
                    weight
                    * jacobian[index, row]
                    * reweighting
                    * jacobian[index, column]
                )


# %% The refinement
@njit(cache=True)
def summed_cost(
    observed: npt.NDArray[np.float64],
    reference: npt.NDArray[np.float64],
    positions: npt.NDArray[np.float64],
    screw_axis: npt.NDArray[np.float64],
    position_deviation: float,
    orientation_deviations: npt.NDArray[np.float64],
    loss_scale: float,
    has_prior: bool,
    is_revolute: bool,
    prior_direction: npt.NDArray[np.float64],
    prior_point: npt.NDArray[np.float64],
    prior_pitch: float,
    prior_tangent_basis: npt.NDArray[np.float64],
    prior_standard_deviations: npt.NDArray[np.float64],
    child_point: npt.NDArray[np.float64],
    prior_robust_scale: float,
    prior_weight: float,
) -> float:
    """
    :return: The summed soft-L1 cost of the standardized errors, plus ``prior_weight``
        times the :func:`prior_cost` if ``has_prior``.
    """
    errors = np.empty((observed.shape[0], 6))
    predicted = np.empty((observed.shape[0], 4, 4))
    predict_errors(
        observed,
        reference,
        positions,
        screw_axis,
        position_deviation,
        orientation_deviations,
        errors,
        np.empty((observed.shape[0], 3, 3)),
        predicted,
    )
    cost = summed_soft_l1_cost(errors, loss_scale)
    if has_prior:
        cost += prior_weight * prior_cost(
            screw_axis,
            is_revolute,
            prior_direction,
            prior_point,
            prior_pitch,
            prior_tangent_basis,
            prior_standard_deviations,
            child_point,
            prior_robust_scale,
        )
    return cost


@njit(cache=True)
def refine(
    observed: npt.NDArray[np.float64],
    reference: npt.NDArray[np.float64],
    positions: npt.NDArray[np.float64],
    screw_axis: npt.NDArray[np.float64],
    position_deviation: float,
    orientation_deviations: npt.NDArray[np.float64],
    gauge_deviations: npt.NDArray[np.float64],
    loss_scale: float,
    iteration_count: int,
    relative_cost_tolerance: float,
    initial_damping: float,
    damping_decrease: float,
    damping_increase: float,
    smallest_damping: float,
    largest_damping: float,
    has_prior: bool,
    is_revolute: bool,
    prior_direction: npt.NDArray[np.float64],
    prior_point: npt.NDArray[np.float64],
    prior_pitch: float,
    prior_tangent_basis: npt.NDArray[np.float64],
    prior_standard_deviations: npt.NDArray[np.float64],
    child_point: npt.NDArray[np.float64],
    prior_robust_scale: float,
    prior_weight: float,
) -> tuple[
    npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64], float
]:
    """
    Levenberg-Marquardt on :func:`summed_cost`, each accepted step followed by
    :func:`fixed_gauge`. Stops after ``iteration_count`` steps, once a step lowers the
    cost by less than ``relative_cost_tolerance``, or once no damping up to
    ``largest_damping`` lowers it. ``gauge_deviations`` are the standard deviations of
    the exponential coordinates the gauge scales the screw axis by.

    :return: The reference pose, the positions, the screw axis and the cost.
    """
    count = observed.shape[0]
    reference, positions, screw_axis = fixed_gauge(
        reference, positions.copy(), screw_axis.copy(), gauge_deviations
    )
    errors = np.empty((count, 6))
    relative_rotations = np.empty((count, 3, 3))
    predicted = np.empty((count, 4, 4))
    candidate_errors = np.empty((count, 6))
    candidate_relative_rotations = np.empty((count, 3, 3))
    candidate_predicted = np.empty((count, 4, 4))
    predict_errors(
        observed,
        reference,
        positions,
        screw_axis,
        position_deviation,
        orientation_deviations,
        errors,
        relative_rotations,
        predicted,
    )
    cost = summed_soft_l1_cost(errors, loss_scale)
    if has_prior:
        cost += prior_weight * prior_cost(
            screw_axis,
            is_revolute,
            prior_direction,
            prior_point,
            prior_pitch,
            prior_tangent_basis,
            prior_standard_deviations,
            child_point,
            prior_robust_scale,
        )
    shared_hessian = np.empty((12, 12))
    shared_gradient = np.empty(12)
    position_hessians = np.empty(count)
    coupling = np.empty((12, count))
    position_gradients = np.empty(count)
    eliminated_hessian = np.empty((12, 12))
    eliminated_gradient = np.empty(12)
    shared_change = np.empty(12)
    position_changes = np.empty(count)
    unused_shared = np.empty((1, 6, 12))
    unused_positions = np.empty((1, 6))
    twist_matrix = np.empty((4, 4))
    first_scratch = np.empty((3, 3))
    second_scratch = np.empty((3, 3))
    damping = initial_damping
    for _ in range(iteration_count):
        linearize(
            predicted,
            errors,
            relative_rotations,
            positions,
            screw_axis,
            position_deviation,
            orientation_deviations,
            loss_scale,
            False,
            unused_shared,
            unused_positions,
            shared_hessian,
            shared_gradient,
            position_hessians,
            coupling,
            position_gradients,
        )
        eliminate_positions(
            coupling,
            position_hessians,
            position_gradients,
            eliminated_hessian,
            eliminated_gradient,
        )
        if has_prior:
            add_prior_equations(
                screw_axis,
                is_revolute,
                prior_direction,
                prior_point,
                prior_pitch,
                prior_tangent_basis,
                prior_standard_deviations,
                child_point,
                prior_robust_scale,
                prior_weight,
                shared_hessian,
                shared_gradient,
            )
        accepted = False
        converged = False
        while damping <= largest_damping:
            damped_step(
                shared_hessian,
                shared_gradient,
                position_hessians,
                coupling,
                position_gradients,
                eliminated_hessian,
                eliminated_gradient,
                damping,
                shared_change,
                position_changes,
            )
            transformation_exponential(
                shared_change[:6], twist_matrix, first_scratch, second_scratch
            )
            candidate_reference = twist_matrix @ reference
            candidate_positions = positions + position_changes
            candidate_axis = screw_axis + shared_change[6:]
            predict_errors(
                observed,
                candidate_reference,
                candidate_positions,
                candidate_axis,
                position_deviation,
                orientation_deviations,
                candidate_errors,
                candidate_relative_rotations,
                candidate_predicted,
            )
            candidate_cost = summed_soft_l1_cost(candidate_errors, loss_scale)
            if has_prior:
                candidate_cost += prior_weight * prior_cost(
                    candidate_axis,
                    is_revolute,
                    prior_direction,
                    prior_point,
                    prior_pitch,
                    prior_tangent_basis,
                    prior_standard_deviations,
                    child_point,
                    prior_robust_scale,
                )
            if candidate_cost < cost:
                reference, positions, screw_axis = fixed_gauge(
                    candidate_reference,
                    candidate_positions,
                    candidate_axis,
                    gauge_deviations,
                )
                # the gauge changes no prediction, so the candidate's errors stay valid
                errors, candidate_errors = candidate_errors, errors
                relative_rotations, candidate_relative_rotations = (
                    candidate_relative_rotations,
                    relative_rotations,
                )
                predicted, candidate_predicted = candidate_predicted, predicted
                damping = max(damping / damping_decrease, smallest_damping)
                converged = (
                    cost - candidate_cost < relative_cost_tolerance * candidate_cost
                )
                cost = candidate_cost
                accepted = True
                break
            damping *= damping_increase
        if not accepted or converged:
            break
    return reference, positions, screw_axis, cost
