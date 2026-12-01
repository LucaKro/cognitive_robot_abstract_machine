"""
Tests of the compiled arithmetic of the screw motion fit that the derivative tests of
the refinement and the correlation time tests of the uncertainty do not cover.
"""

from __future__ import annotations

# %% Imports
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.spatial.transform import RigidTransform, Rotation

from semantic_digital_twin.articulation_estimation import screw_motion_least_squares
from semantic_digital_twin.articulation_estimation.uncertainty import Vector3Stack

# %% Fixtures
angles = [0.0, 1e-4, 0.05, 0.5, 2.0, np.pi - 0.05, np.pi - 1e-7, np.pi]
"""
Rotation angles in rad, from none through the series range up to half a revolution.
"""


def rotation_vector(*, angle: float) -> np.ndarray:
    """
    :return: A rotation vector of the given angle about a fixed oblique axis.
    """
    return angle * np.array([1.0, -2.0, 2.0]) / 3.0


# %% Small matrices
def test_skew_symmetric_matrix_takes_the_cross_product():
    """
    :math:`a^\\wedge x = a \\times x`, compiled and stacked alike.
    """
    vector, other = np.array([0.3, -1.2, 2.0]), np.array([-0.7, 0.4, 1.1])
    compiled = np.empty((3, 3))
    screw_motion_least_squares.skew_symmetric_matrix(vector, compiled)
    assert_allclose(compiled @ other, np.cross(vector, other))
    assert_allclose(
        Vector3Stack(entries=vector).skew_symmetric_matrices @ other,
        np.cross(vector, other),
    )


@pytest.mark.parametrize("angle", angles)
def test_transformation_exponential_matches_scipy(angle: float):
    """
    The exponential of exponential coordinates is scipy's rigid transformation.
    """
    coordinates = np.concatenate([rotation_vector(angle=angle), [0.4, -0.8, 1.5]])
    transformation = np.empty((4, 4))
    screw_motion_least_squares.transformation_exponential(
        coordinates, transformation, np.empty((3, 3)), np.empty((3, 3))
    )
    assert_allclose(
        transformation,
        RigidTransform.from_exp_coords(coordinates).as_matrix(),
        atol=1e-12,
    )


@pytest.mark.parametrize("angle", angles[:-1])
def test_rotation_logarithm_matches_scipy(angle: float):
    """
    Up to just below half a revolution, the logarithm is scipy's rotation vector.
    """
    rotation = Rotation.from_rotvec(rotation_vector(angle=angle))
    logarithm = np.empty(3)
    screw_motion_least_squares.rotation_logarithm(rotation.as_matrix(), logarithm)
    assert_allclose(logarithm, rotation.as_rotvec(), atol=1e-7)


def test_rotation_logarithm_of_half_a_revolution_has_its_axis():
    """
    At exactly half a revolution, where the sign of the axis is arbitrary, the logarithm
    is the axis times the angle up to its sign.
    """
    axis = np.array([1.0, -2.0, 2.0]) / 3.0
    logarithm = np.empty(3)
    screw_motion_least_squares.rotation_logarithm(
        Rotation.from_rotvec(np.pi * axis).as_matrix(), logarithm
    )
    assert abs(logarithm @ axis) == pytest.approx(np.pi)


# %% The robust loss
def test_summed_soft_l1_cost_sums_the_costs():
    """
    The summed cost is the sum of each error's cost.
    """
    errors = np.array([[-4.0, 0.2, 1.0], [0.0, 7.0, -0.5]])
    assert screw_motion_least_squares.summed_soft_l1_cost(errors, 3.0) == pytest.approx(
        float(np.sum(screw_motion_least_squares.soft_l1_cost(errors, 3.0)))
    )
