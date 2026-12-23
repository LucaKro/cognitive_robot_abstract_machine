"""
Tests of the robust least squares refinement of a motion along a screw axis.
"""

from __future__ import annotations

# %% Imports
from dataclasses import dataclass, replace

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.spatial.transform import RigidTransform, Rotation

from semantic_digital_twin.articulation_estimation.fits import ScrewMotionParameters
from semantic_digital_twin.articulation_estimation.observations import (
    ObservationNoise,
    PoseObservations,
)
from semantic_digital_twin.articulation_estimation.refinement import (
    LinearizedPoseErrors,
    ScrewMotionRefinement,
    SoftL1Loss,
)
from .test_articulation_estimation import screw_motions


# %% Fixtures
@pytest.fixture()
def tracker_noise() -> ObservationNoise:
    """
    The noise of a good motion tracker: a millimeter and a quarter of a degree.
    """
    return ObservationNoise.isotropic(
        position_standard_deviation=0.001, orientation_standard_deviation=0.005
    )


def moved(
    *,
    parameters: ScrewMotionParameters,
    reference_pose_twist: np.ndarray,
    position_changes: np.ndarray,
    screw_axis_change: np.ndarray,
) -> ScrewMotionParameters:
    """
    :return: ``parameters`` with the pose at position zero moved by the twist in the
        parent frame and the positions and the screw axis changed.
    """
    return replace(
        parameters,
        reference_parent_T_child=RigidTransform.from_exp_coords(
            reference_pose_twist
        ).as_matrix()
        @ parameters.reference_parent_T_child,
        positions=parameters.positions + position_changes,
        screw_axis_entries=parameters.screw_axis_entries + screw_axis_change,
    )


def perturbed_guess(
    *, observations: PoseObservations, noise: ObservationNoise
) -> ScrewMotionParameters:
    """
    :return: The initial guess for the observations, moved off the fit so that every
        derivative is taken away from a minimum.
    """
    guess = ScrewMotionParameters.initial_guesses(
        observations=observations, noise=noise, count=1
    )[0]
    return moved(
        parameters=guess,
        reference_pose_twist=np.array([0.02, -0.01, 0.03, 0.01, 0.02, -0.01]),
        position_changes=np.linspace(-0.02, 0.03, len(guess.positions)),
        screw_axis_change=np.array([0.01, 0.02, -0.01, 0.02, -0.01, 0.01]),
    )


def loss_of_tracker_errors() -> SoftL1Loss:
    """
    :return: The loss the fit uses.
    """
    return SoftL1Loss(scale=ScrewMotionParameters.outlier_threshold)


@dataclass(kw_only=True)
class CentralDifferences:
    """
    The derivatives of a motion's errors taken by central differences.
    """

    reference_pose: np.ndarray
    """
    By the twist of the pose at position zero, shape (n, 6, 6).
    """

    screw_axis: np.ndarray
    """
    By the screw axis entries, shape (n, 6, 6).
    """

    positions: np.ndarray
    """
    By each observation's own position, shape (n, 6).
    """

    @classmethod
    def from_parameters(
        cls,
        *,
        parameters: ScrewMotionParameters,
        observations: PoseObservations,
        noise: ObservationNoise,
        step: float = 1e-6,
    ) -> CentralDifferences:
        """
        :return: The central differences of the errors of ``parameters`` with ``noise``.
        """
        no_twist = np.zeros(6)
        no_positions = np.zeros(len(parameters.positions))

        def derivative(
            *,
            reference_pose_twist: np.ndarray,
            position_changes: np.ndarray,
            screw_axis_change: np.ndarray,
        ) -> np.ndarray:
            """
            :return: The central difference of the errors along the change, per unit.
            """
            errors = [
                moved(
                    parameters=parameters,
                    reference_pose_twist=sign * reference_pose_twist,
                    position_changes=sign * position_changes,
                    screw_axis_change=sign * screw_axis_change,
                ).standardized_errors(observations=observations, noise=noise)
                for sign in (1.0, -1.0)
            ]
            return (errors[0] - errors[1]) / (2 * step)

        return cls(
            reference_pose=np.stack(
                [
                    derivative(
                        reference_pose_twist=step * unit,
                        position_changes=no_positions,
                        screw_axis_change=no_twist,
                    )
                    for unit in np.eye(6)
                ],
                axis=-1,
            ),
            screw_axis=np.stack(
                [
                    derivative(
                        reference_pose_twist=no_twist,
                        position_changes=no_positions,
                        screw_axis_change=step * unit,
                    )
                    for unit in np.eye(6)
                ],
                axis=-1,
            ),
            positions=derivative(
                reference_pose_twist=no_twist,
                position_changes=np.full(len(parameters.positions), step),
                screw_axis_change=no_twist,
            ),
        )

    def assert_match(self, *, linearized: LinearizedPoseErrors) -> None:
        """
        Asserts that ``linearized`` holds these derivatives, to a millionth of its
        largest.
        """
        tolerance = 1e-6 * np.max(np.abs(linearized.shared_jacobians))
        assert_allclose(
            linearized.reference_pose_jacobians, self.reference_pose, atol=tolerance
        )
        assert_allclose(
            linearized.screw_axis_jacobians, self.screw_axis, atol=tolerance
        )
        assert_allclose(linearized.position_jacobians, self.positions, atol=tolerance)


# %% The loss
def test_soft_l1_loss_derivatives_match_central_differences():
    """
    The slopes and curvatures are the derivatives of the costs.
    """
    loss = SoftL1Loss(scale=3.0)
    errors = np.array([-40.0, -3.0, -0.1, 0.0, 0.5, 3.0, 12.0])
    step = 1e-5
    assert_allclose(
        loss.slopes(errors=errors),
        (loss.costs(errors=errors + step) - loss.costs(errors=errors - step))
        / (2 * step),
        atol=1e-8,
    )
    assert_allclose(
        loss.curvatures(errors=errors),
        (loss.slopes(errors=errors + step) - loss.slopes(errors=errors - step))
        / (2 * step),
        atol=1e-8,
    )


# %% Linearized errors
@pytest.mark.parametrize("motion_name", list(screw_motions()))
def test_linearized_errors_match_central_differences(
    motion_name: str, tracker_noise: ObservationNoise
):
    """
    The derivatives by the twist of the pose at position zero, by each position and by
    the screw axis agree with central differences of the errors.
    """
    observations = screw_motions()[motion_name].observe(noise=tracker_noise, seed=1)
    parameters = perturbed_guess(observations=observations, noise=tracker_noise)
    linearized = parameters.linearized_errors(
        observations=observations, noise=tracker_noise, loss=loss_of_tracker_errors()
    )
    CentralDifferences.from_parameters(
        parameters=parameters, observations=observations, noise=tracker_noise
    ).assert_match(linearized=linearized)


@pytest.mark.parametrize(
    "orientation_standard_deviations",
    [
        np.array([np.inf, 0.003, 0.008]),
        np.array([0.003, 0.008, np.inf]),
        np.array([np.inf, np.inf, np.inf]),
    ],
    ids=["free x", "free z", "all free"],
)
@pytest.mark.parametrize("motion_name", list(screw_motions()))
def test_linearized_errors_with_unobserved_axes_match_central_differences(
    motion_name: str,
    orientation_standard_deviations: np.ndarray,
    tracker_noise: ObservationNoise,
):
    """
    With an axis or all three unobserved and the others weighed unequally, the
    derivatives of the tilt's sine and of the positions agree with central differences.
    """
    observations = screw_motions()[motion_name].observe(noise=tracker_noise, seed=1)
    noise = ObservationNoise(
        position_standard_deviation=0.001,
        orientation_standard_deviations=orientation_standard_deviations,
    )
    parameters = perturbed_guess(observations=observations, noise=noise)
    linearized = parameters.linearized_errors(
        observations=observations, noise=noise, loss=loss_of_tracker_errors()
    )
    CentralDifferences.from_parameters(
        parameters=parameters, observations=observations, noise=noise
    ).assert_match(linearized=linearized)


def test_normal_equations_sum_the_weighted_derivatives(tracker_noise: ObservationNoise):
    """
    The Gauss-Newton equations are the derivatives weighted by the loss's curvature and
    slope, summed over the observations.
    """
    observations = screw_motions()["helical"].observe(noise=tracker_noise, seed=2)
    loss = loss_of_tracker_errors()
    linearized = perturbed_guess(
        observations=observations, noise=tracker_noise
    ).linearized_errors(observations=observations, noise=tracker_noise, loss=loss)
    curvatures = loss.curvatures(errors=linearized.errors)
    slopes = loss.slopes(errors=linearized.errors)
    stacked = linearized.shared_jacobians.reshape(-1, 12)
    equations = linearized.normal_equations

    assert_allclose(
        equations.shared_hessian, stacked.T @ (curvatures.reshape(-1, 1) * stacked)
    )
    assert_allclose(equations.shared_gradient, stacked.T @ slopes.ravel())
    assert_allclose(
        equations.position_hessians,
        np.sum(curvatures * linearized.position_jacobians**2, axis=1),
    )
    assert_allclose(
        equations.coupling,
        np.sum(
            linearized.shared_jacobians
            * (curvatures * linearized.position_jacobians)[:, :, None],
            axis=1,
        ).T,
    )


# %% The gauge
@pytest.mark.parametrize("motion_name", list(screw_motions()))
def test_fixing_the_gauge_keeps_the_motion(
    motion_name: str, tracker_noise: ObservationNoise
):
    """
    A refinement without steps only reparametrizes the motion: it predicts the same
    poses, with the first position zero, the last positive and the standardized screw
    axis of length one.
    """
    observations = screw_motions()[motion_name].observe(noise=tracker_noise, seed=1)
    parameters = perturbed_guess(observations=observations, noise=tracker_noise)
    shifted = replace(
        parameters,
        positions=-(parameters.positions + 0.3),
        screw_axis_entries=-parameters.screw_axis_entries,
        reference_parent_T_child=RigidTransform.from_exp_coords(
            -0.3 * parameters.screw_axis_entries
        ).as_matrix()
        @ parameters.reference_parent_T_child,
    )

    fixed = ScrewMotionRefinement(
        observations=observations, noise=tracker_noise, loss=loss_of_tracker_errors()
    ).refine(parameters=shifted, iteration_count=0)

    assert_allclose(
        fixed.predicted_parent_T_child_stack,
        parameters.predicted_parent_T_child_stack,
        atol=1e-12,
    )
    assert fixed.positions[0] == 0
    assert fixed.positions[-1] > 0
    assert np.linalg.norm(
        fixed.screw_axis_entries
        / tracker_noise.exponential_coordinate_standard_deviations
    ) == pytest.approx(1)


# %% The refinement
@pytest.mark.parametrize("motion_name", list(screw_motions()))
def test_refinement_ends_where_no_step_lowers_the_loss(
    motion_name: str, tracker_noise: ObservationNoise
):
    """
    With the first and the last observation jumped, which alone fix where position zero
    lies and the unit of the positions, the refinement still ends at a minimum.
    """
    observations = screw_motions()[motion_name].observe(noise=tracker_noise, seed=5)
    jumped_stack = observations.parent_T_child_stack.copy()
    jumped_stack[[0, -1], :3, 3] += 0.05 * np.array([[0, 0.6, 0.8], [1, 0, 0]])
    jumped_stack[[0, -1], :3, :3] = (
        Rotation.from_rotvec([[0.2, 0, 0], [0, 0, -0.2]])
        * Rotation.from_matrix(jumped_stack[[0, -1], :3, :3])
    ).as_matrix()
    jumped = PoseObservations(parent_T_child_stack=jumped_stack)
    refinement = ScrewMotionRefinement(
        observations=jumped,
        noise=tracker_noise,
        loss=SoftL1Loss(scale=ScrewMotionParameters.outlier_threshold),
    )

    refined = refinement.refine_lowest(
        starts=ScrewMotionParameters.initial_guesses(
            observations=jumped,
            noise=tracker_noise,
            count=ScrewMotionParameters.refined_guess_count,
        )
    )

    loss = refinement.summed_loss(parameters=refined)
    refined_further = refinement.refine(
        parameters=refined, iteration_count=refinement.maximum_iteration_count
    )
    assert loss - refinement.summed_loss(parameters=refined_further) < 1e-6 * loss


def test_refinement_goes_on_with_the_lowest_start(tracker_noise: ObservationNoise):
    """
    Of a start far off the motion and the best initial guess, the refinement goes on
    with the one that is lower after screening, and ends no higher than either refined
    alone.
    """
    observations = screw_motions()["revolute"].observe(noise=tracker_noise, seed=4)
    best_guess = ScrewMotionParameters.initial_guesses(
        observations=observations, noise=tracker_noise, count=1
    )[0]
    far_off = replace(
        best_guess,
        screw_axis_entries=np.array([0.0, 0.3, -1.0, 0.5, 0.2, 0.1]),
    )
    refinement = ScrewMotionRefinement(
        observations=observations,
        noise=tracker_noise,
        loss=SoftL1Loss(scale=ScrewMotionParameters.outlier_threshold),
    )

    refined = refinement.refine_lowest(starts=[far_off, best_guess])

    alone = [
        refinement.summed_loss(
            parameters=refinement.refine(
                parameters=start,
                iteration_count=refinement.screening_iteration_count
                + refinement.maximum_iteration_count,
            )
        )
        for start in (far_off, best_guess)
    ]
    assert refinement.summed_loss(parameters=refined) <= min(alone) * (1 + 1e-6)


def test_refined_steps_turn_by_less_than_half_a_revolution(
    tracker_noise: ObservationNoise,
):
    """
    Consecutive observed poses are less than half a revolution apart, so even from a
    start far off the motion, no step between consecutive refined positions turns the
    child by more than half a revolution, and the refined motion explains the poses as
    well as one refined from the best guess.
    """
    observations = screw_motions()["revolute"].observe(noise=tracker_noise, seed=4)
    best_guess = ScrewMotionParameters.initial_guesses(
        observations=observations, noise=tracker_noise, count=1
    )[0]
    far_off = replace(
        best_guess,
        screw_axis_entries=np.array([0.0, 0.3, -1.0, 0.5, 0.2, 0.1]),
    )
    refinement = ScrewMotionRefinement(
        observations=observations,
        noise=tracker_noise,
        loss=SoftL1Loss(scale=ScrewMotionParameters.outlier_threshold),
    )

    refined, refined_from_best_guess = (
        refinement.refine(
            parameters=start,
            iteration_count=refinement.screening_iteration_count
            + refinement.maximum_iteration_count,
        )
        for start in (far_off, best_guess)
    )

    turns = np.diff(refined.positions) * np.linalg.norm(refined.screw_axis_entries[:3])
    assert np.max(np.abs(turns)) <= np.pi
    assert refinement.summed_loss(parameters=refined) == pytest.approx(
        refinement.summed_loss(parameters=refined_from_best_guess), rel=1e-6
    )
