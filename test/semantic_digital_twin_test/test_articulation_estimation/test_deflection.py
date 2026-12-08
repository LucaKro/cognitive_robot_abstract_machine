"""
Tests of observing a grasped handle through a compliant grasp: the gripper's poses from
kinematics with the deflection the estimated wrench implies taken out.
"""

from __future__ import annotations

# %% Imports
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pytest
from numpy.testing import assert_allclose
from scipy.spatial.transform import Rotation
from typing_extensions import Callable

from semantic_digital_twin.articulation_estimation.deflection import (
    DeflectionCorrection,
    EffortError,
    GraspCompliance,
    HandleObservations,
    WrenchesOnHandle,
)
from semantic_digital_twin.articulation_estimation.exceptions import (
    InvalidComplianceError,
    InvalidNeighborCountError,
    MismatchedWrenchCountError,
    TooFewObservationsError,
)
from semantic_digital_twin.articulation_estimation.hypotheses import (
    ScrewMotionHypotheses,
    ScrewMotionHypothesis,
)
from semantic_digital_twin.articulation_estimation.observations import (
    ObservationNoise,
    PoseObservations,
)
from semantic_digital_twin.articulation_estimation.priors import ArticulationPrior
from semantic_digital_twin.articulation_estimation.uncertainty import (
    KnownErrorCorrelation,
)
from .test_hypotheses import hinge_through
from .test_priors import angle_between, slide_along


# %% Helpers
def compliance(
    *, translational_stiffness: float = 500.0, play: float = 0.0
) -> GraspCompliance:
    """
    :return: A grasp stiff about its x and y axes and free about its z axis.
    """
    return GraspCompliance(
        translational_stiffness=translational_stiffness,
        rotational_stiffnesses=np.array([20.0, 20.0, 0.0]),
        play=play,
    )


def correction(
    *,
    grasp: GraspCompliance,
    effort_error: EffortError,
    kinematic_noise: ObservationNoise,
) -> DeflectionCorrection:
    """
    :return: The correction of a robot whose kinematics are observed at 100 Hz with
        errors correlated for 0.05 s.
    """
    return DeflectionCorrection(
        compliance=grasp,
        effort_error=effort_error,
        kinematic_noise=kinematic_noise,
        kinematic_correlation=KnownErrorCorrelation(
            correlation_seconds=0.05, observation_rate=100.0
        ),
    )


def exact_effort() -> EffortError:
    """
    :return: Wrench estimates without any error, used as they come.
    """
    return EffortError(
        force_noise_standard_deviation=0.0,
        torque_noise_standard_deviation=0.0,
        force_bias_standard_deviation=0.0,
        torque_bias_standard_deviation=0.0,
        neighbor_count=0,
    )


def exact_kinematics() -> ObservationNoise:
    """
    :return: Kinematics without any error.
    """
    return ObservationNoise.isotropic(
        position_standard_deviation=0.0, orientation_standard_deviation=0.0
    )


def door_handle_poses(*, count: int) -> npt.NDArray[np.float64]:
    """
    :return: A handle 0.4 m from a vertical hinge through the origin, turned by up to
        0.35 rad, its z axis along the hinge, stacked to shape (count, 4, 4).
    """
    angles = np.linspace(0.0, 0.35, count)
    turns = Rotation.from_rotvec(np.outer(angles, [0.0, 0.0, 1.0]))
    stack = np.tile(np.eye(4), (count, 1, 1))
    stack[:, :3, :3] = turns.as_matrix()
    stack[:, :3, 3] = turns.apply([0.4, 0.0, 0.9])
    return stack


def drawer_handle_poses(*, count: int) -> npt.NDArray[np.float64]:
    """
    :return: A handle pulled 0.25 m along the x axis, stacked to shape (count, 4, 4).
    """
    stack = np.tile(np.eye(4), (count, 1, 1))
    stack[:, :3, 3] = np.outer(np.linspace(0.0, 0.25, count), [1.0, 0.0, 0.0]) + [
        0.5,
        0.1,
        0.8,
    ]
    return stack


def deflected_grippers(
    *,
    handle_poses: npt.NDArray[np.float64],
    wrenches: WrenchesOnHandle,
    grasp: GraspCompliance,
) -> PoseObservations:
    """
    :return: Where the gripper is while it holds each handle pose with the wrench of
        the same index through a linear spring of ``grasp``, its play taken up along
        the force.
    """
    stack = handle_poses.copy()
    force_magnitudes = np.linalg.norm(wrenches.forces, axis=1, keepdims=True)
    stack[:, :3, 3] += (
        wrenches.forces / grasp.translational_stiffness
        + grasp.play * wrenches.forces / force_magnitudes
    )
    torques_in_handle = np.einsum(
        "nji,nj->ni", handle_poses[:, :3, :3], wrenches.torques
    )
    stiff = grasp.rotational_stiffnesses > 0.0
    turns = np.zeros_like(torques_in_handle)
    turns[:, stiff] = torques_in_handle[:, stiff] / grasp.rotational_stiffnesses[stiff]
    stack[:, :3, :3] = handle_poses[:, :3, :3] @ Rotation.from_rotvec(turns).as_matrix()
    return PoseObservations(parent_T_child_stack=stack)


def smooth_wrenches(*, count: int, seed: int) -> WrenchesOnHandle:
    """
    :return: Wrenches on the handle that change smoothly: forces of up to about 20 N
        and torques about the stiff axes of up to about 1 Nm, in the parent frame.
    """
    random_numbers = np.random.default_rng(seed)
    phases = np.linspace(0.0, np.pi, count)[:, np.newaxis]
    return WrenchesOnHandle(
        forces=20.0 * np.sin(phases + random_numbers.uniform(0, np.pi, 3)),
        torques=np.sin(phases + random_numbers.uniform(0, np.pi, 3)) * [1.0, 1.0, 0.0],
    )


@dataclass(kw_only=True)
class StraightPush:
    """
    A gripper commanded along a straight line while it holds a handle.
    """

    gripper_poses: PoseObservations
    """
    The gripper's commanded poses.
    """

    wrenches: WrenchesOnHandle
    """
    The wrench the grasp's spring exerts on the handle at each pose.
    """


def gripper_pushed_along_the_door_tangent(
    *, count: int, grasp: GraspCompliance
) -> StraightPush:
    """
    :return: A gripper commanded straight along the tangent of the door of
        :func:`door_handle_poses` at its start, its orientation never turning, with the
        force its spring exerts on the handle where the door holds it on its arc.
    """
    radius = 0.4
    tangent_travel = np.linspace(0.0, 0.14, count)
    gripper = np.tile(np.eye(4), (count, 1, 1))
    gripper[:, :3, 3] = np.column_stack(
        [np.full(count, radius), tangent_travel, np.full(count, 0.9)]
    )
    horizontal = gripper[:, :2, 3]
    handle = np.column_stack(
        [
            radius * horizontal / np.linalg.norm(horizontal, axis=1, keepdims=True),
            np.full(count, 0.9),
        ]
    )
    forces = grasp.translational_stiffness * (gripper[:, :3, 3] - handle)
    return StraightPush(
        gripper_poses=PoseObservations(parent_T_child_stack=gripper),
        wrenches=WrenchesOnHandle(forces=forces, torques=np.zeros((count, 3))),
    )


def door_hinge() -> ArticulationPrior:
    """
    :return: The belief in the door's true hinge, 5° and 2 cm wide.
    """
    return hinge_through(
        point=np.zeros(3),
        direction=np.array([0.0, 0.0, 1.0]),
        direction_degrees=5.0,
        line=0.02,
    )


def door_against_a_slide(
    *, observations: PoseObservations, weighing: HandleObservations
) -> ScrewMotionHypotheses:
    """
    :return: :func:`door_hinge` at even odds against a slide along the door's first
        motion, updated with ``observations`` weighed by the noise, model error and
        correlation of ``weighing``.
    """
    hypotheses = ScrewMotionHypotheses.from_favored_belief(
        favored=door_hinge(),
        favored_probability=0.5,
        alternatives=[
            slide_along(direction=np.array([0.0, 1.0, 0.0]), direction_degrees=10.0)
        ],
        noise=weighing.noise,
        model_error=weighing.model_error,
        error_correlation=weighing.error_correlation,
    )
    hypotheses.update(observations=observations)
    return hypotheses


# %% Exact recovery
@pytest.mark.parametrize("handle_poses", [door_handle_poses, drawer_handle_poses])
def test_a_noise_free_linear_spring_is_taken_out_exactly(
    handle_poses: Callable[..., npt.NDArray[np.float64]],
):
    """
    Without errors in the wrench, the corrected observations are the handle's poses.
    """
    grasp = compliance()
    handle = handle_poses(count=40)
    wrenches = smooth_wrenches(count=40, seed=1)
    corrected = correction(
        grasp=grasp, effort_error=exact_effort(), kinematic_noise=exact_kinematics()
    ).observe_handle(
        gripper_poses=deflected_grippers(
            handle_poses=handle, wrenches=wrenches, grasp=grasp
        ),
        wrenches_on_handle=wrenches,
    )
    assert_allclose(corrected.observations.parent_T_child_stack, handle, atol=1e-12)


def test_the_wrench_on_the_gripper_corrects_with_the_opposite_sign():
    """
    A robot's effort estimate gives the wrench the handle exerts on the gripper; built
    from it, the correction takes the deflection out as from the wrench on the handle.
    """
    grasp = compliance()
    handle = door_handle_poses(count=40)
    on_handle = smooth_wrenches(count=40, seed=8)
    corrected = correction(
        grasp=grasp, effort_error=exact_effort(), kinematic_noise=exact_kinematics()
    ).observe_handle(
        gripper_poses=deflected_grippers(
            handle_poses=handle, wrenches=on_handle, grasp=grasp
        ),
        wrenches_on_handle=WrenchesOnHandle.from_wrenches_on_gripper(
            forces=-on_handle.forces, torques=-on_handle.torques
        ),
    )
    assert_allclose(corrected.observations.parent_T_child_stack, handle, atol=1e-12)


# %% Self-confirmation
def test_the_handle_turns_where_the_commanded_gripper_slides():
    """
    A gripper commanded along a straight line while the door holds the handle on its arc
    reports a slide; weighed alike, with the wrench's noise and bias, the corrected
    observations show the hinge where it is.
    """
    grasp = compliance()
    effort_error = EffortError(
        force_noise_standard_deviation=1.0,
        torque_noise_standard_deviation=0.05,
        force_bias_standard_deviation=0.3,
        torque_bias_standard_deviation=0.01,
        neighbor_count=5,
    )
    kinematic_noise = ObservationNoise.isotropic(
        position_standard_deviation=0.0005, orientation_standard_deviation=0.002
    )
    source = correction(
        grasp=grasp, effort_error=effort_error, kinematic_noise=kinematic_noise
    )
    push = gripper_pushed_along_the_door_tangent(count=150, grasp=grasp)
    wrenches = push.wrenches
    random_numbers = np.random.default_rng(2)
    stack = push.gripper_poses.parent_T_child_stack.copy()
    stack[:, :3, 3] += random_numbers.normal(
        scale=kinematic_noise.position_standard_deviation, size=(150, 3)
    )
    stack[:, :3, :3] = (
        stack[:, :3, :3]
        @ Rotation.from_rotvec(
            random_numbers.normal(
                scale=kinematic_noise.orientation_standard_deviations, size=(150, 3)
            )
        ).as_matrix()
    )
    measured = WrenchesOnHandle(
        forces=wrenches.forces
        + random_numbers.normal(
            scale=effort_error.force_bias_standard_deviation, size=3
        )
        + random_numbers.normal(
            scale=effort_error.force_noise_standard_deviation,
            size=wrenches.forces.shape,
        ),
        torques=wrenches.torques
        + (
            random_numbers.normal(
                scale=effort_error.torque_bias_standard_deviation, size=3
            )
            + random_numbers.normal(
                scale=effort_error.torque_noise_standard_deviation,
                size=wrenches.torques.shape,
            )
        )
        * grasp.stiff_axes,
    )
    corrected = source.observe_handle(
        gripper_poses=PoseObservations(parent_T_child_stack=stack),
        wrenches_on_handle=measured,
    )
    neighbor_count = effort_error.neighbor_count
    kinematic = PoseObservations(
        parent_T_child_stack=stack[neighbor_count : len(stack) - neighbor_count]
    )

    seen_kinematically = door_against_a_slide(
        observations=kinematic, weighing=corrected
    )
    seen_corrected = door_against_a_slide(
        observations=corrected.observations, weighing=corrected
    )

    assert seen_kinematically.probabilities[0] < 0.01
    assert seen_corrected.probabilities[0] > 0.75
    line = seen_corrected.hypotheses[0].fit.axis_line_estimate(
        error_correlation=corrected.error_correlation
    )
    belief = door_hinge()
    assert (
        angle_between(first=line.direction, second=np.array([0.0, 0.0, 1.0]))
        < belief.direction_standard_deviation
    )
    assert np.linalg.norm(line.point[:2]) < belief.line_standard_deviation


# %% Calibration
def test_the_stated_noise_matches_the_spread_of_the_corrected_positions():
    """
    Over many runs, the corrected positions scatter about the handle's as the stated
    noise says within a run, by the stated model error of the bias between runs, and
    stay correlated as long as the stated correlation.
    """
    grasp = compliance(play=0.002)
    effort_error = EffortError(
        force_noise_standard_deviation=2.0,
        torque_noise_standard_deviation=0.05,
        force_bias_standard_deviation=0.5,
        torque_bias_standard_deviation=0.01,
        neighbor_count=4,
    )
    source = correction(
        grasp=grasp,
        effort_error=effort_error,
        kinematic_noise=ObservationNoise.isotropic(
            position_standard_deviation=0.0, orientation_standard_deviation=0.0
        ),
    )
    handle = drawer_handle_poses(count=400)
    wrenches = smooth_wrenches(count=400, seed=3)
    gripper = deflected_grippers(handle_poses=handle, wrenches=wrenches, grasp=grasp)
    random_numbers = np.random.default_rng(4)
    standardized_within_runs, run_means, correlation_times = [], [], []
    for _ in range(200):
        measured = WrenchesOnHandle(
            forces=wrenches.forces
            + random_numbers.normal(
                scale=effort_error.force_bias_standard_deviation, size=3
            )
            + random_numbers.normal(
                scale=effort_error.force_noise_standard_deviation,
                size=wrenches.forces.shape,
            ),
            torques=wrenches.torques,
        )
        corrected = source.observe_handle(
            gripper_poses=gripper,
            wrenches_on_handle=measured,
        )
        errors = (
            corrected.observations.parent_T_child_stack[:, :3, 3]
            - handle[
                effort_error.neighbor_count : len(handle) - effort_error.neighbor_count,
                :3,
                3,
            ]
        )
        run_means.append(errors.mean(axis=0))
        noise_only = errors - errors.mean(axis=0)
        standardized_within_runs.append(
            noise_only / corrected.noise.position_standard_deviation
        )
        batches = noise_only[: len(noise_only) // 40 * 40].reshape(-1, 40, 3)
        correlation_times.append(40 * np.var(batches.mean(axis=1)) / np.var(noise_only))

    effort_spread = (
        effort_error.force_noise_standard_deviation
        / np.sqrt(effort_error.filter_length)
        / grasp.translational_stiffness
    )
    assert corrected.noise.position_standard_deviation == pytest.approx(effort_spread)
    assert np.var(np.concatenate(standardized_within_runs)) == pytest.approx(
        1.0, rel=0.1
    )
    assert np.std(np.concatenate(run_means)) == pytest.approx(
        corrected.model_error.standard_deviations.position_standard_deviation,
        rel=0.15,
    )
    assert np.median(correlation_times) == pytest.approx(
        corrected.error_correlation.correlation_observations, rel=0.2
    )


@pytest.mark.parametrize("share", [0.1, 0.5, 1.0])
def test_the_bias_offsets_the_mean_of_every_share_of_a_run_alike(share: float):
    """
    A hypothesis updated as the motion arrives states the spread of the mean error of
    the poses it has seen so far as the runs show it, the wrench bias offsetting every
    pose of a run alike however many have arrived.
    """
    grasp = compliance()
    effort_error = EffortError(
        force_noise_standard_deviation=2.0,
        torque_noise_standard_deviation=0.0,
        force_bias_standard_deviation=0.5,
        torque_bias_standard_deviation=0.0,
        neighbor_count=4,
    )
    kinematic_noise = ObservationNoise.isotropic(
        position_standard_deviation=0.0005, orientation_standard_deviation=0.002
    )
    source = correction(
        grasp=grasp, effort_error=effort_error, kinematic_noise=kinematic_noise
    )
    handle = drawer_handle_poses(count=400)
    wrenches = smooth_wrenches(count=400, seed=3)
    gripper = deflected_grippers(handle_poses=handle, wrenches=wrenches, grasp=grasp)
    kept = handle[
        effort_error.neighbor_count : len(handle) - effort_error.neighbor_count
    ]
    random_numbers = np.random.default_rng(7)
    runs = []
    for _ in range(200):
        observed = gripper.parent_T_child_stack.copy()
        observed[:, :3, 3] += random_numbers.normal(
            scale=kinematic_noise.position_standard_deviation, size=(400, 3)
        )
        observed[:, :3, :3] = (
            observed[:, :3, :3]
            @ Rotation.from_rotvec(
                random_numbers.normal(
                    scale=kinematic_noise.orientation_standard_deviations,
                    size=(400, 3),
                )
            ).as_matrix()
        )
        measured = WrenchesOnHandle(
            forces=wrenches.forces
            + random_numbers.normal(
                scale=effort_error.force_bias_standard_deviation, size=3
            )
            + random_numbers.normal(
                scale=effort_error.force_noise_standard_deviation,
                size=wrenches.forces.shape,
            ),
            torques=wrenches.torques,
        )
        runs.append(
            source.observe_handle(
                gripper_poses=PoseObservations(parent_T_child_stack=observed),
                wrenches_on_handle=measured,
            )
        )
    first = runs[0]
    hypothesis = ScrewMotionHypothesis(
        prior=slide_along(direction=np.array([1.0, 0.0, 0.0]), direction_degrees=10.0),
        prior_probability=1.0,
        noise=first.noise,
        model_error=first.model_error,
        error_correlation=first.error_correlation,
    )
    count = len(kept)
    for arrived in sorted(
        {
            max(int(fraction * count), 10)
            for fraction in (0.1, 0.5, 1.0)
            if fraction <= share
        }
    ):
        hypothesis.update(
            observations=PoseObservations(
                parent_T_child_stack=first.observations.parent_T_child_stack[:arrived]
            )
        )
    used = slice(0, arrived, hypothesis.used_stride)
    used_count = len(range(arrived)[used])
    run_means = [
        np.mean(
            run.observations.parent_T_child_stack[used, :3, 3] - kept[used, :3, 3],
            axis=0,
        )
        for run in runs
    ]

    stated = hypothesis.used_noise.position_standard_deviation * np.sqrt(
        hypothesis.correlation_time / used_count
    )
    assert np.std(np.concatenate(run_means)) == pytest.approx(stated, rel=0.15)


# %% Play
def test_the_play_is_taken_up_along_the_force():
    """
    Under a force the gripper has moved the play's width along it before the spring
    holds the handle, so the correction takes out the play with the deflection.
    """
    grasp = compliance(play=0.003)
    handle = drawer_handle_poses(count=30)
    wrenches = smooth_wrenches(count=30, seed=5)
    corrected = correction(
        grasp=grasp, effort_error=exact_effort(), kinematic_noise=exact_kinematics()
    ).observe_handle(
        gripper_poses=deflected_grippers(
            handle_poses=handle, wrenches=wrenches, grasp=grasp
        ),
        wrenches_on_handle=wrenches,
    )
    assert_allclose(corrected.observations.parent_T_child_stack, handle, atol=1e-12)


# %% Wrong stiffness
def test_a_wrong_stiffness_leaves_the_difference_of_the_deflections():
    """
    Assuming a stiffer grasp than the true one leaves the part of the deflection the
    assumption misses, :math:`(1/k_{true} - 1/k_{assumed}) F`.
    """
    true_grasp = compliance(translational_stiffness=400.0)
    assumed_grasp = compliance(translational_stiffness=600.0)
    handle = drawer_handle_poses(count=30)
    wrenches = smooth_wrenches(count=30, seed=6)
    corrected = correction(
        grasp=assumed_grasp,
        effort_error=exact_effort(),
        kinematic_noise=exact_kinematics(),
    ).observe_handle(
        gripper_poses=deflected_grippers(
            handle_poses=handle, wrenches=wrenches, grasp=true_grasp
        ),
        wrenches_on_handle=wrenches,
    )
    assert_allclose(
        corrected.observations.parent_T_child_stack[:, :3, 3] - handle[:, :3, 3],
        (
            1 / true_grasp.translational_stiffness
            - 1 / assumed_grasp.translational_stiffness
        )
        * wrenches.forces,
        atol=1e-12,
    )


# %% Free axis
def test_the_free_axis_of_the_grasp_is_unobserved():
    """
    The orientation about an axis the grasp turns freely about is not observed; the
    stiff axes carry the kinematics' noise and the torque's.
    """
    grasp = compliance()
    effort_error = EffortError(
        force_noise_standard_deviation=1.0,
        torque_noise_standard_deviation=0.04,
        force_bias_standard_deviation=0.0,
        torque_bias_standard_deviation=0.0,
        neighbor_count=2,
    )
    kinematic_noise = ObservationNoise.isotropic(
        position_standard_deviation=0.0005, orientation_standard_deviation=0.002
    )
    noise = correction(
        grasp=grasp, effort_error=effort_error, kinematic_noise=kinematic_noise
    ).noise
    torque_spread = (
        effort_error.torque_noise_standard_deviation
        / np.sqrt(effort_error.filter_length)
        / grasp.rotational_stiffnesses[:2]
    )
    assert np.isinf(noise.orientation_standard_deviations[2])
    assert_allclose(
        noise.orientation_standard_deviations[:2],
        np.hypot(kinematic_noise.orientation_standard_deviations[:2], torque_spread),
    )


# %% Invalid input
@pytest.mark.parametrize(
    "translational_stiffness, rotational_stiffnesses, play",
    [
        (0.0, np.array([20.0, 20.0, 0.0]), 0.0),
        (500.0, np.array([-1.0, 20.0, 0.0]), 0.0),
        (500.0, np.array([20.0, 20.0]), 0.0),
        (500.0, np.array([20.0, 20.0, 0.0]), -0.001),
        (500.0, np.array([20.0, 0.0, 0.0]), 0.0),
    ],
)
def test_an_invalid_compliance_raises(
    translational_stiffness: float,
    rotational_stiffnesses: npt.NDArray[np.float64],
    play: float,
):
    """
    A grasp needs a positive translational stiffness, three rotational stiffnesses none
    negative and not exactly two zero, and a play that is not negative.
    """
    with pytest.raises(InvalidComplianceError):
        GraspCompliance(
            translational_stiffness=translational_stiffness,
            rotational_stiffnesses=rotational_stiffnesses,
            play=play,
        )


def test_a_wrench_per_pose_is_required():
    """
    A pose without its own wrench estimate cannot be corrected.
    """
    with pytest.raises(MismatchedWrenchCountError):
        correction(
            grasp=compliance(),
            effort_error=exact_effort(),
            kinematic_noise=exact_kinematics(),
        ).observe_handle(
            gripper_poses=PoseObservations(
                parent_T_child_stack=drawer_handle_poses(count=10)
            ),
            wrenches_on_handle=WrenchesOnHandle(
                forces=np.zeros((9, 3)), torques=np.zeros((9, 3))
            ),
        )


def test_a_negative_neighbor_count_raises():
    """
    No wrench can be averaged over fewer than its own estimate.
    """
    with pytest.raises(InvalidNeighborCountError):
        EffortError(
            force_noise_standard_deviation=0.0,
            torque_noise_standard_deviation=0.0,
            force_bias_standard_deviation=0.0,
            torque_bias_standard_deviation=0.0,
            neighbor_count=-1,
        )


@pytest.mark.parametrize("missing_count", [1, 8])
def test_too_few_poses_to_average_the_wrenches_over_raise(missing_count: int):
    """
    Averaging drops the first and last :attr:`EffortError.neighbor_count` poses, so a
    run needs that many more poses than an estimate does.
    """
    effort_error = EffortError(
        force_noise_standard_deviation=0.0,
        torque_noise_standard_deviation=0.0,
        force_bias_standard_deviation=0.0,
        torque_bias_standard_deviation=0.0,
        neighbor_count=4,
    )
    required_observation_count = (
        2 * effort_error.neighbor_count + PoseObservations.required_observation_count
    )
    count = required_observation_count - missing_count
    with pytest.raises(TooFewObservationsError) as raised:
        correction(
            grasp=compliance(),
            effort_error=effort_error,
            kinematic_noise=exact_kinematics(),
        ).observe_handle(
            gripper_poses=PoseObservations(
                parent_T_child_stack=drawer_handle_poses(count=count)
            ),
            wrenches_on_handle=WrenchesOnHandle(
                forces=np.zeros((count, 3)), torques=np.zeros((count, 3))
            ),
        )
    assert raised.value.observation_count == count
    assert raised.value.required_observation_count == required_observation_count
