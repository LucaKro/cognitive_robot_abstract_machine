"""
Tests of the joint dynamics experiment on simulated parts.
"""

from __future__ import annotations

# %% Imports
import mujoco
import numpy as np
import pytest

from experiments.joint_dynamics_estimation.evaluation import (
    ComparedParameter,
    JointDynamicsExperiment,
    KindSummary,
    PartEstimate,
)
from experiments.joint_dynamics_estimation.runner import summary_table
from experiments.joint_dynamics_estimation.simulated_joints import (
    CompliantPull,
    PartKind,
    SimulatedPart,
)
from semantic_digital_twin.joint_dynamics_estimation.measurement_noise import (
    MeasurementNoise,
)


# %% Fixtures
@pytest.fixture
def door() -> SimulatedPart:
    """
    A 15 kg door with damping 0.8, dry friction 0.6 and a spring of 1.5.
    """
    return SimulatedPart(
        kind=PartKind.DOOR, mass=15.0, damping=0.8, dry_friction=0.6, stiffness=1.5
    )


@pytest.fixture
def opening_pull() -> CompliantPull:
    """
    A pull that opens a door, closes it partly, opens it further and closes it again.
    """
    return CompliantPull(
        waypoints=[0.0, 0.8, 0.5, 0.9, 0.3],
        durations=[2.5, 1.0, 1.5, 2.0],
        stiffness=200.0,
        damping=20.0,
    )


# %% Simulated parts
def test_drawer_slides_and_door_turns(door: SimulatedPart) -> None:
    drawer = SimulatedPart(
        kind=PartKind.DRAWER, mass=5.0, damping=8.0, dry_friction=3.0
    )
    timestep = CompliantPull.simulation_timestep
    assert (
        drawer.create_model(timestep=timestep).jnt_type[0]
        == mujoco.mjtJoint.mjJNT_SLIDE
    )
    assert (
        door.create_model(timestep=timestep).jnt_type[0] == mujoco.mjtJoint.mjJNT_HINGE
    )


def test_latch_pushes_with_its_force_one_width_away() -> None:
    part = SimulatedPart(
        kind=PartKind.LATCHED_DOOR,
        mass=10.0,
        damping=1.0,
        dry_friction=0.5,
        latch_force=3.0,
    )
    assert part.latch_torque(position=part.latch_position) == 0.0
    assert part.latch_torque(
        position=part.latch_position + part.latch_width
    ) == pytest.approx(part.latch_force)


def test_pull_starts_at_its_first_and_ends_at_its_last_waypoint(
    opening_pull: CompliantPull,
) -> None:
    assert opening_pull.planned_position(time=0.0) == opening_pull.waypoints[0]
    assert (
        opening_pull.planned_position(time=opening_pull.duration)
        == opening_pull.waypoints[-1]
    )


def test_pull_rests_at_its_first_waypoint_before_it_starts(
    opening_pull: CompliantPull,
) -> None:
    assert opening_pull.planned_position(time=-0.001) == opening_pull.waypoints[0]


def test_pull_applies_no_force_to_a_resting_part_at_its_start(
    door: SimulatedPart, opening_pull: CompliantPull
) -> None:
    recording = opening_pull.record(
        part=door,
        sampling_period=0.002,
        noise=MeasurementNoise(
            generalized_force_standard_deviation=0.0, position_standard_deviation=0.0
        ),
        random=np.random.default_rng(0),
    )
    assert recording.generalized_forces[0] == pytest.approx(0.0, abs=0.01)


def test_estimate_of_a_noise_free_door_is_close_to_the_truth(
    door: SimulatedPart, opening_pull: CompliantPull
) -> None:
    """
    MuJoCo softens dry friction near standstill, which the law does not model, so even
    without noise the estimate is close to, not at, the truth.
    """
    estimate = PartEstimate.from_simulation(
        part=door,
        pull=opening_pull,
        sampling_period=0.002,
        noise=MeasurementNoise(
            generalized_force_standard_deviation=0.0, position_standard_deviation=0.0
        ),
        random=np.random.default_rng(0),
    )
    assert estimate.estimated_values == pytest.approx(estimate.true_values, rel=0.02)


# %% Coverage
def test_summary_counts_the_errors_within_one_and_two_standard_deviations() -> None:
    estimates = [
        PartEstimate(
            kind=PartKind.DOOR,
            true_values=[1.0, 1.0, 1.0],
            estimated_values=[1.0 + error, 1.0 - error, 1.0 + 2 * error],
            standard_deviations=[0.01, 0.01, 0.01],
        )
        for error in [0.005, 0.015, 0.025, 0.035]
    ]
    summary = KindSummary.from_estimates(kind=PartKind.DOOR, estimates=estimates)
    assert summary.coverage_68 == pytest.approx([0.25, 0.25, 0.0])
    assert summary.coverage_95 == pytest.approx([0.5, 0.5, 0.25])
    assert len(summary.median_relative_errors) == len(ComparedParameter)


# %% The experiment
def test_experiment_summarizes_every_kind() -> None:
    results = JointDynamicsExperiment(parts_per_kind=2).run()
    assert [summary.kind for summary in results.summaries] == list(PartKind)
    table = summary_table(results=results)
    assert all(f"| {kind.value} |" in table for kind in PartKind)
