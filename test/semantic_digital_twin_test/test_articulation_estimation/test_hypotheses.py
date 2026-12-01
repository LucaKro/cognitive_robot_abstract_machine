"""
Tests of beliefs about a motion and of competing hypotheses refit as observations
arrive.
"""

from __future__ import annotations

# %% Imports
from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from semantic_digital_twin.articulation_estimation import screw_motion_least_squares
from semantic_digital_twin.articulation_estimation.exceptions import (
    NoHypothesesError,
    UnfittedHypothesisError,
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
from semantic_digital_twin.articulation_estimation.refinement import (
    ScrewMotionRefinement,
)
from krrood_spatial_math.spatial_types import ScrewAxis, Vector3
from semantic_digital_twin.exceptions import UnnormalizedScrewAxisError
from semantic_digital_twin.world_description.connections import ScrewAxisConnection
from .test_articulation_estimation import ObservedScrewMotion, screw_motions


# %% Fixtures
@pytest.fixture()
def tracker_noise() -> ObservationNoise:
    """
    The noise of a good motion tracker: a millimeter and a quarter of a degree.
    """
    return ObservationNoise(
        position_standard_deviation=0.001, orientation_standard_deviation=0.005
    )


def long_motion(*, name: str) -> ObservedScrewMotion:
    """
    :return: The motion of :func:`screw_motions` of that name, observed 120 times.
    """
    motion = screw_motions()[name]
    return replace(motion, positions=np.linspace(0.0, motion.positions[-1], 120))


def true_belief(
    *, motion: ObservedScrewMotion, direction_degrees: float, line: float
) -> ArticulationPrior:
    """
    :return: A belief in the true axis of ``motion``, with the given spreads.
    """
    return ArticulationPrior(
        screw_axis=motion.screw_axis_in_parent,
        direction_standard_deviation=np.radians(direction_degrees),
        line_standard_deviation=line,
    )


def hinge_through(
    *, point: np.ndarray, direction: np.ndarray, direction_degrees: float, line: float
) -> ArticulationPrior:
    """
    :return: A belief that the child turns, without advancing, about the line through
        ``point`` along the unit ``direction``, both in the parent frame.
    """
    return ArticulationPrior(
        screw_axis=ScrewAxis(
            rotation_per_unit_position=Vector3(*direction),
            translation_per_unit_position=Vector3(*np.cross(point, direction)),
        ),
        direction_standard_deviation=np.radians(direction_degrees),
        line_standard_deviation=line,
    )


def slide_along(
    *, direction: np.ndarray, direction_degrees: float
) -> ArticulationPrior:
    """
    :return: A belief that the child slides along the unit ``direction``, in the parent
        frame, without turning.
    """
    return ArticulationPrior(
        screw_axis=ScrewAxisConnection.create_prismatic_screw_axis(
            axis=Vector3(*direction)
        ),
        direction_standard_deviation=np.radians(direction_degrees),
    )


def updated_with_growing_observations(
    *, hypotheses: ScrewMotionHypotheses, observations: PoseObservations
) -> None:
    """
    Updates ``hypotheses`` with every tenth prefix of ``observations``, as a robot
    refitting at a fixed rate would.
    """
    for count in range(10, len(observations.parent_T_child_stack) + 1, 10):
        hypotheses.update(
            observations=PoseObservations(
                parent_T_child_stack=observations.parent_T_child_stack[:count]
            )
        )


def initial_motion_direction(*, observations: PoseObservations) -> np.ndarray:
    """
    :return: The unit direction the child's origin first moves in.
    """
    stack = observations.parent_T_child_stack
    step = stack[10, :3, 3] - stack[0, :3, 3]
    return step / np.linalg.norm(step)


# %% Priors
@pytest.mark.parametrize("name", ["revolute", "prismatic", "helical"])
def test_a_belief_costs_nothing_at_its_own_axis(name: str):
    """
    The screw axis a belief expects has residuals of zero against it.
    """
    motion = screw_motions()[name]
    prior = true_belief(motion=motion, direction_degrees=5.0, line=0.05)
    assert prior.cost(
        screw_axis_entries=prior.screw_axis_entries,
        child_point=motion.connection_T_child.to_np()[:3, 3],
    ) == pytest.approx(0.0, abs=1e-20)


def test_tangent_basis_is_orthonormal_and_perpendicular_to_the_direction():
    """
    The residual directions are two orthonormal vectors perpendicular to the belief's
    direction.
    """
    prior = slide_along(direction=np.array([0.0, 0.6, 0.8]), direction_degrees=5.0)
    basis = prior.tangent_basis
    assert_allclose(basis @ basis.T, np.eye(2), atol=1e-12)
    assert_allclose(basis @ prior.direction, np.zeros(2), atol=1e-12)


def test_weight_is_the_correlation_time_times_the_calibration_factor():
    """
    A belief counts as much as the observations' correlation time times how much more
    their fits err than predicted.
    """
    prior = hinge_through(
        point=np.zeros(3),
        direction=np.array([0.0, 0.0, 1.0]),
        direction_degrees=5.0,
        line=0.1,
    )
    errors = np.random.default_rng(0).normal(size=(200, 6))
    assert prior.weight(standardized_errors=errors) == pytest.approx(
        screw_motion_least_squares.correlation_time(errors)
        * prior.calibration.covariance_factor
    )


@pytest.mark.parametrize(
    "name, is_revolute", [("revolute", True), ("prismatic", False), ("helical", True)]
)
def test_a_belief_reads_its_kind_and_pitch_from_its_screw_axis(
    name: str, is_revolute: bool
):
    """
    Whether a belief turns, and its pitch per radian, follow from its screw axis.
    """
    motion = screw_motions()[name]
    prior = true_belief(motion=motion, direction_degrees=5.0, line=0.05)
    assert prior.is_revolute is is_revolute
    assert prior.pitch == pytest.approx(
        float(motion.screw_axis.translation_per_radian.to_np()) if is_revolute else 0.0
    )


def test_a_belief_in_an_unnormalized_screw_axis_raises():
    """
    Like a screw axis connection's, a belief's screw axis is normalized.
    """
    with pytest.raises(UnnormalizedScrewAxisError):
        ArticulationPrior(
            screw_axis=ScrewAxis(rotation_per_unit_position=Vector3(0.0, 0.0, 2.0)),
            direction_standard_deviation=0.1,
        )


# %% One hypothesis
def test_fit_before_an_update_raises(tracker_noise: ObservationNoise):
    """
    A hypothesis that has seen no observations has no fit.
    """
    hypothesis = ScrewMotionHypothesis(
        prior=true_belief(
            motion=screw_motions()["revolute"], direction_degrees=5.0, line=0.05
        ),
        noise=tracker_noise,
    )
    with pytest.raises(UnfittedHypothesisError):
        _ = hypothesis.fit


def test_an_update_ends_at_a_minimum(tracker_noise: ObservationNoise):
    """
    Refining the motion of an update further does not lower its summed loss.
    """
    motion = long_motion(name="revolute")
    observations = motion.observe(noise=tracker_noise, seed=1)
    hypothesis = ScrewMotionHypothesis(
        prior=true_belief(motion=motion, direction_degrees=10.0, line=0.1),
        noise=tracker_noise,
    )
    hypothesis.update(observations=observations)
    refinement = ScrewMotionRefinement(
        observations=hypothesis.used_observations,
        noise=tracker_noise,
        loss=hypothesis.loss,
        prior=hypothesis.prior,
        prior_weight=hypothesis.prior.weight(
            standardized_errors=hypothesis.parameters.standardized_errors(
                observations=hypothesis.used_observations, noise=tracker_noise
            )
        ),
    )
    refined_further = refinement.refine(
        parameters=hypothesis.parameters,
        iteration_count=refinement.maximum_iteration_count,
    )
    loss = refinement.summed_loss(parameters=hypothesis.parameters)
    assert loss - refinement.summed_loss(parameters=refined_further) < 1e-6 * loss


def test_the_observation_budget_doubles_the_stride(tracker_noise: ObservationNoise):
    """
    Once the stride would use more observations than the budget, it doubles until it
    does not, and the fit uses every stride-th observation.
    """
    motion = long_motion(name="prismatic")
    observations = motion.observe(noise=tracker_noise, seed=2)
    hypothesis = ScrewMotionHypothesis(
        prior=true_belief(motion=motion, direction_degrees=10.0, line=0.1),
        noise=tracker_noise,
        observation_stride=1,
        observation_budget=20,
    )
    for count in range(10, 121, 10):
        hypothesis.update(
            observations=PoseObservations(
                parent_T_child_stack=observations.parent_T_child_stack[:count]
            )
        )
    assert hypothesis.used_stride == 8
    assert_allclose(
        hypothesis.used_observations.parent_T_child_stack,
        observations.parent_T_child_stack[::8],
    )
    assert len(hypothesis.parameters.positions) == len(range(0, 120, 8))


def test_fit_of_a_hypothesis_predicts_the_used_observations(
    tracker_noise: ObservationNoise,
):
    """
    The fit of an updated hypothesis explains the observations it used to within the
    noise.
    """
    motion = long_motion(name="revolute")
    observations = motion.observe(noise=tracker_noise, seed=3)
    hypothesis = ScrewMotionHypothesis(
        prior=true_belief(motion=motion, direction_degrees=10.0, line=0.1),
        noise=tracker_noise,
    )
    hypothesis.update(observations=observations)
    assert np.median(np.abs(hypothesis.fit.standardized_errors)) < 2.0


# %% Competing hypotheses
def test_hypotheses_without_any_raise():
    """
    Competing hypotheses need at least one.
    """
    with pytest.raises(NoHypothesesError):
        ScrewMotionHypotheses(hypotheses=[])


def test_a_turning_child_overrules_a_belief_that_it_slides(
    tracker_noise: ObservationNoise,
):
    """
    Against a confident belief that the child slides where it first moves, a vague
    belief in the true hinge is the most likely once the child has turned.
    """
    motion = long_motion(name="revolute")
    observations = motion.observe(noise=tracker_noise, seed=4)
    sliding = slide_along(
        direction=initial_motion_direction(observations=observations),
        direction_degrees=5.0,
    )
    hinge = true_belief(motion=motion, direction_degrees=10.0, line=0.1)
    hypotheses = ScrewMotionHypotheses.from_priors(
        priors=[sliding, hinge], noise=tracker_noise
    )
    updated_with_growing_observations(hypotheses=hypotheses, observations=observations)
    assert hypotheses.most_likely.prior is hinge


def test_a_sliding_child_overrules_a_belief_that_it_turns(
    tracker_noise: ObservationNoise,
):
    """
    Against a confident belief in a hinge beside the child, a vague belief that it
    slides is the most likely once the child has slid.
    """
    motion = long_motion(name="prismatic")
    observations = motion.observe(noise=tracker_noise, seed=5)
    direction = motion.axis_direction_in_parent
    sideways = np.cross(direction, [0.0, 0.0, 1.0])
    sideways /= np.linalg.norm(sideways)
    child = observations.parent_T_child_stack[0, :3, 3]
    hinge = hinge_through(
        point=child + 0.3 * sideways,
        direction=np.cross(direction, sideways),
        direction_degrees=5.0,
        line=0.05,
    )
    sliding = true_belief(motion=motion, direction_degrees=10.0, line=0.1)
    hypotheses = ScrewMotionHypotheses.from_priors(
        priors=[hinge, sliding], noise=tracker_noise
    )
    updated_with_growing_observations(hypotheses=hypotheses, observations=observations)
    assert hypotheses.most_likely.prior is sliding


def test_the_believed_pitch_tells_a_screw_lid_from_a_hinge_on_its_line(
    tracker_noise: ObservationNoise,
):
    """
    Of two beliefs in the same line, the one in the true thread is the most likely once
    the child has advanced, though it is the more confident: the hinge's pitch of zero
    costs more than the thread's spread does.
    """
    motion = long_motion(name="helical")
    observations = motion.observe(noise=tracker_noise, seed=6)
    thread = true_belief(motion=motion, direction_degrees=5.0, line=0.05)
    hinge = hinge_through(
        point=thread.axis_point,
        direction=thread.direction,
        direction_degrees=10.0,
        line=0.1,
    )
    hypotheses = ScrewMotionHypotheses.from_priors(
        priors=[hinge, thread], noise=tracker_noise
    )
    updated_with_growing_observations(hypotheses=hypotheses, observations=observations)
    assert hypotheses.most_likely.prior is thread
