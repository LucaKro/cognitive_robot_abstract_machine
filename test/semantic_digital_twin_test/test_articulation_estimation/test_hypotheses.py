"""
Tests of competing beliefs about a motion, each refit as observations arrive.
"""

from __future__ import annotations

# %% Imports
from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from scipy.spatial.transform import Rotation

from krrood_spatial_math.spatial_types import ScrewAxis, Vector3Dimensional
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
from semantic_digital_twin.articulation_estimation.uncertainty import (
    EstimatedErrorCorrelation,
    KnownErrorCorrelation,
    ModelError,
)
from .test_articulation_estimation import ObservedScrewMotion, screw_motions
from .test_priors import slide_along, true_belief


# %% Helpers
@pytest.fixture()
def tracker_noise() -> ObservationNoise:
    """
    The noise of a good motion tracker: a millimeter and a quarter of a degree.
    """
    return ObservationNoise.isotropic(
        position_standard_deviation=0.001, orientation_standard_deviation=0.005
    )


def hypothesis_of(
    *, prior: ArticulationPrior, noise: ObservationNoise
) -> ScrewMotionHypothesis:
    """
    :return: A hypothesis of ``prior`` at even odds before any observation, with the
        motion capture's correlation.
    """
    return ScrewMotionHypothesis(
        prior=prior,
        prior_probability=0.5,
        noise=noise,
        model_error=ModelError.none(),
        error_correlation=KnownErrorCorrelation.motion_capture_at_100_hz(),
    )


def competing(
    *,
    favored: ArticulationPrior,
    alternative: ArticulationPrior,
    noise: ObservationNoise,
) -> ScrewMotionHypotheses:
    """
    :return: ``favored`` against ``alternative``, at even odds, with the motion
        capture's correlation.
    """
    return ScrewMotionHypotheses.from_favored_belief(
        favored=favored,
        favored_probability=0.5,
        alternatives=[alternative],
        noise=noise,
        model_error=ModelError.none(),
        error_correlation=KnownErrorCorrelation.motion_capture_at_100_hz(),
    )


def long_motion(*, name: str) -> ObservedScrewMotion:
    """
    :return: The motion of :func:`screw_motions` of that name, observed 120 times.
    """
    motion = screw_motions()[name]
    return replace(motion, positions=np.linspace(0.0, motion.positions[-1], 120))


def hinge_through(
    *, point: np.ndarray, direction: np.ndarray, direction_degrees: float, line: float
) -> ArticulationPrior:
    """
    :return: A belief that the child turns, without advancing, about the line through
        ``point`` along the unit ``direction``, both in the parent frame.
    """
    return ArticulationPrior(
        screw_axis=ScrewAxis(
            rotation_per_unit_position=Vector3Dimensional(*direction),
            translation_per_unit_position=Vector3Dimensional(
                *np.cross(point, direction)
            ),
        ),
        direction_standard_deviation=np.radians(direction_degrees),
        line_standard_deviation=line,
        pitch_standard_deviation=0.001,
        rotation_rate_standard_deviation=0.02,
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


# %% One hypothesis
def test_fit_before_an_update_raises(tracker_noise: ObservationNoise):
    """
    A hypothesis that has seen no observations has no fit.
    """
    hypothesis = hypothesis_of(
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
    hypothesis = hypothesis_of(
        prior=true_belief(motion=motion, direction_degrees=10.0, line=0.1),
        noise=tracker_noise,
    )
    hypothesis.update(observations=observations)
    refinement = ScrewMotionRefinement(
        observations=hypothesis.used_observations,
        noise=tracker_noise,
        loss=hypothesis.loss,
        prior=hypothesis.prior,
        prior_weight=hypothesis.error_correlation.convert_to_stride(
            stride=hypothesis.used_stride
        ).correlation_time(errors=np.zeros((1, 6))),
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
    hypothesis = replace(
        hypothesis_of(
            prior=true_belief(motion=motion, direction_degrees=10.0, line=0.1),
            noise=tracker_noise,
        ),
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
    hypothesis = hypothesis_of(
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
    hypotheses = competing(favored=sliding, alternative=hinge, noise=tracker_noise)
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
    hypotheses = competing(favored=hinge, alternative=sliding, noise=tracker_noise)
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
    hypotheses = competing(favored=hinge, alternative=thread, noise=tracker_noise)
    updated_with_growing_observations(hypotheses=hypotheses, observations=observations)
    assert hypotheses.most_likely.prior is thread


def test_the_favored_belief_and_its_alternatives_share_the_prior_probability(
    tracker_noise: ObservationNoise,
):
    """
    The favored belief has its probability before any observation, and the alternatives
    share the rest equally.
    """
    motion = screw_motions()["revolute"]
    beliefs = [
        true_belief(motion=motion, direction_degrees=degrees, line=0.05)
        for degrees in (5.0, 10.0, 20.0)
    ]
    hypotheses = ScrewMotionHypotheses.from_favored_belief(
        favored=beliefs[0],
        favored_probability=0.6,
        alternatives=beliefs[1:],
        noise=tracker_noise,
        model_error=ModelError.none(),
        error_correlation=KnownErrorCorrelation.motion_capture_at_100_hz(),
    )
    assert [hypothesis.prior_probability for hypothesis in hypotheses.hypotheses] == (
        pytest.approx([0.6, 0.2, 0.2])
    )


def test_the_favored_belief_starts_at_even_odds_by_default(
    tracker_noise: ObservationNoise,
):
    """
    Without a stated trust in the favored belief, it is as probable before any
    observation as all alternatives together.
    """
    motion = screw_motions()["revolute"]
    beliefs = [
        true_belief(motion=motion, direction_degrees=degrees, line=0.05)
        for degrees in (5.0, 10.0, 20.0)
    ]
    hypotheses = ScrewMotionHypotheses.from_favored_belief(
        favored=beliefs[0],
        alternatives=beliefs[1:],
        noise=tracker_noise,
        model_error=ModelError.none(),
        error_correlation=KnownErrorCorrelation.motion_capture_at_100_hz(),
    )
    favored, *alternatives = hypotheses.hypotheses
    assert favored.prior_probability == pytest.approx(
        sum(alternative.prior_probability for alternative in alternatives)
    )


def test_listing_more_beliefs_of_a_kind_does_not_make_it_more_probable():
    """
    Two hinges and one slide share a probability so that the hinges together have as
    much as the slide.
    """
    hinges = [
        hinge_through(
            point=np.array([distance, 0.0, 0.0]),
            direction=np.array([0.0, 0.0, 1.0]),
            direction_degrees=5.0,
            line=0.05,
        )
        for distance in (0.3, 0.6)
    ]
    slide = slide_along(direction=np.array([0.0, 1.0, 0.0]), direction_degrees=5.0)

    probabilities = ScrewMotionHypotheses.split_probability_by_kind(
        beliefs=[*hinges, slide], probability=0.4
    )

    assert probabilities == pytest.approx([0.1, 0.1, 0.2])


def test_every_hypothesis_of_a_set_weighs_the_observations_by_one_correlation_time():
    """
    A door seen through a grasp that does not turn leaves each belief slowly varying
    errors, which look long correlated; were each hypothesis weighed by its own errors'
    correlation, misfitting would pay.

    Every hypothesis of a set is weighed alike.
    """
    random_numbers = np.random.default_rng(0)
    angles = np.linspace(0.0, np.radians(20.0), 60)
    stack = np.tile(np.eye(4), (len(angles), 1, 1))
    stack[:, :3, 3] = Rotation.from_rotvec(np.outer(angles, [0.0, 0.0, 1.0])).apply(
        [0.4, 0.0, 0.9]
    ) + random_numbers.normal(scale=0.001, size=(len(angles), 3))
    stack[:, :3, :3] = Rotation.from_rotvec(
        random_numbers.normal(scale=0.005, size=(len(angles), 3))
    ).as_matrix()
    hypotheses = ScrewMotionHypotheses.from_favored_belief(
        favored=hinge_through(
            point=np.zeros(3),
            direction=np.array([0.0, 0.0, 1.0]),
            direction_degrees=5.0,
            line=0.02,
        ),
        favored_probability=0.5,
        alternatives=[
            slide_along(direction=np.array([0.0, 1.0, 0.0]), direction_degrees=10.0)
        ],
        noise=ObservationNoise.isotropic(
            position_standard_deviation=0.001, orientation_standard_deviation=0.05
        ),
        model_error=ModelError.none(),
        error_correlation=EstimatedErrorCorrelation(),
    )

    hypotheses.update(observations=PoseObservations(parent_T_child_stack=stack))

    hinge, slide = hypotheses.hypotheses
    assert hinge.correlation_time == slide.correlation_time


def test_probabilities_are_the_prior_times_the_evidence_normalized(
    tracker_noise: ObservationNoise,
):
    """
    Of two hypotheses at even odds, one whose evidence is three times the other's is
    three times as probable.
    """
    motion = screw_motions()["revolute"]
    hypotheses = competing(
        favored=true_belief(motion=motion, direction_degrees=5.0, line=0.05),
        alternative=true_belief(motion=motion, direction_degrees=10.0, line=0.1),
        noise=tracker_noise,
    )
    hypotheses.hypotheses[0].log_evidence = np.log(1.0)
    hypotheses.hypotheses[1].log_evidence = np.log(3.0)
    assert_allclose(hypotheses.probabilities, [0.25, 0.75])
    assert hypotheses.most_likely is hypotheses.hypotheses[1]


def test_a_belief_as_right_but_more_confident_has_more_evidence(
    tracker_noise: ObservationNoise,
):
    """
    A belief in the true axis that is more confident explains the observations as well
    with fewer axes it allows, so the observations are more probable under it.
    """
    motion = long_motion(name="revolute")
    observations = motion.observe(noise=tracker_noise, seed=7)
    hypotheses = competing(
        favored=true_belief(motion=motion, direction_degrees=20.0, line=0.2),
        alternative=true_belief(motion=motion, direction_degrees=2.0, line=0.01),
        noise=tracker_noise,
    )
    hypotheses.update(observations=observations)
    assert hypotheses.most_likely is hypotheses.hypotheses[1]


# %% Evidence that does not depend on how the poses are written down
def door_against_a_slide(
    *, length_unit: float, parent_origin: np.ndarray, unobserved_axes: list[int]
) -> ScrewMotionHypotheses:
    """
    :param length_unit: The unit all lengths are given in, in m.
    :param parent_origin: The parent's origin from the hinge, in m.
    :param unobserved_axes: The axes of the handle whose orientation is not observed.
    :return: The true hinge of a door against a slide along its handle's first motion,
        updated with the handle turned by 0.08 rad at a radius of 0.5 m.
    """
    random_numbers = np.random.default_rng(0)
    turns = Rotation.from_rotvec(np.outer(np.linspace(0.0, 0.08, 120), [0.0, 0.0, 1.0]))
    stack = np.tile(np.eye(4), (120, 1, 1))
    stack[:, :3, :3] = (
        turns * Rotation.from_rotvec(random_numbers.normal(scale=0.005, size=(120, 3)))
    ).as_matrix()
    stack[:, :3, 3] = (
        turns.apply([0.5, 0.0, 0.0])
        + random_numbers.normal(scale=0.001, size=(120, 3))
        - parent_origin
    ) / length_unit
    hinge = hinge_through(
        point=-parent_origin / length_unit,
        direction=np.array([0.0, 0.0, 1.0]),
        direction_degrees=4.0,
        line=0.02 / length_unit,
    )
    slide = slide_along(direction=np.array([0.0, 1.0, 0.0]), direction_degrees=4.0)
    orientation_standard_deviations = np.full(3, 0.005)
    orientation_standard_deviations[unobserved_axes] = np.inf
    hypotheses = competing(
        favored=replace(hinge, pitch_standard_deviation=0.001 / length_unit),
        alternative=replace(slide, rotation_rate_standard_deviation=0.02 * length_unit),
        noise=ObservationNoise(
            position_standard_deviation=0.001 / length_unit,
            orientation_standard_deviations=orientation_standard_deviations,
        ),
    )
    hypotheses.update(observations=PoseObservations(parent_T_child_stack=stack))
    return hypotheses


@pytest.mark.parametrize("unobserved_axes", [[], [0], [2], [0, 1, 2]])
@pytest.mark.parametrize(
    "length_unit, parent_origin",
    [(0.001, np.zeros(3)), (1.0, np.array([5.0, 0.0, 0.0]))],
    ids=["millimeters", "another origin"],
)
def test_the_odds_do_not_depend_on_the_unit_of_length_or_the_origin(
    length_unit: float, parent_origin: np.ndarray, unobserved_axes: list[int]
):
    """
    A hinge turns and a slide shifts the pose at position zero, so an evidence that
    leaves the volume of that motion out favors one of them by the unit of length and by
    how far the hinge lies from the parent's origin; so does one that leaves out the
    volume of the turns about unobserved axes.
    """
    log_odds = [
        hinge.log_evidence - slide.log_evidence
        for hinge, slide in (
            hypotheses.hypotheses
            for hypotheses in (
                door_against_a_slide(
                    length_unit=1.0,
                    parent_origin=np.zeros(3),
                    unobserved_axes=unobserved_axes,
                ),
                door_against_a_slide(
                    length_unit=length_unit,
                    parent_origin=parent_origin,
                    unobserved_axes=unobserved_axes,
                ),
            )
        )
    ]
    assert log_odds[1] == pytest.approx(log_odds[0], abs=1e-2)


# %% The model error and the posterior
def test_a_model_error_makes_the_odds_less_extreme(tracker_noise: ObservationNoise):
    """
    Where the joint may stray from a screw for long stretches, its errors tell less
    about the axis, so the odds between a slide and a hinge move less far.
    """
    motion = long_motion(name="revolute")
    observations = motion.observe(noise=tracker_noise, seed=4)
    sliding = slide_along(
        direction=initial_motion_direction(observations=observations),
        direction_degrees=5.0,
    )
    hinge = true_belief(motion=motion, direction_degrees=10.0, line=0.1)
    log_odds = []
    for model_error in (
        ModelError.none(),
        ModelError(
            standard_deviations=tracker_noise,
            error_correlation=KnownErrorCorrelation(
                correlation_seconds=1.0, observation_rate=100.0
            ),
        ),
    ):
        hypotheses = ScrewMotionHypotheses.from_favored_belief(
            favored=sliding,
            favored_probability=0.5,
            alternatives=[hinge],
            noise=tracker_noise,
            model_error=model_error,
            error_correlation=KnownErrorCorrelation.motion_capture_at_100_hz(),
        )
        hypotheses.update(observations=observations)
        log_odds.append(
            hypotheses.hypotheses[1].log_evidence
            - hypotheses.hypotheses[0].log_evidence
        )
    assert 0.0 < log_odds[1] < log_odds[0]


def test_more_observations_make_the_axis_surer(tracker_noise: ObservationNoise):
    """
    The covariance of a hypothesis's screw axis shrinks as more of the motion is seen.
    """
    motion = long_motion(name="revolute")
    observations = motion.observe(noise=tracker_noise, seed=8)
    hypothesis = hypothesis_of(
        prior=true_belief(motion=motion, direction_degrees=10.0, line=0.1),
        noise=tracker_noise,
    )
    traces = []
    for count in (30, 120):
        hypothesis.update(
            observations=PoseObservations(
                parent_T_child_stack=observations.parent_T_child_stack[:count]
            )
        )
        traces.append(np.trace(hypothesis.screw_axis_covariance_matrix))
    assert traces[1] < traces[0]
