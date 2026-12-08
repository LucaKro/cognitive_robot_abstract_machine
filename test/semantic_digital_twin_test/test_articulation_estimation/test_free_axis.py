"""
Tests of beliefs that state only the kind of a motion, with its axis free: a generic
belief for a part no semantic digital twin describes.
"""

from __future__ import annotations

# %% Imports
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from krrood_spatial_math.spatial_types import ScrewAxis, Vector3Dimensional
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
    ModelError,
)
from .test_priors import angle_between


# %% Helpers
@pytest.fixture()
def tracker_noise() -> ObservationNoise:
    """
    The noise of a good motion tracker: a millimeter and a quarter of a degree.
    """
    return ObservationNoise(
        position_standard_deviation=0.001, orientation_standard_deviation=0.005
    )


def hinge_axis_entries(*, point: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """
    :return: The screw axis entries of a turn without advance about the line through
        ``point`` along the unit ``direction``.
    """
    return np.concatenate([direction, np.cross(point, direction)])


def turned_about_hinge(
    *, radius: float, travel: float, noise: ObservationNoise, seed: int
) -> PoseObservations:
    """
    :return: A handle ``radius`` from a vertical hinge through the origin, moved
        ``travel`` meters along its arc in 60 observations with ``noise``.
    """
    random_numbers = np.random.default_rng(seed)
    angles = np.linspace(0.0, travel / radius, 60)
    turns = Rotation.from_rotvec(np.outer(angles, [0.0, 0.0, 1.0]))
    stack = np.tile(np.eye(4), (len(angles), 1, 1))
    stack[:, :3, 3] = turns.apply([radius, 0.0, 0.9]) + random_numbers.normal(
        scale=noise.position_standard_deviation, size=(len(angles), 3)
    )
    stack[:, :3, :3] = (
        turns
        * Rotation.from_rotvec(
            random_numbers.normal(
                scale=noise.orientation_standard_deviation, size=(len(angles), 3)
            )
        )
    ).as_matrix()
    return PoseObservations(parent_T_child_stack=stack)


def pulled_along_x(
    *, travel: float, noise: ObservationNoise, seed: int
) -> PoseObservations:
    """
    :return: A handle pulled ``travel`` meters along the x axis in 60 observations with
        ``noise``.
    """
    random_numbers = np.random.default_rng(seed)
    stack = np.tile(np.eye(4), (60, 1, 1))
    stack[:, :3, 3] = np.outer(np.linspace(0.0, travel, 60), [1.0, 0.0, 0.0]) + (
        random_numbers.normal(scale=noise.position_standard_deviation, size=(60, 3))
    )
    stack[:, :3, :3] = Rotation.from_rotvec(
        random_numbers.normal(scale=noise.orientation_standard_deviation, size=(60, 3))
    ).as_matrix()
    return PoseObservations(parent_T_child_stack=stack)


def updated_hypothesis(
    *, prior: ArticulationPrior, observations: PoseObservations, noise: ObservationNoise
) -> ScrewMotionHypothesis:
    """
    :return: A hypothesis of ``prior`` updated with ``observations``.
    """
    hypothesis = ScrewMotionHypothesis(
        prior=prior,
        prior_probability=0.5,
        noise=noise,
        model_error=ModelError.none(),
        error_correlation=KnownErrorCorrelation.motion_capture_at_100_hz(),
    )
    hypothesis.update(observations=observations)
    return hypothesis


# %% The belief
def test_a_free_hinge_costs_the_same_in_every_direction():
    """
    A free hinge's direction costs nothing: hinges as far from the child's point cost
    the same whichever way they point.
    """
    prior = ArticulationPrior.from_kind(turns=True)
    child_point = np.array([0.4, 0.0, 0.9])
    costs = [
        prior.cost(
            screw_axis_entries=hinge_axis_entries(
                point=child_point - 0.5 * offset_direction, direction=direction
            ),
            child_point=child_point,
        )
        for offset_direction, direction in [
            (np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])),
            (np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0])),
            (np.array([0.0, 0.0, 1.0]), np.array([0.6, 0.8, 0.0])),
        ]
    ]
    assert costs == pytest.approx([costs[0]] * 3, rel=1e-9)


def test_a_free_hinge_expects_its_line_near_the_child():
    """
    A free hinge's line costs as a normal spread of
    :attr:`ArticulationPrior.line_standard_deviation` around the child's point, well
    within the belief's :attr:`ArticulationPrior.robust_scale`.
    """
    prior = ArticulationPrior.from_kind(turns=True)
    child_point = np.array([0.4, 0.0, 0.9])
    for distance in (0.1, 0.2):
        cost = prior.cost(
            screw_axis_entries=hinge_axis_entries(
                point=child_point - [distance, 0.0, 0.0],
                direction=np.array([0.0, 0.0, 1.0]),
            ),
            child_point=child_point,
        )
        assert cost == pytest.approx(
            0.5 * (distance / prior.line_standard_deviation) ** 2, rel=1e-3
        )


@pytest.mark.parametrize("turns", [True, False])
def test_a_free_direction_counts_as_a_one_radian_belief_it_agrees_with(turns: bool):
    """
    A direction equally likely on the half sphere has the cost and the normalization of
    a belief one radian wide that agrees with it, its hinge's line through the child's
    point, so that the evidence of a free axis compares with that of a located one.
    """
    free = ArticulationPrior.from_kind(turns=turns)
    child_point = np.array([0.4, 0.0, 0.9])
    direction = np.array([0.0, 0.6, 0.8])
    entries = (
        hinge_axis_entries(point=child_point - [0.3, 0.0, 0.0], direction=direction)
        if turns
        else np.concatenate([[0.01, 0.0, 0.0], direction])
    )
    slide_velocity = entries[3:] + np.cross(entries[:3], child_point)
    agreeing = ArticulationPrior(
        screw_axis=ScrewAxis(
            rotation_per_unit_position=Vector3Dimensional(
                *(direction if turns else np.zeros(3))
            ),
            translation_per_unit_position=Vector3Dimensional(
                *(
                    np.cross(child_point, direction)
                    if turns
                    else slide_velocity / np.linalg.norm(slide_velocity)
                )
            ),
        ),
        direction_standard_deviation=1.0,
        line_standard_deviation=free.line_standard_deviation,
        pitch_standard_deviation=free.pitch_standard_deviation,
        rotation_rate_standard_deviation=free.rotation_rate_standard_deviation,
    )
    linearized_free = free.linearized_residuals(
        screw_axis_entries=entries, child_point=child_point
    )
    linearized_agreeing = agreeing.linearized_residuals(
        screw_axis_entries=entries, child_point=child_point
    )
    assert linearized_free.cost == pytest.approx(linearized_agreeing.cost, rel=1e-6)
    assert linearized_free.log_normalization == pytest.approx(
        linearized_agreeing.log_normalization, rel=1e-6
    )


def test_a_free_direction_adds_no_curvature():
    """
    A free direction holds the axis nowhere, so the belief curves the cost only in the
    changes of the line and the pitch.
    """
    prior = ArticulationPrior.from_kind(turns=True)
    child_point = np.array([0.4, 0.0, 0.9])
    hessian = prior.linearized_residuals(
        screw_axis_entries=hinge_axis_entries(
            point=np.zeros(3), direction=np.array([0.0, 0.0, 1.0])
        ),
        child_point=child_point,
    ).cost_hessian
    assert np.linalg.matrix_rank(hessian, tol=1e-9 * np.abs(hessian).max()) == 3


# %% Hypotheses of a free axis
def test_a_free_hinge_finds_the_hinge_from_the_observations(
    tracker_noise: ObservationNoise,
):
    """
    Without any located belief, a free hinge starts from the observations and finds the
    door's hinge.
    """
    hypothesis = updated_hypothesis(
        prior=ArticulationPrior.from_kind(turns=True),
        observations=turned_about_hinge(
            radius=0.4, travel=0.15, noise=tracker_noise, seed=1
        ),
        noise=tracker_noise,
    )
    line = hypothesis.fit.axis_line_estimate(
        error_correlation=KnownErrorCorrelation.motion_capture_at_100_hz()
    )
    assert angle_between(first=line.direction, second=np.array([0.0, 0.0, 1.0])) < (
        np.radians(2.0)
    )
    assert np.linalg.norm(line.point[:2]) < 0.02


@pytest.mark.parametrize("turns", [True, False])
def test_free_axes_tell_a_hinge_from_a_slide(
    tracker_noise: ObservationNoise, turns: bool
):
    """
    A free hinge and a free slide at even odds choose the kind the part moves by.
    """
    observations = (
        turned_about_hinge(radius=0.4, travel=0.15, noise=tracker_noise, seed=2)
        if turns
        else pulled_along_x(travel=0.15, noise=tracker_noise, seed=2)
    )
    hypotheses = ScrewMotionHypotheses.from_free_axes(
        noise=tracker_noise,
        model_error=ModelError.none(),
        error_correlation=KnownErrorCorrelation.motion_capture_at_100_hz(),
    )
    assert [hypothesis.prior_probability for hypothesis in hypotheses.hypotheses] == (
        pytest.approx([0.5, 0.5])
    )
    hypotheses.update(observations=observations)
    assert hypotheses.most_likely.prior.is_revolute is turns
    assert hypotheses.probabilities.max() > 0.99
