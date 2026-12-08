"""
Tests of beliefs about how a child moves, and of fits that combine them with the
observations.
"""

from __future__ import annotations

# %% Imports
from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from krrood_spatial_math.spatial_types import ScrewAxis, Vector3Dimensional
from semantic_digital_twin.articulation_estimation.fits import (
    ScrewMotionFit,
    ScrewMotionParameters,
)
from semantic_digital_twin.articulation_estimation.observations import (
    ObservationNoise,
)
from semantic_digital_twin.articulation_estimation.priors import ArticulationPrior
from semantic_digital_twin.articulation_estimation.refinement import (
    ScrewMotionRefinement,
    SoftL1Loss,
)
from semantic_digital_twin.articulation_estimation.uncertainty import (
    KnownErrorCorrelation,
)
from semantic_digital_twin.exceptions import UnnormalizedScrewAxisError
from semantic_digital_twin.world_description.connections import ScrewAxisConnection
from .test_articulation_estimation import ObservedScrewMotion, screw_motions


# %% Helpers
@pytest.fixture()
def tracker_noise() -> ObservationNoise:
    """
    The noise of a good motion tracker: a millimeter and a quarter of a degree.
    """
    return ObservationNoise.isotropic(
        position_standard_deviation=0.001, orientation_standard_deviation=0.005
    )


def true_belief(
    *, motion: ObservedScrewMotion, direction_degrees: float, line: float
) -> ArticulationPrior:
    """
    :return: A belief in the true axis of ``motion``, stated in the connection frame and
        carried into the parent frame, with the given spreads.
    """
    return ArticulationPrior(
        screw_axis=motion.parent_T_connection.dot(other=motion.screw_axis),
        direction_standard_deviation=np.radians(direction_degrees),
        line_standard_deviation=line,
        pitch_standard_deviation=0.001,
        rotation_rate_standard_deviation=0.02,
    )


def slide_along(
    *, direction: np.ndarray, direction_degrees: float, rotation_rate: float = 0.02
) -> ArticulationPrior:
    """
    :return: A belief that the child slides along the unit ``direction``, in the parent
        frame, turning by at most about ``rotation_rate`` rad per meter.
    """
    return ArticulationPrior(
        screw_axis=ScrewAxisConnection.create_prismatic_screw_axis(
            axis=Vector3Dimensional(*direction)
        ),
        direction_standard_deviation=np.radians(direction_degrees),
        line_standard_deviation=0.05,
        pitch_standard_deviation=0.001,
        rotation_rate_standard_deviation=rotation_rate,
    )


def correlation_of(*, observations: float) -> KnownErrorCorrelation:
    """
    :return: Errors correlated over ``observations`` observations, one per second.
    """
    return KnownErrorCorrelation(correlation_seconds=observations, observation_rate=1.0)


def angle_between(*, first: np.ndarray, second: np.ndarray) -> float:
    """
    :return: The angle in rad between two lines' directions, whichever way they point.
    """
    cosine = abs(first @ second) / (np.linalg.norm(first) * np.linalg.norm(second))
    return float(np.arccos(min(1.0, cosine)))


# %% The belief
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


def test_a_belief_stated_in_another_frame_is_carried_into_the_parent_frame():
    """
    A hinge believed in the connection frame, such as a door's own, carried into the
    parent frame by the connection's pose, turns about the same line there.
    """
    motion = screw_motions()["revolute"]
    prior = true_belief(motion=motion, direction_degrees=5.0, line=0.05)
    parent_T_connection = motion.parent_T_connection.to_np()
    assert angle_between(
        first=prior.direction, second=motion.axis_direction_in_parent
    ) == pytest.approx(0.0, abs=1e-9)
    offset = prior.axis_point - parent_T_connection[:3, 3]
    assert np.linalg.norm(np.cross(offset, prior.direction)) == pytest.approx(
        0.0, abs=1e-9
    )


def test_a_belief_in_an_unnormalized_screw_axis_raises():
    """
    Like a screw axis connection's, a belief's screw axis is normalized.
    """
    with pytest.raises(UnnormalizedScrewAxisError):
        ArticulationPrior(
            screw_axis=ScrewAxis(
                rotation_per_unit_position=Vector3Dimensional(0.0, 0.0, 2.0)
            ),
            direction_standard_deviation=0.1,
            line_standard_deviation=0.05,
            pitch_standard_deviation=0.001,
            rotation_rate_standard_deviation=0.02,
        )


@pytest.mark.parametrize("name", ["revolute", "prismatic"])
def test_the_linearized_residuals_cost_what_the_belief_costs(name: str):
    """
    Near an axis off the belief, the linearized residuals' cost is the belief's cost
    there, and their curvature has the five directions a residual changes along.
    """
    motion = screw_motions()[name]
    prior = true_belief(motion=motion, direction_degrees=5.0, line=0.05)
    entries = prior.screw_axis_entries + np.array([0.01, -0.02, 0.0, 0.003, 0.0, 0.01])
    child_point = motion.connection_T_child.to_np()[:3, 3]
    linearized = prior.linearized_residuals(
        screw_axis_entries=entries, child_point=child_point
    )
    assert linearized.cost == pytest.approx(
        prior.cost(screw_axis_entries=entries, child_point=child_point)
    )
    assert np.linalg.matrix_rank(linearized.cost_hessian) == 5


def test_a_belief_in_a_hinge_has_a_density_at_an_axis_that_hardly_turns():
    """
    A belief in a hinge has a finite density even at an axis that turns a millionth as
    much as it slides, where its residuals change by many orders of magnitude.
    """
    motion = screw_motions()["revolute"]
    prior = true_belief(motion=motion, direction_degrees=5.0, line=0.05)
    entries = np.array([0.0, 0.0, 1e-6, 1.0, 0.0, 0.0])

    linearized = prior.linearized_residuals(
        screw_axis_entries=entries / np.linalg.norm(entries),
        child_point=motion.connection_T_child.to_np()[:3, 3],
    )

    assert np.isfinite(linearized.log_normalization)


# %% How much a belief counts
def test_a_belief_counts_more_the_longer_the_errors_stay_correlated():
    """
    Errors correlated over more observations carry less, so the same belief, 10° off,
    pulls the fit of a short motion further towards it.
    """
    motion = replace(screw_motions()["revolute"], positions=np.linspace(0.0, 0.1, 12))
    noise = ObservationNoise.isotropic(
        position_standard_deviation=0.003, orientation_standard_deviation=0.02
    )
    observations = motion.observe(noise=noise, seed=3)
    belief = true_belief(motion=motion, direction_degrees=2.0, line=0.01)
    tilted = replace(
        belief,
        screw_axis=ScrewAxis(
            rotation_per_unit_position=Vector3Dimensional(
                *(
                    np.cos(np.radians(10.0)) * belief.direction
                    + np.sin(np.radians(10.0)) * belief.tangent_basis[0]
                )
            ),
            translation_per_unit_position=Vector3Dimensional(
                *np.cross(
                    belief.axis_point,
                    np.cos(np.radians(10.0)) * belief.direction
                    + np.sin(np.radians(10.0)) * belief.tangent_basis[0],
                )
            ),
        ),
    )
    without = ScrewMotionFit.fit(observations=observations, noise=noise)

    angles = [
        angle_between(
            first=without.refined_with_prior(
                prior=tilted, error_correlation=correlation_of(observations=count)
            ).screw_axis.to_np()[:3],
            second=tilted.direction,
        )
        for count in (1.0, 30.0)
    ]

    assert angles[1] < angles[0]


def test_the_summed_loss_adds_the_weighted_prior_cost(tracker_noise: ObservationNoise):
    """
    With a prior, the summed loss is the observations' loss plus the weight times the
    prior's cost at the child's first observed position.
    """
    observations = screw_motions()["revolute"].observe(noise=tracker_noise, seed=6)
    parameters = ScrewMotionParameters.from_screw_axis(
        observations=observations,
        noise=tracker_noise,
        screw_axis_entries=np.array([0.1, 0.0, 1.0, 0.2, -0.1, 0.0]),
    )
    prior = slide_along(direction=np.array([0.0, 0.6, 0.8]), direction_degrees=5.0)
    without = ScrewMotionRefinement(
        observations=observations,
        noise=tracker_noise,
        loss=SoftL1Loss(scale=ScrewMotionParameters.outlier_threshold),
    )
    weighted = replace(without, prior=prior, prior_weight=7.0)

    assert weighted.summed_loss(parameters=parameters) == pytest.approx(
        without.summed_loss(parameters=parameters)
        + 7.0
        * prior.cost(
            screw_axis_entries=parameters.screw_axis_entries,
            child_point=observations.parent_T_child_stack[0, :3, 3],
        )
    )


# %% Fits with a belief
def test_a_right_belief_pulls_the_fit_of_a_short_motion_towards_it():
    """
    Of a short, noisy start of a turning motion, the fit with a belief in the true axis
    lies closer to it than the fit without.
    """
    motion = replace(screw_motions()["revolute"], positions=np.linspace(0.0, 0.1, 12))
    noise = ObservationNoise.isotropic(
        position_standard_deviation=0.003, orientation_standard_deviation=0.02
    )
    observations = motion.observe(noise=noise, seed=3)
    truth = motion.axis_direction_in_parent

    without = ScrewMotionFit.fit(observations=observations, noise=noise)
    with_belief = ScrewMotionFit.fit_with_prior(
        observations=observations,
        noise=noise,
        prior=true_belief(motion=motion, direction_degrees=5.0, line=0.05),
        error_correlation=correlation_of(observations=1.0),
    )

    assert angle_between(
        first=with_belief.screw_axis.to_np()[:3], second=truth
    ) < angle_between(first=without.screw_axis.to_np()[:3], second=truth)


def test_a_belief_in_a_slide_keeps_a_noisy_slide_from_turning():
    """
    The rotation a belief in a slide allows per meter of sliding keeps the fit of a
    short, noisy slide from explaining the noise as a turn about a far axis.
    """
    motion = replace(screw_motions()["prismatic"], positions=np.linspace(0.0, 0.05, 12))
    noise = ObservationNoise.isotropic(
        position_standard_deviation=0.003, orientation_standard_deviation=0.02
    )
    observations = motion.observe(noise=noise, seed=5)
    belief = slide_along(
        direction=motion.axis_direction_in_parent, direction_degrees=5.0
    )

    fit = ScrewMotionFit.fit_with_prior(
        observations=observations,
        noise=noise,
        prior=belief,
        error_correlation=correlation_of(observations=1.0),
    )

    entries = fit.screw_axis.to_np()
    child_point = observations.parent_T_child_stack[0, :3, 3]
    speed = np.linalg.norm(entries[3:] + np.cross(entries[:3], child_point))
    assert (
        np.linalg.norm(entries[:3]) / speed
        < 3 * belief.rotation_rate_standard_deviation
    )
