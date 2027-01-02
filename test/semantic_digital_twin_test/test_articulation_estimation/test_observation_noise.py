"""
Tests of observation noise with a standard deviation per axis of the child's frame, of
which some may be unobserved.
"""

from __future__ import annotations

# %% Imports
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
from numpy.testing import assert_allclose
from scipy.spatial.transform import Rotation

from krrood.patterns.path_enumeration import PathEnumeration
from semantic_digital_twin.articulation_estimation.exceptions import (
    InvalidStandardDeviationError,
)
from semantic_digital_twin.articulation_estimation.fits import (
    ScrewMotionFit,
    ScrewMotionParameters,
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
    ErrorCorrelation,
    EstimatedErrorCorrelation,
    KnownErrorCorrelation,
    ModelError,
)
from semantic_digital_twin.articulation_estimation.refinement import (
    ScrewMotionRefinement,
)
from .test_articulation_estimation import screw_motions
from .test_hypotheses import hinge_through
from .test_priors import angle_between, slide_along, true_belief


# %% Helpers
class ObservationNoiseFile(PathEnumeration):
    """
    The data files of these tests, under the ``dataset`` directory next to them.
    """

    ISOTROPIC_NOISE_FITS = (
        Path(__file__).parent / "dataset" / "isotropic_noise_fits.json"
    )
    """
    The fits of :func:`isotropic_noise_fits`, recorded once so that a change of how
    isotropic noise is weighed shows as a difference.
    """


def isotropic_tracker_noise() -> ObservationNoise:
    """
    :return: The noise of a good motion tracker, the same about every axis.
    """
    return ObservationNoise.isotropic(
        position_standard_deviation=0.001, orientation_standard_deviation=0.005
    )


def isotropic_noise_fits(*, noise: ObservationNoise) -> dict[str, dict[str, list]]:
    """
    :return: For each motion of :func:`screw_motions`, observed with ``noise``, its fit
        without a belief and the fit, log evidence and screw axis covariance of a
        hypothesis of its true axis with a model error.
    """
    model_error = ModelError(
        standard_deviations=ObservationNoise.isotropic(
            position_standard_deviation=0.002, orientation_standard_deviation=0.01
        ),
        error_correlation=KnownErrorCorrelation(
            correlation_seconds=0.4, observation_rate=100.0
        ),
    )
    fits = {}
    for name, motion in screw_motions().items():
        observations = motion.observe(noise=noise, seed=7)
        fit = ScrewMotionFit.fit(observations=observations, noise=noise)
        hypothesis = ScrewMotionHypothesis(
            prior=true_belief(motion=motion, direction_degrees=10.0, line=0.05),
            prior_probability=0.5,
            noise=noise,
            model_error=model_error,
            error_correlation=KnownErrorCorrelation.motion_capture_at_100_hz(),
        )
        hypothesis.update(observations=observations)
        fits[name] = dict(
            fit_screw_axis=fit.screw_axis.to_np().tolist(),
            fit_positions=fit.positions.tolist(),
            hypothesis_screw_axis=hypothesis.fit.screw_axis.to_np().tolist(),
            hypothesis_log_evidence=hypothesis.log_evidence,
            hypothesis_screw_axis_covariance=(
                hypothesis.screw_axis_covariance_matrix.tolist()
            ),
        )
    return fits


def door_seen_through_a_free_grasp(
    *, noise: ObservationNoise, seed: int
) -> PoseObservations:
    """
    :return: A handle 0.4 m from a vertical hinge through the origin, turned by 0.35
        rad, observed as a grasp free about the vertical would report it: the positions
        follow the arc, the orientation never turns about the vertical.
    """
    random_numbers = np.random.default_rng(seed)
    angles = np.linspace(0.0, 0.35, 60)
    stack = np.tile(np.eye(4), (len(angles), 1, 1))
    stack[:, :3, 3] = Rotation.from_rotvec(np.outer(angles, [0.0, 0.0, 1.0])).apply(
        [0.4, 0.0, 0.9]
    ) + random_numbers.normal(
        scale=noise.position_standard_deviation, size=(len(angles), 3)
    )
    orientation_errors = random_numbers.normal(
        scale=noise.orientation_standard_deviations[:2], size=(len(angles), 2)
    )
    stack[:, :3, :3] = Rotation.from_rotvec(
        np.column_stack([orientation_errors, np.zeros(len(angles))])
    ).as_matrix()
    return PoseObservations(parent_T_child_stack=stack)


def lid_poses(
    *, position_standard_deviation: float, seed: int = 0
) -> npt.NDArray[np.float64]:
    """
    :param position_standard_deviation: The noise of the lid's position, in m.
    :return: 60 poses of a lid that turns by 1 rad about the vertical through its own
        origin.
    """
    count = 60
    stack = np.tile(np.eye(4), (count, 1, 1))
    stack[:, :3, 3] = np.random.default_rng(seed).normal(
        scale=position_standard_deviation, size=(count, 3)
    )
    stack[:, :3, :3] = Rotation.from_rotvec(
        np.outer(np.linspace(0.0, 1.0, count), [0.0, 0.0, 1.0])
    ).as_matrix()
    return stack


def free_about_axis(*, free_axis: int) -> ObservationNoise:
    """
    :return: A tracker's noise with the orientation about one of the child's axes
        unobserved.
    """
    orientation_standard_deviations = np.full(3, 0.005)
    orientation_standard_deviations[free_axis] = np.inf
    return ObservationNoise(
        position_standard_deviation=0.001,
        orientation_standard_deviations=orientation_standard_deviations,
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
    *,
    noise: ObservationNoise,
    error_correlation: ErrorCorrelation,
    observations: PoseObservations,
) -> ScrewMotionHypotheses:
    """
    :return: :func:`door_hinge` at even odds against a slide along the handle's first
        motion, updated with ``observations``.
    """
    hypotheses = ScrewMotionHypotheses.from_favored_belief(
        favored=door_hinge(),
        favored_probability=0.5,
        alternatives=[
            slide_along(direction=np.array([0.0, 1.0, 0.0]), direction_degrees=10.0)
        ],
        noise=noise,
        model_error=ModelError.none(),
        error_correlation=error_correlation,
    )
    hypotheses.update(observations=observations)
    return hypotheses


def rotated_about_child_x(
    *, observations: PoseObservations, seed: int
) -> PoseObservations:
    """
    :return: ``observations`` with each orientation turned by a random angle of up to
        half a radian about the child's own x axis.
    """
    angles = np.random.default_rng(seed).uniform(
        -0.5, 0.5, len(observations.parent_T_child_stack)
    )
    stack = observations.parent_T_child_stack.copy()
    stack[:, :3, :3] = (
        Rotation.from_matrix(stack[:, :3, :3])
        * Rotation.from_rotvec(np.outer(angles, [1.0, 0.0, 0.0]))
    ).as_matrix()
    return PoseObservations(parent_T_child_stack=stack)


def line_covariance_without_fitted_count(
    *, fit: ScrewMotionFit
) -> npt.NDArray[np.float64]:
    """
    :return: The covariance of the direction, point and pitch of the axis the fit turns
        the child about, without the small-sample factor that counts its fitted numbers.
    """
    correlation = KnownErrorCorrelation.motion_capture_at_100_hz()
    return (
        fit.axis_line_estimate(error_correlation=correlation).covariance_matrix
        / fit.shared_parameter_covariance(
            error_correlation=correlation
        ).small_sample_factor
    )


def noise_implied_covariance(*, fit: ScrewMotionFit) -> npt.NDArray[np.float64]:
    """
    :return: The covariance of the pose at position zero and the screw axis that the
        fit's assumed noise implies, the inverse of the loss's curvature at the fit.
    """
    return fit.shared_parameter_covariance(
        error_correlation=KnownErrorCorrelation.motion_capture_at_100_hz()
    ).reduced_hessian_pseudo_inverse


# %% Isotropic noise
def test_isotropic_noise_reproduces_the_recorded_fits():
    """
    The same standard deviation about every axis weighs the errors as the recorded fits
    did.
    """
    recorded = json.loads(ObservationNoiseFile.ISOTROPIC_NOISE_FITS.read_text())
    computed = isotropic_noise_fits(noise=isotropic_tracker_noise())
    for name, fits in recorded.items():
        for quantity, value in fits.items():
            assert_allclose(computed[name][quantity], value, rtol=1e-7, atol=1e-12)


def test_isotropic_noise_has_one_standard_deviation_per_axis():
    """
    The one orientation standard deviation given holds about each of the child's three
    axes.
    """
    orientation_standard_deviation = 0.005
    noise = ObservationNoise.isotropic(
        position_standard_deviation=0.001,
        orientation_standard_deviation=orientation_standard_deviation,
    )
    assert_allclose(
        noise.orientation_standard_deviations, [orientation_standard_deviation] * 3
    )


def test_the_scale_of_an_unobserved_orientation_changes_no_evidence(
    monkeypatch: pytest.MonkeyPatch,
):
    """
    :attr:`ObservationNoise.unobserved_orientation_scale` only fixes how long a screw
    axis is, so whatever its value, every hypothesis of a set keeps its evidence.
    """
    observations = door_seen_through_a_free_grasp(
        noise=isotropic_tracker_noise(), seed=5
    )
    log_evidences = {}
    for scale in [ObservationNoise.unobserved_orientation_scale, 0.02, 50.0]:
        monkeypatch.setattr(ObservationNoise, "unobserved_orientation_scale", scale)
        hypotheses = door_against_a_slide(
            noise=ObservationNoise(
                position_standard_deviation=0.001,
                orientation_standard_deviations=np.array([0.005, 0.005, np.inf]),
            ),
            error_correlation=KnownErrorCorrelation.motion_capture_at_100_hz(),
            observations=observations,
        )
        log_evidences[scale] = [
            hypothesis.log_evidence for hypothesis in hypotheses.hypotheses
        ]
    default, *others = log_evidences.values()
    for other in others:
        assert_allclose(other, default, atol=1e-6)


# %% Unobserved axes
def test_a_rotation_about_an_unobserved_axis_changes_nothing():
    """
    However the child turns about an axis whose orientation is not observed, the fit,
    its covariance and its evidence stay the same, but for how the robust loss weighs an
    error split between the two other axes: far less than the noise.
    """
    motion = screw_motions()["revolute"]
    noise = ObservationNoise(
        position_standard_deviation=0.001,
        orientation_standard_deviations=np.array([np.inf, 0.005, 0.005]),
    )
    observations = motion.observe(noise=isotropic_tracker_noise(), seed=3)

    def updated(*, poses: PoseObservations) -> ScrewMotionHypothesis:
        hypothesis = ScrewMotionHypothesis(
            prior=true_belief(motion=motion, direction_degrees=10.0, line=0.05),
            prior_probability=0.5,
            noise=noise,
            model_error=ModelError.none(),
            error_correlation=KnownErrorCorrelation.motion_capture_at_100_hz(),
        )
        hypothesis.update(observations=poses)
        return hypothesis

    plain = updated(poses=observations)
    rotated = updated(poses=rotated_about_child_x(observations=observations, seed=4))
    assert_allclose(
        rotated.fit.predicted_parent_T_child_stack[:, :3, 3],
        plain.fit.predicted_parent_T_child_stack[:, :3, 3],
        atol=0.02 * noise.position_standard_deviation,
    )
    assert_allclose(
        rotated.screw_axis_covariance_matrix,
        plain.screw_axis_covariance_matrix,
        atol=1e-2 * np.abs(plain.screw_axis_covariance_matrix).max(),
    )
    assert rotated.log_evidence == pytest.approx(plain.log_evidence, abs=2e-2)


def test_a_door_seen_through_a_free_grasp_turns_once_the_free_axis_is_unobserved():
    """
    A grasp that never turns about the hinge's direction makes a door look like a slide;
    with that axis unobserved, the hinge wins and lies within its belief.
    """
    isotropic = isotropic_tracker_noise()
    observations = door_seen_through_a_free_grasp(noise=isotropic, seed=5)
    free_about_vertical = ObservationNoise(
        position_standard_deviation=0.001,
        orientation_standard_deviations=np.array([0.005, 0.005, np.inf]),
    )

    seen_as_turning = door_against_a_slide(
        noise=isotropic,
        error_correlation=KnownErrorCorrelation.motion_capture_at_100_hz(),
        observations=observations,
    )
    seen_through_grasp = door_against_a_slide(
        noise=free_about_vertical,
        error_correlation=KnownErrorCorrelation.motion_capture_at_100_hz(),
        observations=observations,
    )

    assert seen_as_turning.most_likely.prior is not seen_as_turning.hypotheses[0].prior
    hinge = seen_through_grasp.hypotheses[0]
    assert seen_through_grasp.most_likely is hinge
    line = hinge.fit.axis_line_estimate(
        error_correlation=KnownErrorCorrelation.motion_capture_at_100_hz()
    )
    belief = door_hinge()
    assert (
        angle_between(first=line.direction, second=np.array([0.0, 0.0, 1.0]))
        < belief.direction_standard_deviation
    )
    assert np.linalg.norm(line.point[:2]) < belief.line_standard_deviation


@pytest.mark.parametrize("seed", range(5))
def test_a_door_seen_through_a_free_grasp_turns_with_an_estimated_correlation(
    seed: int,
):
    """
    With the correlation of the errors estimated rather than known, the hinge still
    wins: misfitting the free grasp's observations earns the slide no softer loss.
    """
    hypotheses = door_against_a_slide(
        noise=ObservationNoise(
            position_standard_deviation=0.001,
            orientation_standard_deviations=np.array([0.005, 0.005, np.inf]),
        ),
        error_correlation=EstimatedErrorCorrelation(),
        observations=door_seen_through_a_free_grasp(
            noise=isotropic_tracker_noise(), seed=seed
        ),
    )

    assert hypotheses.probabilities[0] > 0.9


def test_no_observed_orientation_fits_the_positions_alone():
    """
    With no axis observed, the fit is the limit of an ever larger orientation noise,
    apart from the three numbers of the turn of the pose at position zero, which no
    longer count as fitted, and the positions alone still pin down the axis.
    """
    motion = screw_motions()["revolute"]
    observations = motion.observe(noise=isotropic_tracker_noise(), seed=6)
    unobserved = ScrewMotionFit.fit(
        observations=observations,
        noise=ObservationNoise(
            position_standard_deviation=0.001,
            orientation_standard_deviations=np.full(3, np.inf),
        ),
    )
    barely_observed = ScrewMotionFit.fit(
        observations=observations,
        noise=ObservationNoise.isotropic(
            position_standard_deviation=0.001, orientation_standard_deviation=1e4
        ),
    )

    covariance = line_covariance_without_fitted_count(fit=unobserved)
    assert np.all(np.isfinite(covariance))
    assert_allclose(
        covariance,
        line_covariance_without_fitted_count(fit=barely_observed),
        rtol=1e-3,
        atol=1e-12,
    )


def test_an_unobserved_axis_never_shrinks_the_covariance_the_noise_implies():
    """
    Leaving an axis unobserved removes information, so at the same fit the covariance of
    the screw axis the assumed noise implies can only grow.
    """
    motion = screw_motions()["revolute"]
    fit = ScrewMotionFit.fit(
        observations=motion.observe(noise=isotropic_tracker_noise(), seed=8),
        noise=isotropic_tracker_noise(),
    )
    observed = noise_implied_covariance(fit=fit)
    for axis in range(3):
        deviations = np.full(3, 0.005)
        deviations[axis] = np.inf
        unobserved = noise_implied_covariance(
            fit=replace(
                fit,
                noise=ObservationNoise(
                    position_standard_deviation=0.001,
                    orientation_standard_deviations=deviations,
                ),
            )
        )
        assert np.linalg.eigvalsh(unobserved[6:, 6:] - observed[6:, 6:]).min() >= (
            -1e-4 * np.linalg.eigvalsh(observed[6:, 6:]).max()
        )


@pytest.mark.parametrize("angle", [0.3, 1.0, np.pi / 2])
@pytest.mark.parametrize(
    "orientation_standard_deviations",
    [
        np.array([0.005, 0.005, np.inf]),
        np.array([0.003, 0.02, np.inf]),
        np.array([np.inf, 0.02, 0.003]),
        np.full(3, np.inf),
    ],
    ids=["equal", "unequal", "unequal about x", "all free"],
)
def test_turning_the_pose_at_position_zero_about_an_unobserved_axis_changes_nothing(
    orientation_standard_deviations: npt.NDArray[np.float64], angle: float
):
    """
    Nothing shows how the child is turned about an axis whose orientation is not
    observed, so a motion with its pose at position zero turned about that axis costs as
    much and has the same evidence, however unequal the noise about the other axes.
    """
    noise = ObservationNoise(
        position_standard_deviation=0.001,
        orientation_standard_deviations=orientation_standard_deviations,
    )
    hinge = door_against_a_slide(
        noise=noise,
        error_correlation=KnownErrorCorrelation.motion_capture_at_100_hz(),
        observations=door_seen_through_a_free_grasp(
            noise=isotropic_tracker_noise(), seed=9
        ),
    ).hypotheses[0]
    refinement = ScrewMotionRefinement(
        observations=hinge.used_observations, noise=noise, loss=hinge.loss
    )
    cost = refinement.summed_loss(parameters=hinge.parameters)
    log_evidence = hinge.log_evidence

    turn = np.eye(4)
    turn[:3, :3] = Rotation.from_rotvec(
        angle * np.eye(3)[np.flatnonzero(np.isinf(orientation_standard_deviations))[0]]
    ).as_matrix()
    hinge.parameters = replace(
        hinge.parameters,
        reference_parent_T_child=hinge.parameters.reference_parent_T_child @ turn,
    )

    assert refinement.summed_loss(parameters=hinge.parameters) == pytest.approx(
        cost, rel=1e-9
    )
    assert hinge.posterior_curvature(
        prior_weight=hinge.correlation_time
    ).log_evidence == pytest.approx(log_evidence, abs=1e-7)


@pytest.mark.parametrize("unobserved_axes", [[], [2], [0, 1, 2]])
def test_each_unobserved_axis_adds_a_change_no_prediction_shows(
    unobserved_axes: list[int],
):
    """
    Turning the pose at position zero about an axis whose orientation is not observed is
    one more change no prediction shows, besides the two every fit has.
    """
    observations = door_seen_through_a_free_grasp(
        noise=isotropic_tracker_noise(), seed=9
    )
    deviations = np.full(3, 0.005)
    deviations[unobserved_axes] = np.inf
    covariance = ScrewMotionFit.fit(
        observations=observations,
        noise=ObservationNoise(
            position_standard_deviation=0.001,
            orientation_standard_deviations=deviations,
        ),
    ).shared_parameter_covariance(
        error_correlation=KnownErrorCorrelation.motion_capture_at_100_hz()
    )
    unchanged = covariance.unobservable_directions
    assert unchanged.shape[1] == 2 + len(unobserved_axes)
    assert_allclose(unchanged.T @ unchanged, np.eye(unchanged.shape[1]), atol=1e-12)


# %% A child turning about its own origin
@pytest.mark.parametrize(
    "free_axis, turn_per_step", [(0, 1.0 / 59), (2, 0.0)], ids=["a radius", "its axis"]
)
def test_a_lid_grasped_at_its_center_turns_by_what_its_tilt_shows(
    free_axis: int, turn_per_step: float
):
    """
    A lid that turns about its own origin moves that origin nowhere, so only the tilt of
    the grasped axis shows its steps, and none show once the grasp is free about the
    lid's own axis.
    """
    steps = ScrewMotionParameters.estimate_position_steps(
        observations=PoseObservations(
            parent_T_child_stack=lid_poses(position_standard_deviation=0.0)
        ),
        noise=free_about_axis(free_axis=free_axis),
        screw_axis_entries=door_hinge().screw_axis_entries,
    )
    assert_allclose(steps, np.full(59, turn_per_step), atol=1e-12)


def test_a_lid_whose_turn_nothing_shows_keeps_finite_probabilities():
    """
    Through a grasp free about the lid's own axis its turn shows nowhere, and the
    beliefs are still weighed.
    """
    probabilities = door_against_a_slide(
        noise=free_about_axis(free_axis=2),
        error_correlation=KnownErrorCorrelation.motion_capture_at_100_hz(),
        observations=PoseObservations(
            parent_T_child_stack=lid_poses(position_standard_deviation=0.001)
        ),
    ).probabilities
    assert np.all(np.isfinite(probabilities))


@pytest.mark.parametrize("seed", range(3))
def test_a_lid_seen_through_a_free_grasp_turns(seed: int):
    """
    A lid grasped at its center by a grasp free about a radius turns with the tilt of
    that radius alone: the hinge through the lid's center beats a slide and finds how far
    it turned.
    """
    hypotheses = door_against_a_slide(
        noise=free_about_axis(free_axis=0),
        error_correlation=KnownErrorCorrelation.motion_capture_at_100_hz(),
        observations=PoseObservations(
            parent_T_child_stack=lid_poses(position_standard_deviation=0.001, seed=seed)
        ),
    )

    hinge = hypotheses.hypotheses[0]
    assert hypotheses.probabilities[0] > 0.99
    last_used_turn = np.linspace(0.0, 1.0, 60)[:: hinge.used_stride][-1]
    assert hinge.fit.positions[-1] == pytest.approx(last_used_turn, abs=0.01)


# %% Invalid standard deviations
@pytest.mark.parametrize(
    "deviations",
    [
        np.array([-0.005, 0.005, 0.005]),
        np.array([np.nan, 0.005, 0.005]),
        np.array([0.005, 0.005]),
        np.array([np.inf, np.inf, 0.005]),
    ],
)
def test_an_invalid_orientation_standard_deviation_raises(
    deviations: npt.NDArray[np.float64],
):
    with pytest.raises(InvalidStandardDeviationError):
        ObservationNoise(
            position_standard_deviation=0.001,
            orientation_standard_deviations=deviations,
        )


@pytest.mark.parametrize("deviation", [-0.001, np.nan, np.inf])
def test_an_invalid_position_standard_deviation_raises(deviation: float):
    with pytest.raises(InvalidStandardDeviationError):
        ObservationNoise.isotropic(
            position_standard_deviation=deviation, orientation_standard_deviation=0.005
        )
