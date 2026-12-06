"""
Tests of the uncertainty of a fitted screw motion.
"""

from __future__ import annotations

# %% Imports
import numpy as np
import numpy.typing as npt
import pytest
from numpy.testing import assert_allclose
from scipy.spatial.transform import RigidTransform, Rotation

from semantic_digital_twin.articulation_estimation.exceptions import (
    TooFewObservationsForUncertaintyError,
)
from semantic_digital_twin.articulation_estimation.fits import (
    ScrewMotionFit,
    ScrewMotionParameters,
)
from semantic_digital_twin.articulation_estimation.observations import (
    ObservationNoise,
    PoseObservations,
)
from semantic_digital_twin.articulation_estimation.refinement import (
    LinearizedPoseErrors,
    NormalEquations,
    SoftL1Loss,
)
from semantic_digital_twin.articulation_estimation.uncertainty import (
    AxisLineEstimate,
    EstimatedErrorCorrelation,
    KnownErrorCorrelation,
    ModelError,
    SharedParameterCovariance,
    SlidingDirectionEstimate,
)


# %% Helpers
@pytest.fixture()
def tracker_noise() -> ObservationNoise:
    """
    The noise of a good motion tracker: a millimeter and a quarter of a degree.
    """
    return ObservationNoise(
        position_standard_deviation=0.001, orientation_standard_deviation=0.005
    )


door_screw_axis = np.array([0.0, 0.0, 1.0, 0.0, -0.3, 0.02])
"""
A door that turns about the vertical line through (0.3, 0, 0), advancing 2 cm per
radian.
"""

door_reference_pose = RigidTransform.from_exp_coords([0.0, 0.2, -0.1, 0.4, 0.1, 0.0])
"""
The child's pose at position zero.
"""


def autoregressive_errors(
    *, generator: np.random.Generator, count: int, correlation: float
) -> npt.NDArray[np.float64]:
    """
    :return: Standard normal errors, shape (count, 6), each correlated with the one
        before by ``correlation``.
    """
    errors = np.empty((count, 6))
    errors[0] = generator.normal(size=6)
    for index in range(1, count):
        errors[index] = correlation * errors[index - 1] + np.sqrt(
            1 - correlation**2
        ) * generator.normal(size=6)
    return errors


def observed_door(
    *, noise: ObservationNoise, errors: npt.NDArray[np.float64]
) -> PoseObservations:
    """
    :param errors: The standardized position then orientation error of each pose.
    :return: The door's poses over 1.2 rad, disturbed by ``errors`` times ``noise``.
    """
    positions = np.linspace(0.0, 1.2, len(errors))
    poses = (
        RigidTransform.from_exp_coords(np.outer(positions, door_screw_axis)).as_matrix()
        @ door_reference_pose.as_matrix()
    )
    poses[:, :3, 3] += noise.position_standard_deviation * errors[:, :3]
    poses[:, :3, :3] = (
        Rotation.from_matrix(poses[:, :3, :3])
        * Rotation.from_rotvec(noise.orientation_standard_deviation * errors[:, 3:])
    ).as_matrix()
    return PoseObservations(parent_T_child_stack=poses)


def fitted_door(
    *, noise: ObservationNoise, seed: int, count: int = 60
) -> ScrewMotionFit:
    """
    :return: The fit of ``count`` poses of the door with independent errors.
    """
    errors = np.random.default_rng(seed).normal(size=(count, 6))
    return ScrewMotionFit.fit(
        observations=observed_door(noise=noise, errors=errors), noise=noise
    )


def line_vector(*, estimate: AxisLineEstimate) -> npt.NDArray[np.float64]:
    """
    :return: The direction, point and pitch of ``estimate`` as one vector.
    """
    return np.concatenate([estimate.direction, estimate.point, [estimate.pitch]])


# %% The shared numbers
def test_unobservable_directions_change_no_prediction(tracker_noise: ObservationNoise):
    """
    Along each unobservable direction of the shared numbers, a change of the positions
    cancels every error's change.
    """
    fit = fitted_door(noise=tracker_noise, seed=1)
    covariance = fit.shared_parameter_covariance(
        error_correlation=EstimatedErrorCorrelation()
    )
    linearized = covariance.linearized_errors
    for direction in covariance.unobservable_directions.T:
        shared_change = np.einsum("kic,c->ki", linearized.shared_jacobians, direction)
        position_changes = -np.sum(
            shared_change * linearized.position_jacobians, axis=1
        ) / np.sum(linearized.position_jacobians**2, axis=1)
        remaining = shared_change + position_changes[:, None] * (
            linearized.position_jacobians
        )
        assert np.max(np.abs(remaining)) < 1e-6 * np.max(np.abs(shared_change))


def test_pseudo_inverse_inverts_where_the_equations_are_regular(
    tracker_noise: ObservationNoise,
):
    """
    :math:`H H^{+} H = H`, and :math:`H^{+}` is zero along the unobservable directions.
    """
    covariance = fitted_door(noise=tracker_noise, seed=2).shared_parameter_covariance(
        error_correlation=EstimatedErrorCorrelation()
    )
    hessian = covariance.linearized_errors.normal_equations.reduced_hessian
    inverse = covariance.reduced_hessian_pseudo_inverse
    assert_allclose(
        hessian @ inverse @ hessian, hessian, atol=1e-8 * np.max(np.abs(hessian))
    )
    assert_allclose(
        inverse @ covariance.unobservable_directions,
        0.0,
        atol=1e-8 * np.max(np.abs(inverse)),
    )


def test_covariance_matches_the_spread_of_fits_with_independent_errors(
    tracker_noise: ObservationNoise,
):
    """
    Over 50 fits of 30 poses of the door with independent errors, the median of the axis
    line's errors normalized by its predicted covariance is that of a chi-squared
    distribution with its 5 numbers, 4.35.
    """
    true_line = AxisLineEstimate.from_screw_axis(
        screw_axis_entries=door_screw_axis,
        screw_axis_covariance=np.zeros((6, 6)),
        reference_point=door_reference_pose.translation,
    )
    normalized_errors = []
    for seed in range(50):
        estimate = fitted_door(
            noise=tracker_noise, seed=seed, count=30
        ).axis_line_estimate(error_correlation=EstimatedErrorCorrelation())
        error = line_vector(estimate=estimate) - line_vector(estimate=true_line)
        normalized_errors.append(
            error @ np.linalg.pinv(estimate.covariance_matrix, hermitian=True) @ error
        )
    assert 3.0 < np.median(normalized_errors) < 5.7


def test_too_few_observations_for_an_uncertainty_raise(tracker_noise: ObservationNoise):
    """
    Ten poses cannot show the spread of the ten shared numbers that change a prediction.
    """
    covariance = fitted_door(
        noise=tracker_noise, seed=5, count=10
    ).shared_parameter_covariance(error_correlation=EstimatedErrorCorrelation())
    with pytest.raises(TooFewObservationsForUncertaintyError):
        _ = covariance.covariance_matrix


# %% The correlation time
@pytest.mark.parametrize("correlation", [0.0, 0.5, 0.9])
def test_correlation_time_of_autoregressive_errors(correlation: float):
    r"""
    Errors each correlated with the one before by :math:`\phi` have a correlation time of
    :math:`(1 + \phi) / (1 - \phi)`.
    """
    errors = autoregressive_errors(
        generator=np.random.default_rng(3), count=20_000, correlation=correlation
    )
    count = len(errors)
    covariance = SharedParameterCovariance(
        linearized_errors=LinearizedPoseErrors(
            errors=errors,
            shared_jacobians=np.zeros((count, 6, 12)),
            position_jacobians=np.zeros((count, 6)),
            normal_equations=NormalEquations(
                shared_hessian=np.zeros((12, 12)),
                shared_gradient=np.zeros(12),
                position_hessians=np.ones(count),
                coupling=np.zeros((12, count)),
                position_gradients=np.zeros(count),
            ),
        ),
        loss=SoftL1Loss(scale=ScrewMotionParameters.outlier_threshold),
        screw_axis_entries=door_screw_axis,
        error_correlation=EstimatedErrorCorrelation(),
    )
    assert covariance.correlation_time == pytest.approx(
        (1 + correlation) / (1 - correlation), rel=0.1
    )


def test_known_correlation_scales_the_independent_covariance(
    tracker_noise: ObservationNoise,
):
    """
    A sensor's known correlation, in seconds, replaces the estimated one, whatever the
    errors: 0.06 s at 100 observations per second count as 6 observations.
    """
    fit = fitted_door(noise=tracker_noise, seed=6)
    covariance = fit.shared_parameter_covariance(
        error_correlation=KnownErrorCorrelation(
            correlation_seconds=0.06, observation_rate=100.0
        )
    )
    assert covariance.correlation_time == pytest.approx(6.0)
    assert_allclose(
        covariance.covariance_matrix, 6.0 * covariance.independent_covariance_matrix
    )


def test_a_correlation_shorter_than_one_observation_counts_as_one():
    """
    Noise correlated for less than the time between two observations leaves them
    independent.
    """
    correlation = KnownErrorCorrelation(
        correlation_seconds=0.001, observation_rate=10.0
    )

    assert correlation.correlation_time(errors=np.zeros((5, 6))) == 1.0


def test_correlated_errors_widen_the_covariance(tracker_noise: ObservationNoise):
    """
    The same door fit with correlated instead of independent errors predicts a wider
    spread, by its correlation time.
    """
    covariance = ScrewMotionFit.fit(
        observations=observed_door(
            noise=tracker_noise,
            errors=autoregressive_errors(
                generator=np.random.default_rng(4), count=300, correlation=0.9
            ),
        ),
        noise=tracker_noise,
    ).shared_parameter_covariance(error_correlation=EstimatedErrorCorrelation())
    assert covariance.correlation_time > 5
    assert_allclose(
        covariance.covariance_matrix,
        covariance.correlation_time * covariance.independent_covariance_matrix,
    )


# %% The axis
def central_difference_jacobian(
    *, quantities, screw_axis_entries: npt.NDArray[np.float64], step: float = 1e-6
) -> npt.NDArray[np.float64]:
    """
    :param quantities: Maps screw axis entries to a vector of quantities.
    :return: The derivative of ``quantities`` by the entries, by central differences.
    """
    return np.stack(
        [
            (
                quantities(screw_axis_entries + step * unit)
                - quantities(screw_axis_entries - step * unit)
            )
            / (2 * step)
            for unit in np.eye(6)
        ],
        axis=1,
    )


screw_axis_entries_off_the_origin = np.array([0.3, -0.5, 0.8, 0.2, 0.4, -0.1])
"""
A helical screw axis whose line passes away from the parent's origin.
"""

reference_point = np.array([0.5, -0.2, 0.9])
"""
A point away from the axis.
"""


def test_axis_line_covariance_propagates_by_its_derivative():
    """
    With the identity as the screw axis's covariance, the line's covariance is the
    product of its derivative with itself.
    """

    def quantities(entries: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """
        :return: The line's direction, point and pitch for ``entries``.
        """
        return line_vector(
            estimate=AxisLineEstimate.from_screw_axis(
                screw_axis_entries=entries,
                screw_axis_covariance=np.eye(6),
                reference_point=reference_point,
            )
        )

    jacobian = central_difference_jacobian(
        quantities=quantities, screw_axis_entries=screw_axis_entries_off_the_origin
    )
    estimate = AxisLineEstimate.from_screw_axis(
        screw_axis_entries=screw_axis_entries_off_the_origin,
        screw_axis_covariance=np.eye(6),
        reference_point=reference_point,
    )
    assert_allclose(estimate.covariance_matrix, jacobian @ jacobian.T, atol=1e-8)


def test_sliding_direction_covariance_propagates_by_its_derivative():
    """
    As for the axis line, for the direction a point of the child slides in.
    """

    def quantities(entries: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """
        :return: The sliding direction for ``entries``.
        """
        return SlidingDirectionEstimate.from_screw_axis(
            screw_axis_entries=entries,
            screw_axis_covariance=np.eye(6),
            child_point=reference_point,
        ).direction

    jacobian = central_difference_jacobian(
        quantities=quantities, screw_axis_entries=screw_axis_entries_off_the_origin
    )
    estimate = SlidingDirectionEstimate.from_screw_axis(
        screw_axis_entries=screw_axis_entries_off_the_origin,
        screw_axis_covariance=np.eye(6),
        child_point=reference_point,
    )
    assert_allclose(estimate.covariance_matrix, jacobian @ jacobian.T, atol=1e-8)


def test_a_known_correlation_of_every_third_observation_is_a_third_as_long():
    """
    The motion capture's correlation of 0.2 s spans 20 observations at 100 Hz, and
    6.7 of every third.
    """
    correlation = KnownErrorCorrelation.motion_capture_at_100_hz()
    assert correlation.thinned(stride=3).correlation_time(
        errors=np.zeros((1, 6))
    ) == pytest.approx(correlation.correlation_time(errors=np.zeros((1, 6))) / 3)


def test_an_estimated_correlation_is_estimated_from_the_thinned_errors_alike():
    """
    An estimated correlation reads the correlation from whichever errors it is given.
    """
    correlation = EstimatedErrorCorrelation()
    assert correlation.thinned(stride=3) is correlation


# %% The model error
def test_a_model_error_adds_its_variance_as_often_as_it_outlasts_the_noise():
    """
    An error correlated five times as long as the noise adds five times the share of its
    variance that varies within the fit's span.
    """
    noise = ObservationNoise(
        position_standard_deviation=0.001, orientation_standard_deviation=0.005
    )
    model_error = ModelError(
        standard_deviations=ObservationNoise(
            position_standard_deviation=0.002, orientation_standard_deviation=0.01
        ),
        error_correlation=KnownErrorCorrelation(
            correlation_seconds=1.0, observation_rate=100.0
        ),
    )
    noise_correlation = KnownErrorCorrelation.motion_capture_at_100_hz()
    span_observation_count = 501
    ratio = (
        model_error.spanned_variance_share(span_seconds=5.0)
        * model_error.error_correlation.correlation_observations
        / noise_correlation.correlation_observations
    )
    added = model_error.noise_added_to(
        noise=noise,
        noise_correlation_time=noise_correlation.correlation_observations,
        stride=1,
        spanned_observation_count=span_observation_count,
    )
    assert added.position_standard_deviation == pytest.approx(
        np.sqrt(0.001**2 + ratio * 0.002**2)
    )
    assert added.orientation_standard_deviation == pytest.approx(
        np.sqrt(0.005**2 + ratio * 0.01**2)
    )


def test_errors_decorrelate_by_their_lag_one_correlation_per_observation():
    """
    Errors three observations long are correlated by a half from one observation to the
    next, by a quarter two apart; errors no longer than one are not correlated at all.
    """
    three = KnownErrorCorrelation(correlation_seconds=0.03, observation_rate=100.0)
    none = KnownErrorCorrelation(correlation_seconds=0.0, observation_rate=100.0)
    lags = np.array([0.0, 1.0, 2.0])

    assert_allclose(three.correlations(lags=lags), [1.0, 0.5, 0.25])
    assert_allclose(none.correlations(lags=lags), [1.0, 0.0, 0.0])


def test_errors_decay_by_their_lag_one_correlation():
    """
    Errors correlated by a half from one observation to the next fall by a factor e
    within 1 / log 2 observations.
    """
    three = KnownErrorCorrelation(correlation_seconds=0.03, observation_rate=100.0)

    assert three.decay_seconds == pytest.approx(1.0 / (100.0 * np.log(2.0)))
    assert KnownErrorCorrelation.motion_capture_at_100_hz().thinned(
        stride=100
    ).decay_seconds == pytest.approx(0.0)


def model_error_decaying_in_one_second() -> ModelError:
    """
    :return: A model error whose correlation falls by a factor :math:`e` in a second.
    """
    return ModelError(
        standard_deviations=ObservationNoise(
            position_standard_deviation=0.002, orientation_standard_deviation=0.01
        ),
        error_correlation=KnownErrorCorrelation(
            correlation_seconds=1.0 / np.tanh(0.5 / 100.0) / 100.0,
            observation_rate=100.0,
        ),
    )


def test_a_fit_far_shorter_than_the_model_error_feels_little_of_it():
    """
    Within a span a hundredth of the decay time, the share of the variance that varies
    is a third of a hundredth, as for a random walk.
    """
    model_error = model_error_decaying_in_one_second()

    assert model_error.error_correlation.decay_seconds == pytest.approx(1.0)
    assert model_error.spanned_variance_share(span_seconds=0.01) == pytest.approx(
        0.01 / 3.0, rel=1e-2
    )


def test_a_fit_far_longer_than_the_model_error_feels_nearly_all_of_it():
    """
    Within a span a hundred decay times long, all but two hundredths of the variance
    varies.
    """
    assert model_error_decaying_in_one_second().spanned_variance_share(
        span_seconds=100.0
    ) == pytest.approx(0.98, rel=1e-3)


def test_white_errors_vary_fully_within_any_span():
    """
    Errors correlated no longer than one observation vary fully within any span.
    """
    assert ModelError.none().spanned_variance_share(span_seconds=0.01) == 1.0


def test_no_model_error_leaves_the_noise():
    """
    A joint that moves exactly along a screw axis adds nothing to the sensor's noise.
    """
    noise = ObservationNoise(
        position_standard_deviation=0.001, orientation_standard_deviation=0.005
    )
    assert (
        ModelError.none().noise_added_to(
            noise=noise,
            noise_correlation_time=6.7,
            stride=3,
            spanned_observation_count=300,
        )
        == noise
    )
