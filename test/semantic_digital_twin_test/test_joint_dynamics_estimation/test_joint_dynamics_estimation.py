"""
Tests of the online estimation of how a joint resists motion.
"""

from __future__ import annotations

# %% Imports
import numpy as np
import pytest

from semantic_digital_twin.joint_dynamics_estimation.estimator import (
    OnlineResistanceEstimator,
)
from semantic_digital_twin.joint_dynamics_estimation.exceptions import (
    EmptyResistanceLawError,
    IrregularSamplingError,
    NonIncreasingTimeError,
    NonPositiveSettingError,
)
from semantic_digital_twin.joint_dynamics_estimation.filtering import (
    StateVariableFilter,
)
from semantic_digital_twin.joint_dynamics_estimation.resistance_law import (
    ConstantForceTerm,
    DampingTerm,
    DryFrictionTerm,
    InertiaTerm,
    LocalizedForceTerm,
    MotionDirection,
    ResistanceLaw,
    StiffnessTerm,
)
from .synthetic_joint import SyntheticJoint


# %% Fixtures
@pytest.fixture
def door_law() -> ResistanceLaw:
    """
    The law of a door with inertia, damping, dry friction and a spring.
    """
    return ResistanceLaw(
        terms=[InertiaTerm(), DampingTerm(), DryFrictionTerm(), StiffnessTerm()]
    )


@pytest.fixture
def door_joint(door_law: ResistanceLaw) -> SyntheticJoint:
    """
    A door of inertia 3.2 kg m², damping 0.8 N m s, dry friction 0.6 N m and a spring of
    1.5 N m per radian.
    """
    return SyntheticJoint(law=door_law, parameters=np.array([3.2, 0.8, 0.6, 1.5]))


def estimate(
    *, joint: SyntheticJoint, sampling_period: float = 0.002, **noise: float
) -> OnlineResistanceEstimator:
    """
    :return: An estimator that has taken in 20 s of the joint's measurements.
    """
    measurements = joint.measure(
        duration=20.0, sampling_period=sampling_period, **noise
    )
    estimator = OnlineResistanceEstimator(
        law=joint.law, sampling_period=sampling_period
    )
    for time, position, force in zip(
        measurements.times, measurements.positions, measurements.generalized_forces
    ):
        estimator.take_in_measurement(
            time=time, position=position, generalized_force=force
        )
    return estimator


# %% Estimation
def test_estimator_recovers_the_parameters_of_an_exact_law(
    door_joint: SyntheticJoint,
) -> None:
    estimator = estimate(joint=door_joint)
    assert estimator.belief.mean == pytest.approx(door_joint.parameters, rel=0.02)


def test_estimator_recovers_the_parameters_from_noisy_measurements(
    door_joint: SyntheticJoint,
) -> None:
    estimator = estimate(joint=door_joint, force_noise=0.3, position_noise=1e-4)
    assert estimator.belief.mean == pytest.approx(door_joint.parameters, rel=0.05)


def test_estimator_recovers_the_parameters_at_another_sampling_period(
    door_joint: SyntheticJoint,
) -> None:
    estimator = estimate(joint=door_joint, sampling_period=0.005)
    assert estimator.belief.mean == pytest.approx(door_joint.parameters, rel=0.02)


def test_estimator_recovers_a_localized_force() -> None:
    law = ResistanceLaw(
        terms=[
            InertiaTerm(),
            DampingTerm(),
            DryFrictionTerm(),
            LocalizedForceTerm(centre=0.2, width=0.1),
        ]
    )
    joint = SyntheticJoint(law=law, parameters=np.array([2.0, 1.0, 0.5, 3.0]))
    estimator = estimate(joint=joint)
    assert estimator.belief.mean == pytest.approx(joint.parameters, rel=0.02)


def test_belief_is_the_prior_before_any_measurement(door_law: ResistanceLaw) -> None:
    estimator = OnlineResistanceEstimator(law=door_law, sampling_period=0.002)
    assert estimator.belief.mean == pytest.approx(door_law.prior_means)
    assert estimator.parameter_standard_deviations() == pytest.approx(
        door_law.prior_standard_deviations
    )


def test_measurements_at_standstill_are_left_out(door_law: ResistanceLaw) -> None:
    estimator = OnlineResistanceEstimator(law=door_law, sampling_period=0.002)
    for step in range(2000):
        estimator.take_in_measurement(
            time=step * 0.002, position=0.3, generalized_force=0.5
        )
    assert estimator.belief.generalized_forces == []


def test_standard_deviations_shrink_with_measurements(
    door_joint: SyntheticJoint,
) -> None:
    estimator = estimate(joint=door_joint, force_noise=0.3, position_noise=1e-4)
    assert np.all(
        estimator.parameter_standard_deviations()
        < door_joint.law.prior_standard_deviations
    )


# %% Measurement order
def test_measurement_that_is_not_later_is_rejected(door_law: ResistanceLaw) -> None:
    estimator = OnlineResistanceEstimator(law=door_law, sampling_period=0.002)
    estimator.take_in_measurement(time=1.0, position=0.0, generalized_force=0.0)
    with pytest.raises(NonIncreasingTimeError):
        estimator.take_in_measurement(time=1.0, position=0.0, generalized_force=0.0)


def test_measurement_off_the_sampling_period_is_rejected(
    door_law: ResistanceLaw,
) -> None:
    estimator = OnlineResistanceEstimator(law=door_law, sampling_period=0.002)
    estimator.take_in_measurement(time=1.0, position=0.0, generalized_force=0.0)
    with pytest.raises(IrregularSamplingError):
        estimator.take_in_measurement(time=1.01, position=0.0, generalized_force=0.0)


# %% Settings
def test_law_without_terms_is_rejected() -> None:
    with pytest.raises(EmptyResistanceLawError):
        ResistanceLaw(terms=[])


def test_non_positive_bandwidth_is_rejected(door_law: ResistanceLaw) -> None:
    with pytest.raises(NonPositiveSettingError):
        OnlineResistanceEstimator(law=door_law, sampling_period=0.002, bandwidth=0.0)


def test_non_positive_bump_width_is_rejected() -> None:
    with pytest.raises(NonPositiveSettingError):
        LocalizedForceTerm(centre=0.0, width=0.0)


# %% Terms and filters
def test_localized_force_is_one_at_its_centre() -> None:
    term = LocalizedForceTerm(centre=0.4, width=0.1)
    assert term.evaluate(position=0.4, direction=MotionDirection.POSITIVE) == 1.0


def test_dry_friction_follows_the_direction_of_motion() -> None:
    term = DryFrictionTerm()
    assert term.evaluate(position=0.0, direction=MotionDirection.NEGATIVE) == float(
        MotionDirection.NEGATIVE
    )


def test_law_with_localized_forces_spans_the_range() -> None:
    law = ResistanceLaw.from_localized_forces(
        lowest_position=0.0, highest_position=1.0, count=3
    )
    centres = [
        term.centre for term in law.terms if isinstance(term, LocalizedForceTerm)
    ]
    assert centres == [0.0, 0.5, 1.0]
    assert isinstance(law.terms[-4], ConstantForceTerm)


def test_state_variable_filter_gives_the_velocity_of_a_ramp() -> None:
    velocity = 0.7
    state_variable_filter = StateVariableFilter(bandwidth=10.0, sampling_period=0.002)
    filtered = np.zeros(3)
    for step in range(2000):
        filtered = state_variable_filter.filter_position(
            position=velocity * step * 0.002
        )
    assert filtered[1] == pytest.approx(velocity, rel=1e-6)


def test_state_variable_filter_gives_the_acceleration_of_a_parabola() -> None:
    acceleration = 1.3
    state_variable_filter = StateVariableFilter(bandwidth=10.0, sampling_period=0.002)
    filtered = np.zeros(3)
    for step in range(3000):
        time = step * 0.002
        filtered = state_variable_filter.filter_position(
            position=0.5 * acceleration * time * time
        )
    assert filtered[2] == pytest.approx(acceleration, rel=1e-6)
