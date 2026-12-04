"""
Online estimation of a joint's resistance law from the joint position and the
generalized force a robot applies to it, sample by sample at the sensor rate.
"""

from __future__ import annotations

# %% Imports
from dataclasses import dataclass, field

import numpy as np

from krrood.patterns.classproperty import classproperty

from semantic_digital_twin.joint_dynamics_estimation.belief import ResistanceBelief
from semantic_digital_twin.joint_dynamics_estimation.exceptions import (
    IrregularSamplingError,
    NonIncreasingTimeError,
    NonPositiveSettingError,
)
from semantic_digital_twin.joint_dynamics_estimation.filtering import (
    StateVariableFilter,
)
from semantic_digital_twin.joint_dynamics_estimation.measurement_noise import (
    MeasurementNoise,
)
from semantic_digital_twin.joint_dynamics_estimation.resistance_law import (
    MotionDirection,
    PositionDerivativeTerm,
    ResistanceLaw,
)


# %% Estimator
@dataclass(kw_only=True)
class OnlineResistanceEstimator:
    """
    Estimates the parameters of :attr:`law` while the joint moves: every measurement is
    low-pass filtered, a filtered measurement is kept every :attr:`keeping_period`, and
    :attr:`belief` takes in the kept ones every :attr:`update_period`.

    Measurements are left out while the joint is at standstill or reverses, and for
    :attr:`settling_bandwidth_multiples` filter time constants after, since dry friction
    then holds any force below its breakaway force and breaks the law.

    .. note:: Start taking in measurements while the joint still rests. Started on a
        joint that already moves, the filters see a jump in velocity, which biases the
        estimate of a short motion.
    """

    law: ResistanceLaw
    """
    The law whose parameters are estimated.
    """

    sampling_period: float
    """
    The time between two measurements, in seconds.
    """

    measurement_noise: MeasurementNoise
    """
    The noise of the sensors, which decides how the filtered residuals are correlated
    over time in :meth:`parameter_standard_deviations`.
    """

    bandwidth: float = 10.0
    """
    The cut-off of the low-pass filter, in radians per second.

    Higher follows faster motions but lets more position noise into the acceleration.
    """

    direction_bandwidth: float = 100.0
    """
    The cut-off of the separate, faster velocity estimate that tells the direction of
    motion, in radians per second.
    """

    standstill_speed: float = 0.02
    """
    The speed below which the joint counts as standing still, in units of position per
    second.
    """

    settling_bandwidth_multiples: float = 6.0
    """
    How many filter time constants (one over :attr:`bandwidth`) after a standstill or
    reversal measurements are left out, until the filters have forgotten it.
    """

    keeping_period: float = 0.02
    """
    The time between two kept filtered measurements, in seconds.
    """

    update_period: float = 0.1
    """
    The time between two updates of :attr:`belief`, in seconds.
    """

    tolerated_sampling_deviation: float = 0.5
    """
    The fraction of :attr:`sampling_period` by which the time between two measurements
    may differ from it.
    """

    belief: ResistanceBelief = field(init=False)
    """
    What is known about the parameters so far.
    """

    def __post_init__(self) -> None:
        """
        :raises NonPositiveSettingError: if a period, bandwidth or speed setting is not
            positive.
        """
        positive_settings = {
            "direction_bandwidth": self.direction_bandwidth,
            "standstill_speed": self.standstill_speed,
            "keeping_period": self.keeping_period,
            "update_period": self.update_period,
        }
        for setting_name, value in positive_settings.items():
            if value <= 0:
                raise NonPositiveSettingError(setting_name=setting_name, value=value)
        self.belief = ResistanceBelief(law=self.law)
        self._filter = StateVariableFilter(
            bandwidth=self.bandwidth, sampling_period=self.sampling_period
        )
        self._direction_velocity = 0.0
        self._previous_position: float | None = None
        self._previous_time: float | None = None
        self._previous_direction = MotionDirection.STANDSTILL
        self._last_disturbance_time = -np.inf
        self._last_keeping_time = -np.inf
        self._last_update_time = -np.inf
        self._impulse_responses = self._filter.impulse_responses(
            sample_count=int(
                self.correlation_bandwidth_multiples
                / (self.bandwidth * self.sampling_period)
            )
        )
        self._pending_times: list[float] = []
        self._pending_regressors: list[np.ndarray] = []
        self._pending_forces: list[float] = []

    @property
    def _half_sample(self) -> float:
        """
        Half a sampling period, the slack when comparing elapsed times with periods.
        """
        return 0.5 * self.sampling_period

    @classproperty
    def correlation_bandwidth_multiples(cls) -> float:
        """
        Over how many filter time constants the filters' impulse responses are followed
        to tell how they correlate noise; beyond, the responses are negligible.
        """
        return 20.0

    @property
    def settling_time(self) -> float:
        """
        How long measurements are left out after a standstill or reversal, in seconds.
        """
        return self.settling_bandwidth_multiples / self.bandwidth

    def take_in_measurement(
        self, *, time: float, position: float, generalized_force: float
    ) -> None:
        """
        Filters one measurement and, when due, keeps it and updates :attr:`belief`.

        :param time: When it was taken, in seconds.
        :param position: The joint position.
        :param generalized_force: The force (sliding joint) or torque (turning joint)
            the robot applied along the joint.
        :raises NonIncreasingTimeError: if ``time`` is not later than the previous
            measurement's.
        :raises IrregularSamplingError: if the time since the previous measurement
            differs from :attr:`sampling_period` by more than the tolerated fraction.
        """
        self._check_time_step(time=time)
        direction = self._update_direction(position=position)
        if (
            direction == MotionDirection.STANDSTILL
            or direction != self._previous_direction
        ):
            self._last_disturbance_time = time
        self._previous_direction = direction

        filtered_motion = self._filter.filter_position(position=position)
        motion_functions = [
            term.evaluate(position=position, direction=direction)
            for term in self.law.motion_function_terms
        ]
        filtered_signals = self._filter.filter_signal(
            value=np.array([generalized_force] + motion_functions)
        )
        filtered_force = float(filtered_signals[0])
        filtered_functions = iter(filtered_signals[1:])
        regressors = np.array(
            [
                filtered_motion[term.derivative_order]
                if isinstance(term, PositionDerivativeTerm)
                else next(filtered_functions)
                for term in self.law.terms
            ]
        )
        self._keep_if_due(
            time=time, regressors=regressors, filtered_force=filtered_force
        )
        self._update_if_due(time=time)

    def _check_time_step(self, *, time: float) -> None:
        """
        :raises NonIncreasingTimeError: if ``time`` is not later than the previous
            measurement's.
        :raises IrregularSamplingError: if the step differs too much from
            :attr:`sampling_period`.
        """
        if self._previous_time is not None:
            if time <= self._previous_time:
                raise NonIncreasingTimeError(
                    previous_time=self._previous_time, time=time
                )
            time_step = time - self._previous_time
            if (
                abs(time_step - self.sampling_period)
                > self.tolerated_sampling_deviation * self.sampling_period
            ):
                raise IrregularSamplingError(
                    sampling_period=self.sampling_period,
                    time_step=time_step,
                    tolerated_fraction=self.tolerated_sampling_deviation,
                )
        self._previous_time = time

    def _update_direction(self, *, position: float) -> MotionDirection:
        """
        :param position: The next joint position.
        :return: The direction of motion from the fast velocity estimate.
        """
        if self._previous_position is None:
            self._previous_position = position
        raw_velocity = (position - self._previous_position) / self.sampling_period
        self._previous_position = position
        self._direction_velocity += (
            self.direction_bandwidth
            * self.sampling_period
            * (raw_velocity - self._direction_velocity)
        )
        if abs(self._direction_velocity) <= self.standstill_speed:
            return MotionDirection.STANDSTILL
        return MotionDirection(int(np.sign(self._direction_velocity)))

    def _keep_if_due(
        self, *, time: float, regressors: np.ndarray, filtered_force: float
    ) -> None:
        """
        Keeps the filtered measurement if a keeping period has passed and the filters
        have settled since the last standstill or reversal.
        """
        if time - self._last_keeping_time < self.keeping_period - self._half_sample:
            return
        self._last_keeping_time = time
        if time - self._last_disturbance_time < self.settling_time:
            return
        self._pending_times.append(time)
        self._pending_regressors.append(regressors)
        self._pending_forces.append(filtered_force)

    def _update_if_due(self, *, time: float) -> None:
        """
        Passes the kept measurements to :attr:`belief` if an update period has passed.
        """
        if time - self._last_update_time < self.update_period - self._half_sample:
            return
        self._last_update_time = time
        if not self._pending_forces:
            return
        self.belief.take_in(
            times=np.array(self._pending_times),
            regressors=np.array(self._pending_regressors),
            generalized_forces=np.array(self._pending_forces),
        )
        self._pending_times = []
        self._pending_regressors = []
        self._pending_forces = []

    def parameter_standard_deviations(self) -> np.ndarray:
        """
        :return: The standard deviation of each parameter, in the order of
            :attr:`law`'s terms, allowing for the correlation over time that the
            filters give :attr:`measurement_noise`.
        """
        mean = self.belief.mean
        position_coefficients = np.zeros(3)
        for index, term in enumerate(self.law.terms):
            if isinstance(term, PositionDerivativeTerm):
                position_coefficients[term.derivative_order] = mean[index]
        residual_correlation = self.measurement_noise.filtered_residual_correlation(
            impulse_responses=self._impulse_responses,
            position_coefficients=position_coefficients,
            sampling_period=self.sampling_period,
        )
        covariance = self.belief.correlated_noise_covariance(
            residual_correlation=residual_correlation
        )
        return np.sqrt(np.diag(covariance))
