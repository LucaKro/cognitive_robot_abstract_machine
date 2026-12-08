"""
Low-pass filters that give the filtered position, velocity and acceleration of a joint
without differentiating its noisy position, and filter any other signal the same way.
"""

from __future__ import annotations

# %% Imports
from dataclasses import dataclass, field

import numpy as np
from scipy import signal

from semantic_digital_twin.joint_dynamics_estimation.exceptions import (
    NonPositiveSettingError,
)


# %% Impulse responses
@dataclass(kw_only=True)
class ImpulseResponses:
    """
    How :class:`StateVariableFilter` answers a unit impulse at the first sample, from
    which follows how it passes white noise.
    """

    signal: np.ndarray
    """
    The response of the filter applied to signals other than the position, one value per
    sample, shaped (n,).
    """

    position: np.ndarray
    """
    The responses of the filtered position, velocity and acceleration, one row per
    sample, shaped (n, 3).
    """


# %% Discrete filters
@dataclass(kw_only=True)
class SecondOrderDiscreteFilter:
    """
    A discrete filter with two poles, run sample by sample on a scalar or a vector, in
    direct form II transposed.

    Before its first sample, the input counts as having been constant at that sample's
    value for ever, so a signal that does not start at zero causes no transient.
    """

    numerator: np.ndarray
    """
    The three numerator coefficients, normalized so that the first denominator
    coefficient is one.
    """

    denominator: np.ndarray
    """
    The three denominator coefficients, the first of them one.
    """

    _state: np.ndarray | None = field(default=None, init=False, repr=False)
    """
    The two delayed internal values, shaped like the input with a leading axis of two;
    None before the first sample.
    """

    @property
    def steady_state_gain(self) -> float:
        """
        The output per unit of a constant input.
        """
        return float(np.sum(self.numerator) / np.sum(self.denominator))

    def step(self, *, value: float | np.ndarray) -> np.ndarray:
        """
        :param value: The next input sample.
        :return: The next output sample, shaped like ``value``.
        """
        value = np.asarray(value, dtype=float)
        if self._state is None:
            steady_output = self.steady_state_gain * value
            delayed = self.numerator[2] * value - self.denominator[2] * steady_output
            self._state = np.stack(
                [
                    self.numerator[1] * value
                    - self.denominator[1] * steady_output
                    + delayed,
                    delayed,
                ]
            )
        output = self.numerator[0] * value + self._state[0]
        self._state[0] = (
            self.numerator[1] * value - self.denominator[1] * output + self._state[1]
        )
        self._state[1] = self.numerator[2] * value - self.denominator[2] * output
        return output


@dataclass(kw_only=True)
class StateVariableFilter:
    r"""
    The filter :math:`H(s) = a^2 / (s + a)^2` with bandwidth :math:`a`, discretized
    bilinearly, applied to the joint position as :math:`H`, :math:`sH` and
    :math:`s^2 H`, which give the filtered position, velocity and acceleration, and to
    any other signal as :math:`H`, so every filtered quantity satisfies the same law as
    the unfiltered ones.
    """

    bandwidth: float
    """
    The cut-off of the filter, in radians per second.
    """

    sampling_period: float
    """
    The time between two samples, in seconds.
    """

    def __post_init__(self) -> None:
        """
        :raises NonPositiveSettingError: if :attr:`bandwidth` or
            :attr:`sampling_period` is not positive.
        """
        if self.bandwidth <= 0:
            raise NonPositiveSettingError(
                setting_name="bandwidth", value=self.bandwidth
            )
        if self.sampling_period <= 0:
            raise NonPositiveSettingError(
                setting_name="sampling_period", value=self.sampling_period
            )
        self._position_filters = [
            self.create_filter(derivative_order=order) for order in range(3)
        ]
        self._signal_filter = self.create_filter(derivative_order=0)

    def create_filter(self, *, derivative_order: int) -> SecondOrderDiscreteFilter:
        r"""
        :param derivative_order: How often the filtered signal is differentiated: the
            filter is :math:`s^k H(s)` for ``derivative_order`` :math:`k`.
        :return: A new filter with no samples yet.
        """
        squared_bandwidth = self.bandwidth * self.bandwidth
        numerator = np.zeros(derivative_order + 1)
        numerator[0] = squared_bandwidth
        denominator = np.polymul([1.0, self.bandwidth], [1.0, self.bandwidth])
        discrete_numerator, discrete_denominator = signal.bilinear(
            numerator, denominator, fs=1.0 / self.sampling_period
        )
        discrete_numerator = np.pad(
            discrete_numerator, (3 - len(discrete_numerator), 0)
        )
        return SecondOrderDiscreteFilter(
            numerator=discrete_numerator / discrete_denominator[0],
            denominator=discrete_denominator / discrete_denominator[0],
        )

    def filter_position(self, *, position: float) -> np.ndarray:
        """
        :param position: The next joint position.
        :return: The filtered position, velocity and acceleration, in that order.
        """
        return np.array(
            [
                float(position_filter.step(value=position))
                for position_filter in self._position_filters
            ]
        )

    def filter_signal(self, *, value: float | np.ndarray) -> np.ndarray:
        """
        :param value: The next sample of the signals other than the position, such as
            the generalized force together with the motion functions of a law, always
            of the same shape: all of them share one filter state.
        :return: The filtered sample, shaped like ``value``.
        """
        return self._signal_filter.step(value=value)

    def impulse_responses(self, *, sample_count: int) -> ImpulseResponses:
        """
        :param sample_count: How many samples of the responses to compute.
        :return: The responses of new filters with these settings to a unit impulse
            after the input rested at zero; the filters of this instance keep their
            state.
        """
        responses = StateVariableFilter(
            bandwidth=self.bandwidth, sampling_period=self.sampling_period
        )
        responses.filter_signal(value=0.0)
        responses.filter_position(position=0.0)
        impulse = np.zeros(sample_count)
        impulse[0] = 1.0
        return ImpulseResponses(
            signal=np.array(
                [float(responses.filter_signal(value=value)) for value in impulse]
            ),
            position=np.array(
                [responses.filter_position(position=value) for value in impulse]
            ),
        )
