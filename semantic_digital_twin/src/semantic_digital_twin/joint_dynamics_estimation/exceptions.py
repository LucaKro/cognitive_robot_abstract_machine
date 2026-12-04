"""
Errors in estimating how a joint resists motion.
"""

from __future__ import annotations

# %% Imports
from dataclasses import dataclass

from semantic_digital_twin.exceptions import UsageError


# %% Configuration
@dataclass(kw_only=True)
class NonPositiveSettingError(UsageError):
    """
    Raised when a setting of the estimator that has to be positive, such as a filter
    bandwidth or a period, is zero or negative.
    """

    setting_name: str
    """
    The name of the setting.
    """

    value: float
    """
    The value it was given.
    """

    def error_message(self) -> str:
        return f"{self.setting_name} has to be positive, but is {self.value}."

    def suggest_correction(self) -> str:
        return f"give {self.setting_name} a positive value."


@dataclass(kw_only=True)
class NegativeStandardDeviationError(UsageError):
    """
    Raised when a standard deviation of measurement noise is negative.
    """

    noise_name: str
    """
    The name of the noise.
    """

    value: float
    """
    The value it was given.
    """

    def error_message(self) -> str:
        return f"The standard deviation {self.noise_name} is negative: {self.value}."

    def suggest_correction(self) -> str:
        return f"give {self.noise_name} a value of zero or more."


@dataclass(kw_only=True)
class EmptyResistanceLawError(UsageError):
    """
    Raised when a resistance law is given no terms, so it could not explain any torque.
    """

    def error_message(self) -> str:
        return "The resistance law has no terms."

    def suggest_correction(self) -> str:
        return "give the law at least one term, such as an inertia or a damping term."


# %% Measurements
@dataclass(kw_only=True)
class NonIncreasingTimeError(UsageError):
    """
    Raised when a measurement is not later than the one before it.
    """

    previous_time: float
    """
    The time of the previous measurement, in seconds.
    """

    time: float
    """
    The time of the rejected measurement, in seconds.
    """

    def error_message(self) -> str:
        return (
            f"A measurement at {self.time} s came after one at {self.previous_time} s; "
            f"measurements have to come in increasing time."
        )

    def suggest_correction(self) -> str:
        return (
            "pass measurements in the order they were taken, each later than the last."
        )


@dataclass(kw_only=True)
class IrregularSamplingError(UsageError):
    """
    Raised when the time between two measurements differs from the sampling period the
    filters were discretized for by more than the tolerated fraction.
    """

    sampling_period: float
    """
    The period the filters were discretized for, in seconds.
    """

    time_step: float
    """
    The time between the two measurements, in seconds.
    """

    tolerated_fraction: float
    """
    The fraction of the sampling period by which a time step may differ from it.
    """

    def error_message(self) -> str:
        return (
            f"Two measurements were {self.time_step} s apart, but the filters expect "
            f"{self.sampling_period} s give or take {self.tolerated_fraction:.0%}."
        )

    def suggest_correction(self) -> str:
        return (
            "pass measurements at the sampling period the estimator was created with, "
            "or resample them to it first."
        )
