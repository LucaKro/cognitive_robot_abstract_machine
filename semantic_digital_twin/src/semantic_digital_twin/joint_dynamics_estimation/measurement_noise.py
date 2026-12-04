"""
The noise of what a robot measures while it moves a joint, and how the estimator's
filters correlate it.
"""

from __future__ import annotations

# %% Imports
from dataclasses import dataclass

import numpy as np

from semantic_digital_twin.joint_dynamics_estimation.exceptions import (
    NegativeStandardDeviationError,
)
from semantic_digital_twin.joint_dynamics_estimation.filtering import ImpulseResponses


# %% Measurement noise
@dataclass(kw_only=True)
class MeasurementNoise:
    """
    The noise of the sensors, as standard deviations of independent, normally
    distributed errors of each measurement: a property of the sensors, measured once
    for them rather than estimated during a motion.
    """

    generalized_force_standard_deviation: float
    """
    The noise of the generalized force, in newton metres (turning joint) or newtons
    (sliding joint).
    """

    position_standard_deviation: float
    """
    The noise of the joint position, in radians or metres.
    """

    def __post_init__(self) -> None:
        """
        :raises NegativeStandardDeviationError: if a standard deviation is negative.
        """
        standard_deviations = {
            "generalized_force_standard_deviation": self.generalized_force_standard_deviation,
            "position_standard_deviation": self.position_standard_deviation,
        }
        for noise_name, value in standard_deviations.items():
            if value < 0:
                raise NegativeStandardDeviationError(noise_name=noise_name, value=value)

    def filtered_residual_correlation(
        self,
        *,
        impulse_responses: ImpulseResponses,
        position_coefficients: np.ndarray,
        sampling_period: float,
    ) -> ResidualCorrelation:
        """
        :param impulse_responses: How the estimator's filters answer an impulse.
        :param position_coefficients: The weights of the filtered position, velocity
            and acceleration in the law, such as stiffness, damping and inertia.
        :param sampling_period: The time between two measurements, in seconds.
        :return: The correlation over time of filtered residuals that this noise
            causes: the force noise through the filter of the force, and the position
            noise through the filtered position and its derivatives, as the law weighs
            them. Uncorrelated if there is no noise.
        """
        position_response = impulse_responses.position @ position_coefficients
        sample_count = len(impulse_responses.signal)
        autocovariance = np.array(
            [
                self.generalized_force_standard_deviation**2
                * impulse_responses.signal[lag:]
                @ impulse_responses.signal[: sample_count - lag]
                + self.position_standard_deviation**2
                * position_response[lag:]
                @ position_response[: sample_count - lag]
                for lag in range(sample_count)
            ]
        )
        if autocovariance[0] <= 0:
            return ResidualCorrelation(
                autocorrelation=np.ones(1), sampling_period=sampling_period
            )
        return ResidualCorrelation(
            autocorrelation=autocovariance / autocovariance[0],
            sampling_period=sampling_period,
        )


# %% Residual correlation
@dataclass(kw_only=True)
class ResidualCorrelation:
    """
    How strongly two filtered residuals are correlated, by how far apart they were
    measured.
    """

    autocorrelation: np.ndarray
    """
    The correlation of two residuals by their distance in samples, one at distance zero
    and zero beyond the last entry.
    """

    sampling_period: float
    """
    The time between two samples, in seconds.
    """

    @property
    def longest_correlated_lag(self) -> float:
        """
        The longest time apart at which two residuals are still correlated, in seconds.
        """
        return (len(self.autocorrelation) - 1) * self.sampling_period

    def correlations(self, *, time_differences: np.ndarray) -> np.ndarray:
        """
        :param time_differences: Times between pairs of residuals, in seconds.
        :return: The correlation of each pair.
        """
        lags = np.rint(np.abs(time_differences) / self.sampling_period).astype(int)
        within = lags < len(self.autocorrelation)
        return np.where(
            within,
            self.autocorrelation[np.minimum(lags, len(self.autocorrelation) - 1)],
            0.0,
        )
