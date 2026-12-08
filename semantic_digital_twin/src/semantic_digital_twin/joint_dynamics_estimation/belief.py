"""
What is known about the parameters of a resistance law: a normal distribution, updated
exactly as filtered measurements come in.
"""

from __future__ import annotations

# %% Imports
from dataclasses import dataclass, field

import numpy as np

from krrood.patterns.classproperty import classproperty

from semantic_digital_twin.joint_dynamics_estimation.measurement_noise import (
    ResidualCorrelation,
)
from semantic_digital_twin.joint_dynamics_estimation.resistance_law import (
    ResistanceLaw,
)


# %% Belief
@dataclass(kw_only=True)
class ResistanceBelief:
    """
    A normal distribution over the parameters of :attr:`law`, from a prior in physical
    units and linear measurements whose noise variance is estimated from their
    residuals.

    .. note:: The prior does not scale with the noise, unlike a conjugate
        normal-inverse-gamma prior, which would pull the parameters towards the prior
        mean the harder the cleaner the measurements are.
    """

    law: ResistanceLaw
    """
    The law whose parameters the distribution is over.
    """

    noise_variance_floor: float = 1e-8
    """
    The smallest noise variance assumed, so a perfect fit does not claim infinite
    certainty; in squared units of generalized force.
    """

    times: list[float] = field(default_factory=list, init=False)
    """
    When each measurement taken in was made, in seconds.
    """

    regressor_rows: list[np.ndarray] = field(default_factory=list, init=False)
    """
    The filtered regressors of every measurement taken in, one row per measurement.
    """

    generalized_forces: list[float] = field(default_factory=list, init=False)
    """
    The filtered generalized force of every measurement taken in.
    """

    mean: np.ndarray = field(init=False)
    """
    The most likely parameters, in the order of :attr:`law`'s terms.
    """

    precision: np.ndarray = field(init=False)
    """
    The inverse of the covariance of the parameters.
    """

    noise_variance: float = field(init=False)
    """
    The estimated variance of the filtered generalized force around the law.
    """

    def __post_init__(self) -> None:
        self.mean = self.law.prior_means
        self.precision = np.diag(1.0 / self.law.prior_standard_deviations**2)
        self.noise_variance = 1.0
        parameter_count = len(self.law.terms)
        self._gram_matrix = np.zeros((parameter_count, parameter_count))
        self._moment_vector = np.zeros(parameter_count)
        self._squared_force_sum = 0.0

    @property
    def prior_precision(self) -> np.ndarray:
        """
        The inverse of the prior covariance of the parameters.
        """
        return np.diag(1.0 / self.law.prior_standard_deviations**2)

    def take_in(
        self,
        *,
        times: np.ndarray,
        regressors: np.ndarray,
        generalized_forces: np.ndarray,
    ) -> None:
        """
        Updates the distribution with new measurements.

        :param times: When each measurement was made, in seconds.
        :param regressors: One filtered regressor row per measurement, shaped (n, p).
        :param generalized_forces: The filtered generalized force of each measurement.
        """
        self.times.extend(times)
        self.regressor_rows.extend(regressors)
        self.generalized_forces.extend(generalized_forces)
        self._gram_matrix += regressors.T @ regressors
        self._moment_vector += regressors.T @ generalized_forces
        self._squared_force_sum += float(generalized_forces @ generalized_forces)
        self._solve()

    def _solve(self) -> None:
        """
        Alternates between the mean given the noise variance and the noise variance
        given the residuals of the mean, a few times, which settles quickly.
        """
        prior_precision = self.prior_precision
        prior_information = prior_precision @ self.law.prior_means
        measurement_count = len(self.generalized_forces)
        degrees_of_freedom = max(measurement_count - len(self.law.terms), 1)
        for _ in range(self.fixed_point_iterations):
            self.precision = prior_precision + self._gram_matrix / self.noise_variance
            self.mean = np.linalg.solve(
                self.precision,
                prior_information + self._moment_vector / self.noise_variance,
            )
            residual_sum = (
                self._squared_force_sum
                - 2.0 * self.mean @ self._moment_vector
                + self.mean @ self._gram_matrix @ self.mean
            )
            self.noise_variance = max(
                residual_sum / degrees_of_freedom, self.noise_variance_floor
            )
        self.precision = prior_precision + self._gram_matrix / self.noise_variance

    @classproperty
    def fixed_point_iterations(cls) -> int:
        """
        How often :meth:`_solve` alternates between mean and noise variance.
        """
        return 3

    @property
    def covariance(self) -> np.ndarray:
        """
        The covariance of the parameters if the residuals were independent.
        """
        return np.linalg.inv(self.precision)

    def correlated_noise_covariance(
        self, *, residual_correlation: ResidualCorrelation
    ) -> np.ndarray:
        """
        The covariance of the parameters with residuals correlated over time as
        ``residual_correlation`` states, with the prior as pseudo-measurements and the
        noise variance estimated from the residuals for that correlation.

        :param residual_correlation: How strongly two residuals are correlated by how
            far apart they were measured.
        :return: The covariance, in the order of :attr:`law`'s terms; the prior
            covariance before any measurement.
        """
        if not self.regressor_rows:
            return self.covariance
        regressors = np.array(self.regressor_rows)
        times = np.array(self.times)
        residuals = np.array(self.generalized_forces) - regressors @ self.mean
        correlated_gram = regressors.T @ regressors
        for offset in range(1, len(times)):
            correlations = residual_correlation.correlations(
                time_differences=times[offset:] - times[:-offset]
            )
            if not np.any(correlations):
                break
            cross = (regressors[offset:] * correlations[:, None]).T @ regressors[
                :-offset
            ]
            correlated_gram += cross + cross.T
        information = self.prior_precision * self.noise_variance + self._gram_matrix
        information_inverse = np.linalg.inv(information)
        effective_degrees_of_freedom = len(residuals) - np.trace(
            information_inverse @ correlated_gram
        )
        residual_variance = max(
            float(residuals @ residuals) / max(effective_degrees_of_freedom, 1.0),
            self.noise_variance_floor,
        )
        return (
            residual_variance
            * information_inverse
            @ correlated_gram
            @ information_inverse
        )
