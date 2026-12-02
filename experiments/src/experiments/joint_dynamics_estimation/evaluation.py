"""
Runs the estimator on simulated parts and measures how close its estimates come to the
truth and how often its stated uncertainty covers the error.
"""

from __future__ import annotations

# %% Imports
from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np
from scipy.stats import norm
from typing_extensions import Self

from experiments.joint_dynamics_estimation.simulated_joints import (
    CompliantPull,
    PartKind,
    PartSampler,
    SensorNoise,
    SimulatedPart,
)
from krrood.patterns.classproperty import classproperty
from semantic_digital_twin.joint_dynamics_estimation.estimator import (
    OnlineResistanceEstimator,
)
from semantic_digital_twin.joint_dynamics_estimation.resistance_law import (
    DampingTerm,
    DryFrictionTerm,
    InertiaTerm,
)


# %% Compared parameters
class ComparedParameter(StrEnum):
    """
    The parameters every kind of part has and the experiment compares with the truth,
    named as the estimator's terms name them.
    """

    INERTIA = InertiaTerm().parameter_name
    """
    The inertia about, or the mass along, the joint.
    """

    DAMPING = DampingTerm().parameter_name
    """
    The viscous friction.
    """

    DRY_FRICTION = DryFrictionTerm().parameter_name
    """
    The Coulomb friction.
    """


# %% One part
@dataclass(kw_only=True)
class PartEstimate:
    """
    The estimate of one simulated part, next to its truth, for each
    :class:`ComparedParameter` in order.
    """

    kind: PartKind
    """
    The kind of part.
    """

    true_values: list[float]
    """
    The true parameters.
    """

    estimated_values: list[float]
    """
    The estimated parameters.
    """

    standard_deviations: list[float]
    """
    The standard deviations the estimator states for them.
    """

    @property
    def relative_errors(self) -> np.ndarray:
        """
        The absolute errors divided by the true values.
        """
        truth = np.array(self.true_values)
        return np.abs(np.array(self.estimated_values) - truth) / truth

    @property
    def standardized_errors(self) -> np.ndarray:
        """
        The errors divided by the stated standard deviations.
        """
        return (
            np.array(self.estimated_values) - np.array(self.true_values)
        ) / np.array(self.standard_deviations)

    @classmethod
    def from_simulation(
        cls,
        *,
        part: SimulatedPart,
        pull: CompliantPull,
        sampling_period: float,
        noise: SensorNoise,
        random: np.random.Generator,
    ) -> Self:
        """
        :param part: The part to pull.
        :param pull: How the robot pulls it.
        :param sampling_period: The time between two measurements, in seconds.
        :param noise: The noise on the measurements.
        :param random: The source of the noise.
        :return: The estimate after the whole pull, next to the truth.
        """
        recording = pull.record(
            part=part, sampling_period=sampling_period, noise=noise, random=random
        )
        law = part.create_resistance_law()
        estimator = OnlineResistanceEstimator(law=law, sampling_period=sampling_period)
        for time, position, force in zip(
            recording.times, recording.positions, recording.generalized_forces
        ):
            estimator.take_in_measurement(
                time=time, position=position, generalized_force=force
            )
        indices = [
            law.parameter_names.index(parameter) for parameter in ComparedParameter
        ]
        standard_deviations = estimator.parameter_standard_deviations()
        return cls(
            kind=part.kind,
            true_values=[recording.inertia, part.damping, part.dry_friction],
            estimated_values=[float(estimator.belief.mean[index]) for index in indices],
            standard_deviations=[
                float(standard_deviations[index]) for index in indices
            ],
        )


# %% Widening the uncertainty
@dataclass(kw_only=True)
class UncertaintyWidening:
    """
    Factors that widen the stated standard deviations so that a share
    :attr:`target_probability` of the errors falls within one widened standard
    deviation, one factor per :class:`ComparedParameter`.
    """

    factors: list[float]
    """
    The factor for each compared parameter, in order.
    """

    target_probability: float = field(default=0.6827)
    """
    The share of errors one standard deviation of a normal distribution covers.
    """

    @classmethod
    def from_estimates(cls, *, estimates: list[PartEstimate]) -> Self:
        """
        :param estimates: Estimates to calibrate on.
        :return: The factors that make the median standardized error equal the
            median of a standard normal one, per parameter.
        """
        standardized = np.abs([estimate.standardized_errors for estimate in estimates])
        return cls(
            factors=[
                float(factor)
                for factor in np.median(standardized, axis=0)
                / cls.median_absolute_normal
            ]
        )

    @classproperty
    def median_absolute_normal(cls) -> float:
        """
        The median of the absolute value of a standard normal variable.
        """
        return float(norm.ppf(0.75))

    def coverage(
        self, *, estimates: list[PartEstimate], interval_half_width: float
    ) -> list[float]:
        """
        :param estimates: The estimates to check.
        :param interval_half_width: The half-width of the interval in widened standard
            deviations, such as 1 or 1.96.
        :return: For each parameter, the share of estimates whose error lies within the
            interval.
        """
        standardized = np.abs([estimate.standardized_errors for estimate in estimates])
        return [
            float(share)
            for share in np.mean(
                standardized / np.array(self.factors) <= interval_half_width, axis=0
            )
        ]


# %% The experiment
@dataclass(kw_only=True)
class KindSummary:
    """
    How the estimator did on one kind of part, per :class:`ComparedParameter` in order.
    """

    kind: PartKind
    """
    The kind of part.
    """

    part_count: int
    """
    How many parts were estimated.
    """

    median_relative_errors: list[float]
    """
    The median of the relative errors.
    """

    coverage_68: list[float]
    """
    The share of errors within one stated standard deviation, which ought to be 0.68.
    """

    coverage_95: list[float]
    """
    The share of errors within 1.96 stated standard deviations, which ought to be 0.95.
    """

    widened_coverage_68: list[float]
    """
    As :attr:`coverage_68`, with the standard deviations widened by the factors fitted
    on the calibration parts of all kinds.
    """

    widened_coverage_95: list[float]
    """
    As :attr:`coverage_95`, widened the same way.
    """


@dataclass(kw_only=True)
class ExperimentResults:
    """
    The outcome of :class:`JointDynamicsExperiment`.
    """

    widening: UncertaintyWidening
    """
    The widening fitted on the calibration parts.
    """

    summaries: list[KindSummary]
    """
    One summary per kind of part, over its test parts.
    """

    estimates: list[PartEstimate]
    """
    Every estimate, calibration and test parts alike.
    """


@dataclass(kw_only=True)
class JointDynamicsExperiment:
    """
    Draws :attr:`parts_per_kind` parts of every kind, pulls each open and partly shut,
    and estimates its resistance. The first half of each kind's parts calibrates an
    :class:`UncertaintyWidening`, the second half tests it.
    """

    parts_per_kind: int = 30
    """
    How many parts of each kind are simulated.
    """

    seed: int = 0
    """
    The seed of all random draws.
    """

    sampling_period: float = 0.002
    """
    The time between two measurements, in seconds.
    """

    noise: SensorNoise = field(default_factory=SensorNoise)
    """
    The noise on the measurements.
    """

    def run(self) -> ExperimentResults:
        """
        :return: The estimates, the fitted widening and a summary per kind.
        """
        random = np.random.default_rng(self.seed)
        sampler = PartSampler(random=random)
        estimates_per_kind: dict[PartKind, list[PartEstimate]] = {}
        for kind in PartKind:
            estimates_per_kind[kind] = []
            for _ in range(self.parts_per_kind):
                part = sampler.sample(kind=kind)
                estimates_per_kind[kind].append(
                    PartEstimate.from_simulation(
                        part=part,
                        pull=CompliantPull.from_random(part=part, random=random),
                        sampling_period=self.sampling_period,
                        noise=self.noise,
                        random=random,
                    )
                )
        half = self.parts_per_kind // 2
        calibration = [
            estimate
            for estimates in estimates_per_kind.values()
            for estimate in estimates[:half]
        ]
        widening = UncertaintyWidening.from_estimates(estimates=calibration)
        stated = UncertaintyWidening(factors=[1.0] * len(ComparedParameter))
        summaries = [
            KindSummary(
                kind=kind,
                part_count=len(estimates[half:]),
                median_relative_errors=[
                    float(error)
                    for error in np.median(
                        [estimate.relative_errors for estimate in estimates[half:]],
                        axis=0,
                    )
                ],
                coverage_68=stated.coverage(
                    estimates=estimates[half:], interval_half_width=1.0
                ),
                coverage_95=stated.coverage(
                    estimates=estimates[half:], interval_half_width=1.96
                ),
                widened_coverage_68=widening.coverage(
                    estimates=estimates[half:], interval_half_width=1.0
                ),
                widened_coverage_95=widening.coverage(
                    estimates=estimates[half:], interval_half_width=1.96
                ),
            )
            for kind, estimates in estimates_per_kind.items()
        ]
        all_estimates = [
            estimate
            for estimates in estimates_per_kind.values()
            for estimate in estimates
        ]
        return ExperimentResults(
            widening=widening, summaries=summaries, estimates=all_estimates
        )
