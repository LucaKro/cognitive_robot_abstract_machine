"""
Calibrates the uncertainty of the screw motion fit on the results of the RBO experiment,
as written by :mod:`experiments.articulation_estimation.runner`.

A fit's uncertainty is calibrated when each quantity a prior states lies within its
standard deviation of the reference as often as a normal error would, at every share of
a motion: an estimator that combines the fit with a prior relies on that throughout.
"""

from __future__ import annotations

# %% imports
import argparse
import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import numpy.typing as npt
from scipy.optimize import minimize
from scipy.stats import chi2, norm
from typing_extensions import Self

from experiments.articulation_estimation.dataset import JointKind
from experiments.articulation_estimation.evaluation import (
    JointMotionResult,
    UncertaintyErrors,
    floor_standard_deviations,
)
from krrood.adapters.json_serializer import from_json, to_json
from krrood.patterns.classproperty import classproperty
from semantic_digital_twin.articulation_estimation.uncertainty import (
    UncertaintyCalibration,
)


# %% samples


@dataclass(kw_only=True)
class CalibrationSample:
    """
    One fit's errors against its reference, with what the fit saw.
    """

    object_name: str
    """
    The object, by which samples are held out.
    """

    excursion_fraction: float
    """
    The share of the motion's excursion the fit saw, one for the full fit.
    """

    uncertainty_errors: UncertaintyErrors
    """
    The fit's errors and their uncalibrated covariances.
    """

    @classmethod
    def from_results(
        cls, *, results: list[JointMotionResult], kind: JointKind
    ) -> list[Self]:
        """
        :return: The samples of the full and partial fits of the joints of ``kind``,
            leaving out partial fits that saw too few observations for an uncertainty.
        """
        samples = []
        for result in results:
            if result.kind != kind:
                continue
            samples.append(
                cls(
                    object_name=result.object_name,
                    excursion_fraction=1.0,
                    uncertainty_errors=result.full_fit_uncertainty_errors,
                )
            )
            samples.extend(
                cls(
                    object_name=result.object_name,
                    excursion_fraction=partial_fit.excursion_fraction,
                    uncertainty_errors=partial_fit.uncertainty_errors,
                )
                for partial_fit in result.partial_fits
                if partial_fit.uncertainty_errors is not None
            )
        return samples


# %% the report


@dataclass(kw_only=True)
class FractionCalibration:
    """
    How well a calibration holds for the fits of one share of the motions.
    """

    excursion_fraction: float
    """
    The share of the excursion the fits saw.
    """

    sample_count: int
    """
    The number of fits.
    """

    within_spread_share: float
    """
    The share of errors within one standard deviation, 0.68 for a calibrated fit.
    """

    median_normalized_error: float
    """
    The median of :meth:`UncertaintyErrors.normalized_error`.
    """

    consistent_median_normalized_error: float
    """
    The median a calibrated fit gives: that of a chi-squared distribution.
    """

    within_bound_share: float
    """
    The share of normalized errors within the bound that a calibrated fit keeps with
    :attr:`CalibrationFit.bound_probability`.
    """


@dataclass(kw_only=True)
class CalibrationReport:
    """
    The calibration for one kind of joint, and how it holds on objects it was not fit
    to.
    """

    kind: JointKind
    """
    The kind of joint.
    """

    calibration: UncertaintyCalibration
    """
    The calibration fit to all objects.
    """

    held_out: list[FractionCalibration]
    """
    For each share of the excursion, how the calibration fit to all other objects holds
    on each object.
    """


# %% the fit


@dataclass(kw_only=True)
class CalibrationFit:
    """
    Fits the factor and the floors of an :class:`UncertaintyCalibration` so that the
    share of errors within their spread is that of normal errors at every share of the
    motion.
    """

    kind: JointKind
    """
    The kind of joint the samples are of.
    """

    samples: list[CalibrationSample]
    """
    The fits to calibrate on.
    """

    @classproperty
    def target_share(cls) -> float:
        """
        The share of normal errors within one standard deviation, about 0.68.
        """
        return float(2 * norm.cdf(1.0) - 1)

    @classproperty
    def bound_probability(cls) -> float:
        """
        The probability of the bound :attr:`FractionCalibration.within_bound_share`
        counts against, to show how heavy the tails of the errors are.
        """
        return 0.95

    @classproperty
    def indicator_width(cls) -> float:
        """
        Over how many standard deviations the smoothed indicator of an error within its
        spread falls from one to zero, so that the optimizer sees a slope.
        """
        return 0.05

    @classproperty
    def spread_bin_count(cls) -> int:
        """
        Into how many bins of equal size the errors are split by their predicted spread,
        so that the floor, which matters most for small spreads, and the factor can be
        told apart.
        """
        return 4

    @classproperty
    def shrinkage_candidates(cls) -> npt.NDArray[np.float64]:
        """
        The values of :attr:`UncertaintyCalibration.block_correlation_shrinkage` tried,
        in steps of a twentieth.
        """
        return np.linspace(0.0, 1.0, 21)

    @classproperty
    def starting_calibrations(cls) -> list[UncertaintyCalibration]:
        """
        The calibrations the optimizer starts from: factors an order of magnitude apart,
        with floors well below the spreads seen on the RBO dataset.
        """
        return [
            UncertaintyCalibration(
                covariance_factor=factor,
                direction_floor=0.003,
                line_floor=0.0003,
                pitch_floor=0.0003,
                block_correlation_shrinkage=0.0,
            )
            for factor in (3.0, 30.0, 300.0)
        ]

    @property
    def floor_count(self) -> int:
        """
        The number of floors that apply to the kind: the direction's alone for a
        prismatic joint, also the line's and the pitch's for a revolute one.
        """
        return 1 if self.kind == JointKind.PRISMATIC else 3

    def calibration_from_parameters(
        self, *, parameters: npt.NDArray[np.float64]
    ) -> UncertaintyCalibration:
        """
        :param parameters: The logarithms of the factor and of the floors that apply.
        """
        floors = np.zeros(3)
        floors[: self.floor_count] = np.exp(parameters[1:])
        return UncertaintyCalibration(
            covariance_factor=float(np.exp(parameters[0])),
            direction_floor=float(floors[0]),
            line_floor=float(floors[1]),
            pitch_floor=float(floors[2]),
            block_correlation_shrinkage=0.0,
        )

    def parameters_from_calibration(
        self, *, calibration: UncertaintyCalibration
    ) -> npt.NDArray[np.float64]:
        """
        :return: The inverse of :meth:`calibration_from_parameters`.
        """
        floors = [calibration.direction_floor, calibration.line_floor][
            : self.floor_count
        ]
        if self.floor_count == 3:
            floors.append(calibration.pitch_floor)
        return np.log([calibration.covariance_factor, *floors])

    def deviation(
        self,
        *,
        parameters: npt.NDArray[np.float64],
        stacked: StackedSamples,
    ) -> float:
        """
        :return: The summed squares, over each error's groups by share of the excursion
            and by :attr:`spread_bin_count` bins of predicted spread, of how far the
            smoothed share within the spread lies from :attr:`target_share`, in
            percentage points.
        """
        calibration = self.calibration_from_parameters(parameters=parameters)
        ratios = np.abs(stacked.errors) / np.sqrt(
            stacked.standard_deviations_squared(calibration=calibration)
        )
        within = 0.5 * (1 - np.tanh((ratios - 1) / (2 * self.indicator_width)))
        return float(
            sum(
                np.sum(
                    np.square(
                        100
                        * (
                            np.sum(within * group, axis=0) / np.sum(group, axis=0)
                            - self.target_share
                        )
                    )
                )
                for group in stacked.groups(bin_count=self.spread_bin_count)
            )
        )

    def fitted(self, *, samples: list[CalibrationSample]) -> UncertaintyCalibration:
        """
        :return: The calibration with the least :meth:`deviation` on ``samples``, from the
            best of :attr:`starting_calibrations`.
        """
        stacked = StackedSamples.from_samples(samples=samples)
        results = [
            minimize(
                lambda parameters: self.deviation(
                    parameters=parameters, stacked=stacked
                ),
                self.parameters_from_calibration(calibration=start),
                method="Nelder-Mead",
            )
            for start in self.starting_calibrations
        ]
        best = min(results, key=lambda result: result.fun)
        spreads = self.calibration_from_parameters(parameters=best.x)
        return min(
            (
                replace(spreads, block_correlation_shrinkage=float(shrinkage))
                for shrinkage in self.shrinkage_candidates
            ),
            key=lambda calibration: self.normalized_error_deviation(
                calibration=calibration, samples=samples
            ),
        )

    def normalized_error_deviation(
        self,
        *,
        calibration: UncertaintyCalibration,
        samples: list[CalibrationSample],
    ) -> float:
        """
        :return: The summed squares, over shares of the excursion, of the logarithm of
            the median :meth:`UncertaintyErrors.normalized_error` over the median a
            calibrated fit gives, which the shrinkage controls and the spreads do not.
        """
        consistent = chi2.median(len(samples[0].uncertainty_errors.errors))
        fractions = np.array([sample.excursion_fraction for sample in samples])
        normalized_errors = np.array(
            [
                sample.uncertainty_errors.normalized_error(calibration=calibration)
                for sample in samples
            ]
        )
        return float(
            sum(
                np.log(np.median(normalized_errors[fractions == fraction]) / consistent)
                ** 2
                for fraction in np.unique(fractions)
            )
        )

    def report(self) -> CalibrationReport:
        """
        :return: The calibration fit to all samples, and for each share of the excursion
            how the calibration fit to the other objects holds on each object.
        """
        held_out = []
        for object_name in sorted({sample.object_name for sample in self.samples}):
            calibration = self.fitted(
                samples=[
                    sample
                    for sample in self.samples
                    if sample.object_name != object_name
                ]
            )
            held_out.extend(
                (sample, calibration)
                for sample in self.samples
                if sample.object_name == object_name
            )
        return CalibrationReport(
            kind=self.kind,
            calibration=self.fitted(samples=self.samples),
            held_out=[
                self.fraction_calibration(
                    fraction=fraction,
                    pairs=[
                        (sample, calibration)
                        for sample, calibration in held_out
                        if sample.excursion_fraction == fraction
                    ],
                )
                for fraction in sorted(
                    {sample.excursion_fraction for sample in self.samples}
                )
            ],
        )

    def fraction_calibration(
        self,
        *,
        fraction: float,
        pairs: list[tuple[CalibrationSample, UncertaintyCalibration]],
    ) -> FractionCalibration:
        """
        :param pairs: The samples of one share of the excursion, each with the
            calibration fit without its object.
        """
        degrees_of_freedom = len(pairs[0][0].uncertainty_errors.errors)
        normalized_errors = np.array(
            [
                sample.uncertainty_errors.normalized_error(calibration=calibration)
                for sample, calibration in pairs
            ]
        )
        return FractionCalibration(
            excursion_fraction=fraction,
            sample_count=len(pairs),
            within_spread_share=float(
                np.mean(
                    [
                        sample.uncertainty_errors.within_spread(calibration=calibration)
                        for sample, calibration in pairs
                    ]
                )
            ),
            median_normalized_error=float(np.median(normalized_errors)),
            consistent_median_normalized_error=float(chi2.median(degrees_of_freedom)),
            within_bound_share=float(
                np.mean(
                    normalized_errors
                    <= chi2.ppf(self.bound_probability, degrees_of_freedom)
                )
            ),
        )


@dataclass(kw_only=True)
class StackedSamples:
    """
    The parts of a list of samples that the spread of their errors depends on, stacked
    so that a calibration applies to all at once.
    """

    errors: npt.NDArray[np.float64]
    """
    The errors of each sample, shape (n, d).
    """

    predicted_variances: npt.NDArray[np.float64]
    """
    The uncalibrated variance of each error, from the fit and the reference, shape (n,
    d).
    """

    floor_weights: npt.NDArray[np.float64]
    """
    How often each sample's floors count: once for the fit, and once for each fit the
    reference combines, divided by their number squared, shape (n,).
    """

    fractions: npt.NDArray[np.float64]
    """
    The share of the excursion each sample's fit saw, shape (n,).
    """

    kind: JointKind
    """
    The kind of joint, which decides which floor applies to which error.
    """

    @classmethod
    def from_samples(cls, *, samples: list[CalibrationSample]) -> Self:
        """
        :param samples: Samples of one kind of joint.
        """
        return cls(
            errors=np.array([sample.uncertainty_errors.errors for sample in samples]),
            predicted_variances=np.array(
                [
                    np.diag(
                        np.array(sample.uncertainty_errors.fit_covariance)
                        + np.array(sample.uncertainty_errors.reference_covariance)
                    )
                    for sample in samples
                ]
            ),
            floor_weights=np.array(
                [
                    1 + 1 / sample.uncertainty_errors.reference_fit_count
                    for sample in samples
                ]
            ),
            fractions=np.array([sample.excursion_fraction for sample in samples]),
            kind=samples[0].uncertainty_errors.kind,
        )

    def groups(self, *, bin_count: int) -> list[npt.NDArray[np.bool_]]:
        """
        :return: For each share of the excursion and each of ``bin_count`` bins of equal
            size by predicted variance, which errors belong to it, each of shape (n, d).
        """
        by_fraction = [
            np.repeat(
                (self.fractions == fraction)[:, None], self.errors.shape[1], axis=1
            )
            for fraction in np.unique(self.fractions)
        ]
        edges = np.quantile(
            self.predicted_variances, np.linspace(0, 1, bin_count + 1)[1:-1], axis=0
        )
        bins = np.stack(
            [
                np.searchsorted(edges[:, column], self.predicted_variances[:, column])
                for column in range(self.errors.shape[1])
            ],
            axis=1,
        )
        return by_fraction + [bins == index for index in range(bin_count)]

    def standard_deviations_squared(
        self, *, calibration: UncertaintyCalibration
    ) -> npt.NDArray[np.float64]:
        """
        :return: The calibrated variance of each error, shape (n, d), the diagonal of
            :meth:`UncertaintyErrors.calibrated_covariance`.
        """
        floors = floor_standard_deviations(kind=self.kind, calibration=calibration)
        return calibration.covariance_factor * self.predicted_variances + np.outer(
            self.floor_weights, np.square(floors)
        )


# %% command line


def main() -> None:
    """
    Calibrates each kind of joint on the results the command line names and writes the
    reports.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    results = from_json(json.loads(arguments.results.read_text()))
    reports = [
        CalibrationFit(
            kind=kind,
            samples=CalibrationSample.from_results(results=results, kind=kind),
        ).report()
        for kind in JointKind
        if any(result.kind == kind for result in results)
    ]
    arguments.output.write_text(json.dumps(to_json(reports)))


if __name__ == "__main__":
    main()
