"""
Competing beliefs about how a child moves, each refit to the poses observed so far
whenever new ones arrive, so that a robot can act on the most probable one while the
motion goes on.
"""

from __future__ import annotations

# %% Imports
from dataclasses import dataclass, field, replace

import numpy as np
import numpy.typing as npt
from scipy.special import logsumexp
from typing_extensions import Self

from semantic_digital_twin.articulation_estimation.exceptions import (
    NoHypothesesError,
    UnfittedHypothesisError,
)
from semantic_digital_twin.articulation_estimation.fits import (
    ScrewMotionFit,
    ScrewMotionParameters,
)
from semantic_digital_twin.articulation_estimation.observations import (
    ObservationNoise,
    PoseObservations,
)
from semantic_digital_twin.articulation_estimation.priors import ArticulationPrior
from semantic_digital_twin.articulation_estimation.refinement import (
    ScrewMotionRefinement,
    SoftL1Loss,
)
from semantic_digital_twin.articulation_estimation.uncertainty import (
    ErrorCorrelation,
    ModelError,
)


# %% The posterior near a fit
@dataclass(kw_only=True)
class PosteriorCurvature:
    """
    How sharply a belief and the observations pin down the shared numbers that change a
    prediction, at the fit that explains the observations best given the belief.
    """

    observable_directions: npt.NDArray[np.float64]
    """
    An orthonormal basis of the changes of the twelve shared numbers that change a
    prediction, shape (12, k).
    """

    hessian: npt.NDArray[np.float64]
    """
    The curvature of the :attr:`cost` along :attr:`observable_directions`, shape (k, k).
    """

    cost: float
    """
    The observations' loss tempered by the belief's weight, plus the belief's cost.
    """

    prior_log_normalization: float
    """
    The log of the belief's normalization, see
    :attr:`LinearizedPriorResiduals.log_normalization`.
    """

    @property
    def is_positive(self) -> bool:
        """
        Whether the curvature is positive in every direction, so that the posterior is
        approximately normal.
        """
        return bool(np.linalg.slogdet(self.hessian)[0] > 0)

    @property
    def log_evidence(self) -> float:
        r"""
        The Laplace approximation of the log evidence with the positions profiled out,
        :math:`-C - \frac{1}{2} \log\det H + \frac{1}{2} \log\det(J_p^T J_p)` for the
        :attr:`cost` :math:`C`, up to a constant all hypotheses share.
        """
        return (
            -self.cost
            - 0.5 * np.linalg.slogdet(self.hessian)[1]
            + self.prior_log_normalization
        )

    @property
    def covariance_matrix(self) -> npt.NDArray[np.float64]:
        """
        The covariance of the twist of the pose at position zero and of the screw axis
        entries, shape (12, 12), zero in the directions that change no prediction.
        """
        return (
            self.observable_directions
            @ np.linalg.inv(self.hessian)
            @ self.observable_directions.T
        )


# %% One hypothesis
@dataclass(kw_only=True)
class ScrewMotionHypothesis:
    """
    A belief about how the child moves, and the motion that explains the observations so
    far best given it: the observations' robust loss plus the belief's cost, weighted by
    the errors' correlation time. Each :meth:`update` starts from the previous motion,
    so that it takes a few steps, and then weighs how well the belief explains them.
    """

    prior: ArticulationPrior
    """
    The belief.
    """

    noise: ObservationNoise
    """
    The noise the sensor adds to each observation.
    """

    model_error: ModelError
    """
    How far the joint strays from any screw motion, which the fit weighs the errors by
    together with :attr:`noise`.
    """

    prior_probability: float
    """
    How probable the belief is before any observation, against the other hypotheses it
    competes with.
    """

    error_correlation: ErrorCorrelation
    """
    How the errors of consecutive observations are correlated; the belief counts as much
    as their correlation time at the stride the fit uses.
    """

    observation_stride: int = 3
    """
    The fit uses every this many-th observation: consecutive observations of a tracker
    at 100 Hz have strongly correlated errors and add little.
    """

    observation_budget: int = 100
    """
    The most observations the fit uses: once more would be used, the stride doubles, so
    that an update takes about the same time however long the motion goes on.
    """

    loss: SoftL1Loss = field(
        default_factory=lambda: SoftL1Loss(
            scale=ScrewMotionParameters.outlier_threshold
        )
    )
    """
    The loss of each standardized error.
    """

    parameters: ScrewMotionParameters | None = field(default=None, init=False)
    """
    The motion that explained the used observations best at the last :meth:`update`,
    none before the first.
    """

    log_evidence: float = field(default=-np.inf, init=False)
    """
    The log of how probable the belief made the used observations at the last
    :meth:`update`, up to a constant all hypotheses share, see
    :attr:`PosteriorCurvature.log_evidence`; minus infinity where that curvature is not
    positive.
    """

    screw_axis_covariance_matrix: npt.NDArray[np.float64] | None = field(
        default=None, init=False
    )
    """
    The covariance of the screw axis entries given the belief and the used observations
    at the last :meth:`update`, shape (6, 6); none before the first and where the
    curvature of :meth:`posterior_curvature` is not positive.
    """

    used_stride: int = field(default=0, init=False)
    """
    The stride of the used observations, :attr:`observation_stride` until the budget
    first doubles it.
    """

    used_observations: PoseObservations | None = field(default=None, init=False)
    """
    The observations the last :meth:`update` fitted, none before the first.
    """

    used_noise: ObservationNoise | None = field(default=None, init=False)
    """
    The noise the last :meth:`update` weighed the errors by: :attr:`noise` with
    :attr:`model_error` added, see :meth:`ModelError.noise_added_to`; none before the
    first.
    """

    def __post_init__(self) -> None:
        """
        Starts with the stride :attr:`observation_stride`.
        """
        self.used_stride = self.observation_stride

    def update(self, *, observations: PoseObservations) -> None:
        """
        Refits the motion to ``observations``, all poses observed so far in order.
        """
        while (
            len(range(0, len(observations.parent_T_child_stack), self.used_stride))
            > self.observation_budget
        ):
            self.used_stride *= 2
            if self.parameters is not None:
                self.parameters = replace(
                    self.parameters, positions=self.parameters.positions[::2]
                )
        used = PoseObservations(
            parent_T_child_stack=observations.parent_T_child_stack[:: self.used_stride]
        )
        if self.parameters is None:
            start = ScrewMotionParameters.from_screw_axis(
                observations=used,
                noise=self.noise,
                screw_axis_entries=self.starting_screw_axis_entries(observations=used),
            )
            errors_for_weight = start
            observations_for_weight = used
        else:
            start = self.parameters.copy_with_appended_positions(observations=used)
            errors_for_weight = self.parameters
            observations_for_weight = PoseObservations(
                parent_T_child_stack=used.parent_T_child_stack[
                    : len(self.parameters.positions)
                ]
            )
        prior_weight = self.error_correlation.thinned(
            stride=self.used_stride
        ).correlation_time(
            errors=errors_for_weight.standardized_errors(
                observations=observations_for_weight, noise=self.noise
            )
        )
        self.used_noise = self.model_error.noise_added_to(
            noise=self.noise,
            noise_correlation_time=prior_weight,
            stride=self.used_stride,
        )
        refinement = ScrewMotionRefinement(
            observations=used,
            noise=self.used_noise,
            loss=self.loss,
            prior=self.prior,
            prior_weight=prior_weight,
        )
        self.parameters = refinement.refine(
            parameters=start, iteration_count=refinement.maximum_iteration_count
        )
        self.used_observations = used
        curvature = self.posterior_curvature(prior_weight=prior_weight)
        self.log_evidence = -np.inf
        self.screw_axis_covariance_matrix = None
        if not curvature.is_positive:
            return
        self.log_evidence = curvature.log_evidence
        self.screw_axis_covariance_matrix = curvature.covariance_matrix[6:, 6:]

    def starting_screw_axis_entries(
        self, *, observations: PoseObservations
    ) -> npt.NDArray[np.float64]:
        """
        :return: The screw axis the first :meth:`update` starts from: the belief's own
            or, if its direction is free, the axis of its kind nearest to the one that
            best explains ``observations`` alone.
        """
        if not self.prior.has_free_direction:
            return self.prior.screw_axis_entries
        best_guess = ScrewMotionParameters.initial_guesses(
            observations=observations, noise=self.noise, count=1
        )[0]
        return self.prior.nearest_axis_of_its_kind(
            screw_axis_entries=best_guess.screw_axis_entries,
            child_point=observations.parent_T_child_stack[0, :3, 3],
        )

    def posterior_curvature(self, *, prior_weight: float) -> PosteriorCurvature:
        """
        :return: The curvature of the observations' loss tempered by ``prior_weight``
            plus the belief's cost, at the fit of the last :meth:`update`.
        """
        fit = self.fit
        covariance = fit.shared_parameter_covariance(
            error_correlation=self.error_correlation
        )
        linearized_errors = covariance.linearized_errors
        prior = self.prior.linearized_residuals(
            screw_axis_entries=fit.screw_axis.to_np(),
            child_point=self.used_observations.parent_T_child_stack[0, :3, 3],
        )
        hessian = linearized_errors.normal_equations.reduced_hessian / prior_weight
        hessian[6:, 6:] += prior.cost_hessian
        unobservable = covariance.unobservable_directions
        observable = np.linalg.svd(np.eye(12) - unobservable @ unobservable.T)[0][
            :, : covariance.observable_parameter_count
        ]
        return PosteriorCurvature(
            observable_directions=observable,
            hessian=observable.T @ hessian @ observable,
            cost=float(np.sum(self.loss.costs(errors=linearized_errors.errors)))
            / prior_weight
            + prior.cost,
            prior_log_normalization=prior.log_normalization,
        )

    @property
    def fit(self) -> ScrewMotionFit:
        """
        The motion of the last :meth:`update` as a fit of the observations it used.

        :raises UnfittedHypothesisError: before the first :meth:`update`.
        """
        if self.parameters is None:
            raise UnfittedHypothesisError(prior=self.prior)
        return ScrewMotionFit.from_parameters(
            observations=self.used_observations,
            noise=self.used_noise,
            parameters=self.parameters,
        )


# %% Competing hypotheses
@dataclass(kw_only=True)
class ScrewMotionHypotheses:
    """
    Competing beliefs about how the child moves, such as the one a semantic digital twin
    holds among alternatives of both kinds, weighed against each other by how probable
    each made the observations.
    """

    hypotheses: list[ScrewMotionHypothesis]
    """
    The beliefs, each with the motion that explains the observations best given it.
    """

    def __post_init__(self) -> None:
        """
        :raises NoHypothesesError: if :attr:`hypotheses` is empty.
        """
        if not self.hypotheses:
            raise NoHypothesesError()

    @classmethod
    def from_favored_belief(
        cls,
        *,
        favored: ArticulationPrior,
        alternatives: list[ArticulationPrior],
        noise: ObservationNoise,
        model_error: ModelError,
        error_correlation: ErrorCorrelation,
        favored_probability: float = 0.35,
    ) -> Self:
        """
        :param favored: The belief held, such as a semantic digital twin's.
        :param favored_probability: How much to trust the favored belief: its
            probability before any observation, the alternatives sharing the rest
            equally. The default was chosen on sets built from the RBO dataset, where
            the favored belief is of the right kind in 80 % of cases by construction.
        :param alternatives: The beliefs it competes with.
        :param noise: The noise the sensor adds to each observation.
        :param model_error: How far the joint strays from any screw motion, the same
            for every hypothesis.
        :param error_correlation: How the errors of consecutive observations are
            correlated, the same for every hypothesis so that their evidence compares.
        :return: One hypothesis per belief, the favored first, with the default stride
            and budget.
        """
        return cls(
            hypotheses=[
                ScrewMotionHypothesis(
                    prior=prior,
                    prior_probability=probability,
                    noise=noise,
                    model_error=model_error,
                    error_correlation=error_correlation,
                )
                for prior, probability in [
                    (favored, favored_probability),
                    *(
                        (alternative, (1 - favored_probability) / len(alternatives))
                        for alternative in alternatives
                    ),
                ]
            ]
        )

    @classmethod
    def from_free_axes(
        cls,
        *,
        noise: ObservationNoise,
        model_error: ModelError,
        error_correlation: ErrorCorrelation,
    ) -> Self:
        """
        :param noise: The noise the sensor adds to each observation.
        :param model_error: How far the joint strays from any screw motion.
        :param error_correlation: How the errors of consecutive observations are
            correlated.
        :return: A hinge and a slide of free direction at even odds, for a part no
            semantic digital twin describes.
        """
        return cls(
            hypotheses=[
                ScrewMotionHypothesis(
                    prior=ArticulationPrior.from_kind(turns=turns),
                    prior_probability=0.5,
                    noise=noise,
                    model_error=model_error,
                    error_correlation=error_correlation,
                )
                for turns in (True, False)
            ]
        )

    def update(self, *, observations: PoseObservations) -> None:
        """
        Refits every hypothesis to ``observations``, all poses observed so far in order.
        """
        for hypothesis in self.hypotheses:
            hypothesis.update(observations=observations)

    @property
    def probabilities(self) -> npt.NDArray[np.float64]:
        """
        The probability of each of :attr:`hypotheses` given the observations of the last
        update: its prior probability times its evidence, normalized.
        """
        log_posteriors = np.array(
            [
                np.log(hypothesis.prior_probability) + hypothesis.log_evidence
                for hypothesis in self.hypotheses
            ]
        )
        return np.exp(log_posteriors - logsumexp(log_posteriors))

    @property
    def most_likely(self) -> ScrewMotionHypothesis:
        """
        The hypothesis of the highest of :attr:`probabilities`.
        """
        return self.hypotheses[int(np.argmax(self.probabilities))]
