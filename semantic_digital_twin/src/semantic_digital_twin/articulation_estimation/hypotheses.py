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
from semantic_digital_twin.articulation_estimation.uncertainty import ErrorCorrelation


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
    The noise the observations carry.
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
    :meth:`update`, up to a constant all hypotheses share; see :meth:`laplace_log_evidence`.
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
                screw_axis_entries=self.prior.screw_axis_entries,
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
        refinement = ScrewMotionRefinement(
            observations=used,
            noise=self.noise,
            loss=self.loss,
            prior=self.prior,
            prior_weight=prior_weight,
        )
        self.parameters = refinement.refine(
            parameters=start, iteration_count=refinement.maximum_iteration_count
        )
        self.used_observations = used
        self.log_evidence = self.laplace_log_evidence(prior_weight=prior_weight)

    def laplace_log_evidence(self, *, prior_weight: float) -> float:
        r"""
        The Laplace approximation of the log evidence with the positions profiled out,

        the observations' loss :math:`L_d` tempered by the ``prior_weight`` :math:`w`:
        :math:`-(L_d / w + L_p) - \frac{1}{2} \log\det(H_d / w + H_p) +
        \frac{1}{2} \log\det(J_p^T J_p)`, over the shared numbers that change a prediction.

        :return: The log evidence, or minus infinity where the curvature is not positive
            and the approximation does not hold.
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
        sign, log_determinant = np.linalg.slogdet(observable.T @ hessian @ observable)
        if sign <= 0:
            return -np.inf
        return (
            -(
                float(np.sum(self.loss.costs(errors=linearized_errors.errors)))
                / prior_weight
                + prior.cost
            )
            - 0.5 * log_determinant
            + prior.log_normalization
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
            noise=self.noise,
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
        favored_probability: float,
        alternatives: list[ArticulationPrior],
        noise: ObservationNoise,
        error_correlation: ErrorCorrelation,
    ) -> Self:
        """
        :param favored: The belief held, such as a semantic digital twin's.
        :param favored_probability: Its probability before any observation; the
            alternatives share the rest equally.
        :param alternatives: The beliefs it competes with.
        :param noise: The noise the observations carry.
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
