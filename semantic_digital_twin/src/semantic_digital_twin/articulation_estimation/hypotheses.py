"""
Competing beliefs about how a child moves, each refit to the poses observed so far
whenever new ones arrive, so that a robot can act on the one that explains them best
while the motion goes on.
"""

from __future__ import annotations

# %% Imports
from dataclasses import dataclass, field, replace

import numpy as np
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
from semantic_digital_twin.articulation_estimation.priors import (
    ArticulationPrior,
    PriorWeight,
)
from semantic_digital_twin.articulation_estimation.refinement import (
    ScrewMotionRefinement,
    SoftL1Loss,
)


# %% One hypothesis
@dataclass(kw_only=True)
class ScrewMotionHypothesis:
    """
    A belief about how the child moves, and the motion that explains the observations so
    far best given it: the observations' robust loss plus the belief's cost, weighted by
    :attr:`prior_weight`.

    Each :meth:`update` starts from the previous motion, so that it takes a few steps.
    """

    prior: ArticulationPrior
    """
    The belief.
    """

    noise: ObservationNoise
    """
    The noise the observations carry.
    """

    prior_weight: PriorWeight
    """
    How much the belief counts against the observations.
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

    cost: float = field(default=np.inf, init=False)
    """
    Its summed loss, the belief's weighted cost included; infinite before the first
    :meth:`update`.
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
        refinement = ScrewMotionRefinement(
            observations=used,
            noise=self.noise,
            loss=self.loss,
            prior=self.prior,
            prior_weight=self.prior_weight.weight(
                standardized_errors=errors_for_weight.standardized_errors(
                    observations=observations_for_weight, noise=self.noise
                )
            ),
        )
        self.parameters = refinement.refine(
            parameters=start, iteration_count=refinement.maximum_iteration_count
        )
        self.cost = refinement.summed_loss(parameters=self.parameters)
        self.used_observations = used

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
    holds, stated with a small spread, among alternatives of both kinds with a larger
    one.

    The most likely is the one whose motion has the lowest summed cost.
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
    def from_priors(
        cls,
        *,
        priors: list[ArticulationPrior],
        noise: ObservationNoise,
        prior_weight: PriorWeight,
    ) -> Self:
        """
        :param priors: The beliefs.
        :param noise: The noise the observations carry.
        :param prior_weight: How much each belief counts against the observations.
        :return: One hypothesis per belief, with the default stride and budget.
        """
        return cls(
            hypotheses=[
                ScrewMotionHypothesis(
                    prior=prior, noise=noise, prior_weight=prior_weight
                )
                for prior in priors
            ]
        )

    def update(self, *, observations: PoseObservations) -> None:
        """
        Refits every hypothesis to ``observations``, all poses observed so far in order.
        """
        for hypothesis in self.hypotheses:
            hypothesis.update(observations=observations)

    @property
    def most_likely(self) -> ScrewMotionHypothesis:
        """
        The hypothesis whose motion has the lowest summed cost at the last update.
        """
        return min(self.hypotheses, key=lambda hypothesis: hypothesis.cost)
