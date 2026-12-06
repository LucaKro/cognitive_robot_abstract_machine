"""
Log posterior parts of every hypothesis at 10 % of the excursion.

argv: evaluations.pkl out.pkl
"""

from __future__ import annotations

from typing_extensions import Any
import numpy.typing as npt

import pickle, sys
from multiprocessing import Pool
import numpy as np
from experiments.articulation_estimation.evaluation import JointEvaluation
from experiments.articulation_estimation.rbo_dataset import RBODataset, JointKind
from semantic_digital_twin.articulation_estimation.hypotheses import (
    ScrewMotionHypothesis,
)
from semantic_digital_twin.articulation_estimation.observations import PoseObservations
from semantic_digital_twin.articulation_estimation.uncertainty import (
    KnownErrorCorrelation,
)


class Recording(ScrewMotionHypothesis):
    """
    A hypothesis that keeps the belief's weight of its last update.
    """

    def posterior_curvature(self, *, prior_weight: float) -> Any:
        """
        :meth:`ScrewMotionHypothesis.posterior_curvature`, keeping ``prior_weight``.
        """
        self.last_prior_weight = prior_weight
        return super().posterior_curvature(prior_weight=prior_weight)


def parts(h: Any) -> dict[str, Any] | None:
    """
    :return: The parts of the log posterior of ``h``, none without an evidence.
    """
    if not np.isfinite(h.log_evidence):
        return None
    fit = h.fit
    errors = fit.shared_parameter_covariance(
        error_correlation=h.error_correlation
    ).linearized_errors.errors
    data = float(np.sum(h.loss.costs(errors=errors))) / h.last_prior_weight
    prior = h.prior.linearized_residuals(
        screw_axis_entries=fit.screw_axis.to_np(),
        child_point=h.used_observations.parent_T_child_stack[0, :3, 3],
    )
    belief = -prior.cost + prior.log_normalization
    return dict(
        is_revolute=h.prior.is_revolute,
        log_prior_probability=float(np.log(h.prior_probability)),
        data=-data,
        belief=float(belief),
        volume=float(h.log_evidence + data - belief),
        log_evidence=float(h.log_evidence),
        prior_weight=float(h.last_prior_weight),
    )


def run(e: Any) -> dict[str, Any] | None:
    """
    :return: The parts of every hypothesis of ``e`` at 10 % of the excursion.
    """
    if e.other_recording_screw_axis_entries is None:
        return None
    motion = e.full_fit.motion
    stack = motion.observations.parent_T_child_stack
    excursion = e.full_fit.excursion
    counts = [
        max(
            int(np.argmax(excursion >= f * excursion[-1]) + 1),
            PoseObservations.required_observation_count,
        )
        for f in (0.1, 0.5)
    ]
    alternatives = e.part_bounding_box.alternative_priors
    beliefs = e.beliefs()
    hs = [
        Recording(
            prior=p,
            prior_probability=q,
            noise=RBODataset.tracker_noise,
            model_error=e.model_error,
            error_correlation=KnownErrorCorrelation.motion_capture_at_100_hz(),
        )
        for p, q in [
            *((b.prior, e.favored_probability) for b, _ in beliefs),
            *(
                (p, (1 - e.favored_probability) / len(alternatives))
                for p in alternatives
            ),
        ]
    ]
    for c in [*range(e.update_step, counts[1], e.update_step), counts[1]]:
        for h in hs:
            h.update(observations=PoseObservations(parent_T_child_stack=stack[:c]))
        if c >= counts[0]:
            break
    return dict(
        object=motion.interaction.object_name,
        kind=str(motion.joint.kind),
        is_revolute=motion.joint.kind == JointKind.REVOLUTE,
        favored=[(str(b.condition), o) for b, o in beliefs],
        hypotheses=[parts(h) for h in hs],
    )


if __name__ == "__main__":
    held = pickle.load(open(sys.argv[3], "rb"))["held"]
    evaluations = [
        JointEvaluation(
            full_fit=x.full_fit,
            other_recording_screw_axis_entries=x.other_recording_screw_axis_entries,
            model_error=held[x.full_fit.motion.interaction.object_name],
        )
        for x in pickle.load(open(sys.argv[1], "rb"))
    ]
    with Pool(3, maxtasksperchild=20) as pool:
        out = [r for r in pool.imap_unordered(run, evaluations) if r is not None]
    pickle.dump(out, open(sys.argv[2], "wb"))
    print(len(out), "motions")
