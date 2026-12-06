"""
Unexplained errors inside gaps, as gap.py measures them, with the handle's travel from
the gap's edge.

argv: evaluations.pkl out.pkl
"""

from __future__ import annotations

from typing_extensions import Any
import numpy.typing as npt
import pickle, sys
from dataclasses import replace
from multiprocessing import Pool
import numpy as np
from experiments.articulation_estimation.evaluation import (
    JointEvaluation,
    UnexplainedPredictionErrors,
    BeliefCondition,
    HandlePoint,
    HandleSpread,
)
from experiments.articulation_estimation.rbo_dataset import RBODataset
from semantic_digital_twin.articulation_estimation.hypotheses import (
    ScrewMotionHypothesis,
)
from semantic_digital_twin.articulation_estimation.observations import PoseObservations
from semantic_digital_twin.articulation_estimation.uncertainty import (
    KnownErrorCorrelation,
)

GAPS = (0.5, 1.0, 2.0, 4.0)
CENTRES = (0.3, 0.5, 0.7)
MARGIN = 0.5  # seconds of fitted observations required on each side


def samples(
    motion: Any,
    entries: npt.NDArray[np.float64],
    cov: npt.NDArray[np.float64],
    start: int,
    gap_seconds: float,
    tag: str,
) -> dict[str, Any]:
    """
    :return: The unexplained errors inside the gap predicted from ``start``, with the
        handle's travel from there.
    """
    st = motion.observations.parent_T_child_stack
    point = HandlePoint.from_motion(motion=motion, screw_axis_entries=entries).point
    pts = st[:, :3, :3] @ point + st[:, :3, 3]
    kw = dict(
        motion=motion,
        screw_axis_entries=entries,
        start=start,
        tracker_noise=RBODataset.tracker_noise,
        tracker_correlation=KnownErrorCorrelation.motion_capture_at_100_hz(),
    )
    s = UnexplainedPredictionErrors.from_screw_axis(screw_axis_covariance=cov, **kw)
    raw = UnexplainedPredictionErrors.from_screw_axis(
        screw_axis_covariance=np.zeros((6, 6)), **kw
    )
    m = s.lag_seconds < gap_seconds
    idx = np.arange(start, len(st))[:: HandleSpread.sampling_step][: len(s.lag_seconds)]
    travel = np.linalg.norm(pts[idx] - pts[start], axis=1)
    return dict(
        object=s.object_name,
        kind=str(s.kind),
        gap=gap_seconds,
        side=tag,
        lag=s.lag_seconds[m],
        pos=s.position_variances[m],
        travel=travel[m],
        ori=s.orientation_variances[m],
        pos_raw=raw.position_variances[m],
        ori_raw=raw.orientation_variances[m],
    )


def collect(e: Any) -> list[dict[str, Any]]:
    """
    :return: The gap samples of every gap placed in the motion of ``e``.
    """
    if e.other_recording_screw_axis_entries is None:
        return []
    motion = e.full_fit.motion
    stack = motion.observations.parent_T_child_stack
    t = motion.times
    belief = next(
        b for b, _ in e.beliefs() if b.condition == BeliefCondition.OTHER_RECORDING
    )
    reversed_motion = replace(
        motion,
        times=t[-1] - t[::-1],
        observations=PoseObservations(parent_T_child_stack=stack[::-1].copy()),
    )
    out = []
    for g in GAPS:
        for c in CENTRES:
            lo_t, hi_t = c * t[-1] - g / 2, c * t[-1] + g / 2
            if lo_t < MARGIN or hi_t > t[-1] - MARGIN:
                continue
            a, b = (
                int(np.searchsorted(t, lo_t)),
                int(np.searchsorted(t, hi_t)),
            )  # gap = [a, b)
            h = ScrewMotionHypothesis(
                prior=belief.prior,
                prior_probability=1.0,
                noise=RBODataset.tracker_noise,
                model_error=RBODataset.model_error,
                error_correlation=KnownErrorCorrelation.motion_capture_at_100_hz(),
            )
            h.update(
                observations=PoseObservations(
                    parent_T_child_stack=np.concatenate([stack[:a], stack[b:]])
                )
            )
            if h.screw_axis_covariance_matrix is None:
                continue
            entries = h.fit.screw_axis.to_np()
            cov = h.screw_axis_covariance_matrix
            gap_seconds = t[b] - t[a - 1]
            out.append(samples(motion, entries, cov, a - 1, gap_seconds, "forward"))
            out.append(
                samples(
                    reversed_motion,
                    entries,
                    cov,
                    len(t) - 1 - b,
                    gap_seconds,
                    "backward",
                )
            )
    return out


if __name__ == "__main__":
    evaluations = [
        JointEvaluation(
            full_fit=x.full_fit,
            other_recording_screw_axis_entries=x.other_recording_screw_axis_entries,
        )
        for x in pickle.load(open(sys.argv[1], "rb"))
    ]
    with Pool(2, maxtasksperchild=10) as pool:
        result = [s for ss in pool.imap_unordered(collect, evaluations) for s in ss]
    pickle.dump(result, open(sys.argv[2], "wb"))
    print(len(result), "samples")
