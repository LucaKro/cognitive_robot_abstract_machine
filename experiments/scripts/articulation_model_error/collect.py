"""
Unexplained prediction errors with the travel between start and prediction.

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
    HandleSpread,
    HandlePoint,
)
from experiments.articulation_estimation.rbo_dataset import RBODataset, JointKind
from semantic_digital_twin.articulation_estimation.hypotheses import (
    ScrewMotionHypothesis,
)
from semantic_digital_twin.articulation_estimation.observations import (
    PoseObservations,
    ObservationNoise,
)
from semantic_digital_twin.articulation_estimation.uncertainty import (
    KnownErrorCorrelation,
    ModelError,
)
from experiments.articulation_estimation.evaluation import BeliefCondition

SHARED = ModelError(
    standard_deviations=ObservationNoise(
        position_standard_deviation=0.0040, orientation_standard_deviation=0.0141
    ),
    error_correlation=KnownErrorCorrelation(
        correlation_seconds=1.44, observation_rate=100.0
    ),
)


def collect(e: Any) -> list[dict[str, Any]]:
    """
    :return: The unexplained prediction errors of each partial fit of ``e``.
    """
    if e.other_recording_screw_axis_entries is None:
        return []
    ff = e.full_fit
    motion = ff.motion
    stack = motion.observations.parent_T_child_stack
    if motion.joint.kind == JointKind.REVOLUTE:
        moved = ff.positions * np.linalg.norm(ff.screw_axis_entries[:3])
    else:
        moved = np.linalg.norm(stack[:, :3, 3] - stack[0, :3, 3], axis=1)
    handle = HandlePoint.from_motion(
        motion=motion, screw_axis_entries=ff.screw_axis_entries
    )
    handles = stack[:, :3, :3] @ handle.point + stack[:, :3, 3]
    belief = next(
        b for b, _ in e.beliefs() if b.condition == BeliefCondition.OTHER_RECORDING
    )
    h = ScrewMotionHypothesis(
        prior=belief.prior,
        prior_probability=1.0,
        noise=RBODataset.tracker_noise,
        model_error=SHARED,
        error_correlation=KnownErrorCorrelation.motion_capture_at_100_hz(),
    )
    out = []
    for fi, count in enumerate(e.observation_counts):
        h.update(observations=PoseObservations(parent_T_child_stack=stack[:count]))
        if h.screw_axis_covariance_matrix is None:
            continue
        start = count - 1
        s = UnexplainedPredictionErrors.from_screw_axis(
            motion=motion,
            screw_axis_entries=h.fit.screw_axis.to_np(),
            screw_axis_covariance=h.screw_axis_covariance_matrix,
            start=start,
            tracker_noise=RBODataset.tracker_noise,
            tracker_correlation=KnownErrorCorrelation.motion_capture_at_100_hz(),
        )
        idx = np.arange(start, len(stack))[:: HandleSpread.sampling_step]
        out.append(
            dict(
                object=s.object_name,
                kind=str(s.kind),
                fraction=fi,
                lag=s.lag_seconds,
                pos=s.position_variances,
                ori=s.orientation_variances,
                joint_travel=np.abs(moved[idx] - moved[start]),
                handle_travel=np.linalg.norm(handles[idx] - handles[start], axis=1),
                span=float(motion.times[start] - motion.times[0]),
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
    with Pool(3, maxtasksperchild=20) as pool:
        samples = [s for ss in pool.imap_unordered(collect, evaluations) for s in ss]
    pickle.dump(samples, open(sys.argv[2], "wb"))
    print(len(samples), "samples")
