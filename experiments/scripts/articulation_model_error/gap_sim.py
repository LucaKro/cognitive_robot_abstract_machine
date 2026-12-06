"""
Calibrate the gap measurement: run it on simulated motions with a known model error.

argv: evaluations.pkl out.pkl
"""

from __future__ import annotations

from typing_extensions import Any
import numpy.typing as npt

import pickle, sys, zlib
from dataclasses import replace
from multiprocessing import Pool
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, "../gap")
import gap

sys.path.insert(0, ".")
from resid_sim import ar1
from experiments.articulation_estimation.evaluation import JointEvaluation
from experiments.articulation_estimation.rbo_dataset import RBODataset
from semantic_digital_twin.articulation_estimation.fits import ScrewMotionFit
from semantic_digital_twin.articulation_estimation.observations import PoseObservations
from semantic_digital_twin.articulation_estimation.uncertainty import (
    KnownErrorCorrelation,
)

MODELS = {
    "#204 0.8 mm": (0.0008, 0.25, 0.011, 0.25),
    "gap no fold": (0.00253, 0.67, 0.0109, 1.08),
}


def run(e: Any) -> list[dict[str, Any]]:
    """
    :return: The gap samples of the motion of ``e`` simulated with each model error.
    """
    if e.other_recording_screw_axis_entries is None:
        return []
    motion = e.full_fit.motion
    dt = float(np.median(np.diff(motion.times)))
    ideal = ScrewMotionFit.fit(
        observations=motion.observations, noise=e.full_fit.noise
    ).predicted_parent_T_child_stack
    tracker = RBODataset.tracker_noise
    phi_n = float(
        KnownErrorCorrelation.motion_capture_at_100_hz().correlations(
            lags=np.array([1.0])
        )[0]
    )
    rng = np.random.default_rng(
        zlib.crc32(f"{motion.interaction.name}/{motion.joint_index}/gap".encode())
    )
    n = len(ideal)
    out = []
    for name, (sp, tp, so, to) in MODELS.items():
        dp = ar1(rng, n, tracker.position_standard_deviation, phi_n) + ar1(
            rng, n, sp, np.exp(-dt / tp)
        )
        do = ar1(rng, n, tracker.orientation_standard_deviation, phi_n) + ar1(
            rng, n, so, np.exp(-dt / to)
        )
        s = ideal.copy()
        s[:, :3, :3] = Rotation.from_rotvec(do).as_matrix() @ ideal[:, :3, :3]
        s[:, :3, 3] = ideal[:, :3, 3] + dp
        sim = replace(
            e,
            full_fit=replace(
                e.full_fit,
                motion=replace(
                    motion, observations=PoseObservations(parent_T_child_stack=s)
                ),
            ),
        )
        out += [dict(x, model=name) for x in gap.collect(sim)]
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
        rows = [s for ss in pool.imap_unordered(run, evaluations) for s in ss]
    pickle.dump(rows, open(sys.argv[2], "wb"))
    print(len(rows), "samples")
