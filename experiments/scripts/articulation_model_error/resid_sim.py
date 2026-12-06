"""
Push candidate model errors through the whole-motion fit's residuals: simulate them
(plus the tracker's noise) on each fitted motion >= 4 s, refit, measure as
next/modelerror.py does.

argv: evaluations.pkl out.pkl
"""

from __future__ import annotations

from typing_extensions import Any
import numpy.typing as npt

import pickle, sys, zlib
from multiprocessing import Pool
import numpy as np
from scipy.spatial.transform import Rotation
from experiments.articulation_estimation.rbo_dataset import RBODataset
from experiments.articulation_estimation.evaluation import StillStretch
from semantic_digital_twin.articulation_estimation.fits import ScrewMotionFit
from semantic_digital_twin.articulation_estimation.observations import PoseObservations
from semantic_digital_twin.articulation_estimation.uncertainty import (
    KnownErrorCorrelation,
)

# name: (position sd per axis, position decay s, orientation sd per axis, orientation decay s)
MODELS = {
    "tracker only": (0, 1, 0, 1),
    "gap all": (0.00293, 0.83, 0.0113, 0.89),
    "gap no fold": (0.00253, 0.67, 0.0109, 1.08),
    "extrapolation curve": (0.00396, 0.63, 0.0119, 0.63),
    "#204 0.8 mm": (0.0008, 0.25, 0.011, 0.25),
}
DRAWS = 2


def ar1(
    rng: np.random.Generator, n: int, sd: float, phi: float
) -> npt.NDArray[np.float64]:
    """
    :return: ``n`` stationary first-order autoregressive draws per axis, shape (n, 3).
    """
    x = np.empty((n, 3))
    x[0] = rng.normal(0, sd, 3)
    w = sd * np.sqrt(1 - phi**2)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + rng.normal(0, w, 3)
    return x


def measure(motion: Any, stack: npt.NDArray[np.float64], noise: Any) -> dict[str, Any]:
    """
    :return: The whole fit's residual variance, correlation time and 3D variance per part.
    """
    fit = ScrewMotionFit.fit(
        observations=PoseObservations(parent_T_child_stack=stack), noise=noise
    )
    e = fit.standardized_errors.reshape(-1, 6) * np.repeat(
        [noise.position_standard_deviation, noise.orientation_standard_deviation], 3
    )
    dt = float(np.median(np.diff(motion.times)))
    out = {}
    for name, part in (("position", e[:, :3]), ("orientation", e[:, 3:])):
        V = float(np.mean(part**2))
        tau = StillStretch.correlation_seconds(values=part, seconds_per_observation=dt)
        out[name] = (V, tau, float(np.mean(np.sum(part**2, axis=1))))
    return out


def run(e: Any) -> dict[str, Any] | None:
    """
    :return: The real and each simulated model error's residual measures, none below 4 s.
    """
    motion = e.full_fit.motion
    dt = float(np.median(np.diff(motion.times)))
    if len(motion.times) * dt < 4:
        return None
    noise = e.full_fit.noise
    ideal = ScrewMotionFit.fit(
        observations=motion.observations, noise=noise
    ).predicted_parent_T_child_stack
    tracker = RBODataset.tracker_noise
    tc = KnownErrorCorrelation.motion_capture_at_100_hz()
    phi_n = float(tc.correlations(lags=np.array([1.0]))[0])
    rng = np.random.default_rng(
        zlib.crc32(f"{motion.interaction.name}/{motion.joint_index}".encode())
    )
    n = len(ideal)
    row = dict(
        object=motion.interaction.object_name,
        kind=motion.joint.kind.name,
        real=measure(motion, motion.observations.parent_T_child_stack, noise),
    )
    for name, (sp, tp, so, to) in MODELS.items():
        row[name] = []
        for _ in range(DRAWS):
            dp = ar1(rng, n, tracker.position_standard_deviation, phi_n) + (
                ar1(rng, n, sp, np.exp(-dt / tp)) if sp else 0
            )
            do = ar1(rng, n, tracker.orientation_standard_deviation, phi_n) + (
                ar1(rng, n, so, np.exp(-dt / to)) if so else 0
            )
            s = ideal.copy()
            s[:, :3, :3] = Rotation.from_rotvec(do).as_matrix() @ ideal[:, :3, :3]
            s[:, :3, 3] = ideal[:, :3, 3] + dp
            row[name].append(measure(motion, s, noise))
    return row


if __name__ == "__main__":
    evaluations = pickle.load(open(sys.argv[1], "rb"))
    with Pool(3, maxtasksperchild=20) as pool:
        rows = [r for r in pool.imap_unordered(run, evaluations) if r is not None]
    pickle.dump(rows, open(sys.argv[2], "wb"))
    print(len(rows), "motions")
