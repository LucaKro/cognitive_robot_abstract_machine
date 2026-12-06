"""
Smooth structure of whole-fit residuals over the joint value: the share of each motion's
residual variance a cubic in the joint value explains, real against simulated (tracker +
debiased model error).

argv: evaluations.pkl out.pkl
"""

from __future__ import annotations

from typing_extensions import Any
import numpy.typing as npt
import pickle, sys, zlib
from multiprocessing import Pool
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, ".")
from resid_sim import ar1
from experiments.articulation_estimation.rbo_dataset import RBODataset
from semantic_digital_twin.articulation_estimation.fits import ScrewMotionFit
from semantic_digital_twin.articulation_estimation.observations import PoseObservations
from semantic_digital_twin.articulation_estimation.uncertainty import (
    KnownErrorCorrelation,
)

DEGREE = 3


def share(stack: npt.NDArray[np.float64], noise: Any) -> dict[str, float]:
    """
    :return: Per part, the share of the whole fit's residual variance a cubic in the
        joint value explains.
    """
    fit = ScrewMotionFit.fit(
        observations=PoseObservations(parent_T_child_stack=stack), noise=noise
    )
    e = fit.standardized_errors.reshape(-1, 6)
    q = fit.positions
    x = (q - q.min()) / max(np.ptp(q), 1e-12) * 2 - 1
    basis = np.vander(x, DEGREE + 1)
    out = {}
    for name, part in (("position", e[:, :3]), ("orientation", e[:, 3:])):
        coef, *_ = np.linalg.lstsq(basis, part, rcond=None)
        out[name] = float(np.sum((basis @ coef) ** 2) / np.sum(part**2))
    return out


def run(e: Any) -> dict[str, Any] | None:
    """
    :return: The shares of the recorded motion of ``e`` and of two simulated ones, none
        below 4 s.
    """
    motion = e.full_fit.motion
    dt = float(np.median(np.diff(motion.times)))
    if len(motion.times) * dt < 4:
        return None
    noise = e.full_fit.noise
    stack = motion.observations.parent_T_child_stack
    ideal = ScrewMotionFit.fit(
        observations=motion.observations, noise=noise
    ).predicted_parent_T_child_stack
    tc = KnownErrorCorrelation.motion_capture_at_100_hz()
    tau = tc.correlation_seconds * tc.observation_rate
    phi_n = (tau - 1) / (tau + 1)
    tr = RBODataset.tracker_noise
    rng = np.random.default_rng(
        zlib.crc32(f"{motion.interaction.name}/{motion.joint_index}/smooth".encode())
    )
    n = len(ideal)
    sims = []
    for _ in range(2):
        dp = ar1(rng, n, tr.position_standard_deviation, phi_n) + ar1(
            rng, n, 0.00105, np.exp(-dt / 0.7)
        )
        do = ar1(rng, n, tr.orientation_standard_deviation, phi_n) + ar1(
            rng, n, 0.014, np.exp(-dt / 0.75)
        )
        s = ideal.copy()
        s[:, :3, :3] = Rotation.from_rotvec(do).as_matrix() @ ideal[:, :3, :3]
        s[:, :3, 3] = ideal[:, :3, 3] + dp
        sims.append(share(s, noise))
    return dict(
        object=motion.interaction.object_name,
        kind=motion.joint.kind.name,
        real=share(stack, noise),
        sim=sims,
    )


if __name__ == "__main__":
    evaluations = pickle.load(open(sys.argv[1], "rb"))
    with Pool(3, maxtasksperchild=20) as pool:
        rows = [r for r in pool.imap_unordered(run, evaluations) if r is not None]
    pickle.dump(rows, open(sys.argv[2], "wb"))
    print(len(rows), "motions")
    for kind in ("REVOLUTE", "PRISMATIC", None):
        rs = [r for r in rows if kind is None or r["kind"] == kind]
        for n in ("position", "orientation"):
            real = np.array([r["real"][n] for r in rs])
            sim = np.array([s[n] for r in rs for s in r["sim"]])
            print(
                f"{kind or 'ALL'} {n}: share a cubic in the joint value explains, real median {np.median(real):.2f} [p75 {np.percentile(real, 75):.2f}], simulated {np.median(sim):.2f} [p75 {np.percentile(sim, 75):.2f}]; n {len(rs)}"
            )
