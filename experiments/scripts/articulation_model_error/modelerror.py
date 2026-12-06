"""Item 3: the model error from the residuals of whole-motion fits: per motion the residual variance V and the
long-run variance S (1 s batch means), split as sigma_n^2 tau_n + sigma_m^2 tau_m with tau_m = S / V.
argv: evaluations.pkl"""

from __future__ import annotations

from typing_extensions import Any
import numpy.typing as npt

import pickle, sys
import numpy as np
from experiments.articulation_estimation.rbo_dataset import RBODataset
from experiments.articulation_estimation.evaluation import StillStretch
from semantic_digital_twin.articulation_estimation.fits import ScrewMotionParameters

from multiprocessing import Pool
from semantic_digital_twin.articulation_estimation.fits import ScrewMotionFit

noise = RBODataset.tracker_noise


def residuals(e: Any) -> Any:
    """
    :return: The motion of ``e`` and its whole fit's errors, none below 4 s.
    """
    motion = e.full_fit.motion
    if len(motion.times) * float(np.median(np.diff(motion.times))) < 4:
        return None
    fit = ScrewMotionFit.fit(observations=motion.observations, noise=e.full_fit.noise)
    errors = fit.standardized_errors.reshape(-1, 6) * np.repeat(
        [
            e.full_fit.noise.position_standard_deviation,
            e.full_fit.noise.orientation_standard_deviation,
        ],
        3,
    )
    return motion, errors


evaluations = pickle.load(open(sys.argv[1], "rb"))
with Pool(3) as pool:
    fitted = [x for x in pool.imap_unordered(residuals, evaluations) if x is not None]
rows = []
for motion, errors in fitted:
    dt = float(np.median(np.diff(motion.times)))
    row = dict(
        object=motion.interaction.object_name,
        kind=motion.joint.kind.name,
        seconds=len(errors) * dt,
    )
    for name, part in (("position", errors[:, :3]), ("orientation", errors[:, 3:])):
        V = float(np.mean(part**2))
        tau = (
            StillStretch.correlation_seconds(values=part, seconds_per_observation=dt)
            if len(part) * dt >= 4
            else np.nan
        )
        row[name] = (V, tau)
    rows.append(row)
pickle.dump(rows, open("modelerror.pkl", "wb"))
tn = 0.2
for kinds in (("REVOLUTE",), ("PRISMATIC",), ("REVOLUTE", "PRISMATIC")):
    rs = [r for r in rows if r["kind"] in kinds and not np.isnan(r["position"][1])]
    print(kinds, len(rs), "motions >= 4 s")
    for name, sn in (
        ("position", noise.position_standard_deviation),
        ("orientation", noise.orientation_standard_deviation),
    ):
        V = np.array([r[name][0] for r in rs])
        tau = np.array([r[name][1] for r in rs])
        S = V * tau
        print(
            f"  {name}: rms median {np.sqrt(np.median(V)):.5f}, residual corr median {np.median(tau):.2f} s [p25 {np.percentile(tau, 25):.2f}, p75 {np.percentile(tau, 75):.2f}], "
            f"long-run S median {np.median(S):.3e}, noise part {sn**2 * tn:.3e}, ratio S/noise {np.median(S) / (sn**2 * tn):.1f}"
        )
objects = sorted({r["object"] for r in rows})
for name, sn in (
    ("position", noise.position_standard_deviation),
    ("orientation", noise.orientation_standard_deviation),
):
    held = []
    for o in objects:
        rs = [r for r in rows if r["object"] != o and not np.isnan(r[name][1])]
        held.append(np.median([r[name][0] * r[name][1] for r in rs]))
    print(
        name,
        "leave-one-object-out S median range",
        f"{min(held):.3e} .. {max(held):.3e}",
        len(objects),
        "objects",
    )
