"""
Whether the gap measurement recovers a known model error simulated on the RBO motions.
"""

from __future__ import annotations

from typing_extensions import Any
import numpy.typing as npt

import pickle, numpy as np
from scipy.optimize import least_squares

E = np.geomspace(0.1, 5.0, 12)
S = pickle.load(open("gap_sim.pkl", "rb"))
ou = lambda p, L: 2 * p[0] * (1 - np.exp(-L / p[1]))


def curve(ss: list[dict[str, Any]], y: str) -> list[npt.NDArray[np.float64]]:
    """
    :return: The median over objects of the mean lag and value of ``y`` per range.
    """
    objs = sorted({s["object"] for s in ss})
    per = []
    for o in objs:
        l = np.concatenate([s["lag"] for s in ss if s["object"] == o])
        v = np.concatenate([s[y] for s in ss if s["object"] == o])
        per.append(
            [
                [l[m].mean(), v[m].mean()]
                if (m := (l >= a) & (l < b)).sum() >= 5
                else [np.nan, np.nan]
                for a, b in zip(E[:-1], E[1:])
            ]
        )
    per = np.array(per)
    return np.nanmedian(per[:, :, 0], 0), np.nanmedian(per[:, :, 1], 0)


for model, truth in (
    ("#204 0.8 mm", "0.8 mm / 0.25 s; 11 mrad / 0.25 s"),
    ("gap no fold", "2.53 mm / 0.67 s; 10.9 mrad / 1.08 s"),
):
    ss = [s for s in S if s["model"] == model and s["object"] != "foldingrule"]
    print(
        f"\nsimulated {model} (true per-axis OU {truth}), gap measurement, no folding rule:"
    )
    for y, u in (("pos", "mm"), ("ori", "mrad")):
        L, v = curve(ss, y)
        ok = np.isfinite(v) & (v > 0)
        r = least_squares(
            lambda p: (ou(p, L[ok]) - v[ok]) / v[ok],
            [v[ok].max() / 2, 0.5],
            bounds=(1e-12, np.inf),
            x_scale=[v[ok].max() / 2, 0.5],
        )
        print(
            f"  {y}: "
            + " ".join(f"{1000 * np.sqrt(max(x, 0)):5.2f}" for x in v)
            + f"  -> OU {1000 * np.sqrt(r.x[0]):.2f} {u}, {r.x[1]:.2f} s"
        )
