"""
Whole-motion fit residuals of simulated model errors against the real ones, measured as
the 0.8 mm was.
"""

from __future__ import annotations

from typing_extensions import Any
import numpy.typing as npt

import pickle, numpy as np

R = pickle.load(open("resid.pkl", "rb"))
sn = {"position": 0.00053, "orientation": 0.0067}
tn = 0.2
tm = 0.5


def stats(get: Any, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """
    :return: Per part, the median residual rms per axis and in 3D, the correlation
        time and the model error derived as the 0.8 mm was.
    """
    out = {}
    for n in ("position", "orientation"):
        V = np.array([get(r)[n][0] for r in rows])
        tau = np.array([get(r)[n][1] for r in rows])
        N = np.array([get(r)[n][2] for r in rows])
        S = np.median(V * tau)
        out[n] = (
            np.sqrt(np.median(V)),
            np.sqrt(np.median(N)),
            np.median(tau),
            np.sqrt(max(S - sn[n] ** 2 * tn, 0) / tm),
        )
    return out


names = [
    "real",
    "tracker only",
    "#204 0.8 mm",
    "gap all",
    "gap no fold",
    "extrapolation curve",
]
for subset, rows in (
    ("all objects", R),
    ("no folding rule", [r for r in R if r["object"] != "foldingrule"]),
):
    print(
        f"\n{subset} ({len(rows)} motions): residual rms per axis | 3D norm | corr s | derived model error per axis (as 0.8 mm was)"
    )
    for m in names:
        for d in (0,) if m == "real" else (0, 1):
            st = stats(lambda r: r[m] if m == "real" else r[m][d], rows)
            p, o = st["position"], st["orientation"]
            print(
                f"  {m:22s}{'' if m == 'real' else f' draw {d}'}  pos {1000 * p[0]:5.2f} | {1000 * p[1]:5.2f} mm, {p[2]:.2f} s, -> {1000 * p[3]:5.2f} mm   ori {1000 * o[0]:5.1f} | {1000 * o[1]:5.1f} mrad, {o[2]:.2f} s, -> {1000 * o[3]:5.1f} mrad"
            )
    for m, (sp, so) in (
        ("gap all", (2.93, 11.3)),
        ("gap no fold", (2.53, 10.9)),
        ("extrapolation curve", (3.96, 11.9)),
    ):
        st = stats(lambda r: r[m][0], rows)
        print(
            f"  ratio residual rms / true model error per axis, {m}: pos {1000 * st['position'][0] / sp:.2f}, ori {1000 * st['orientation'][0] / so:.2f}"
        )
