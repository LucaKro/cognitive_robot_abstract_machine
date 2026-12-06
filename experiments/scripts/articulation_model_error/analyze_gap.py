"""
The gap and extrapolation curves of the unexplained variance, per kind, with and without
the folding rule.
"""

from __future__ import annotations

from typing_extensions import Any
import numpy.typing as npt

import pickle
import numpy as np
from scipy.optimize import least_squares

E = np.geomspace(0.1, 5.0, 12)
C = np.sqrt(E[:-1] * E[1:])
G = pickle.load(open("gap.pkl", "rb"))
X = pickle.load(open("../curve/samples.pkl", "rb"))


def binned(ss: list[dict[str, Any]], y: str) -> npt.NDArray[np.float64]:
    """
    :return: The mean lag and value of ``y`` per lag range, shape (2, ranges).
    """
    l = np.concatenate([s["lag"] for s in ss])
    v = np.concatenate([s[y] for s in ss])
    out = np.full((2, len(C)), np.nan)
    for i, (lo, hi) in enumerate(zip(E[:-1], E[1:])):
        m = (l >= lo) & (l < hi)
        if m.sum() >= 5:
            out[:, i] = l[m].mean(), v[m].mean()
    return out


def curve(
    ss: list[dict[str, Any]], y: str, objs: list[str]
) -> list[npt.NDArray[np.float64]]:
    """
    :return: The median over ``objs`` of each object's mean lag and value per range.
    """
    per = np.array([binned([s for s in ss if s["object"] == o], y) for o in objs])
    return np.nanmedian(per[:, 0], 0), np.nanmedian(per[:, 1], 0)


ou = lambda p, L: 2 * p[0] * (1 - np.exp(-L / p[1]))


def fit_ou(L: npt.NDArray[np.float64], v: npt.NDArray[np.float64]) -> list[Any]:
    """
    :return: The variance and decay time of a decaying correlation fit to ``v`` at
        lags ``L``, and the relative rms misfit.
    """
    ok = np.isfinite(v) & (v > 0)
    r = least_squares(
        lambda p: (ou(p, L[ok]) - v[ok]) / v[ok],
        [v[ok].max() / 2, 0.5],
        bounds=(1e-12, np.inf),
        x_scale=[v[ok].max() / 2, 0.5],
    )
    return r.x, np.sqrt(np.mean(r.fun**2))


def show(tag: str, ss: list[dict[str, Any]], y: str, scale: float, unit: str) -> None:
    """
    Prints the curve of ``ss``, its held-out range and its fit.
    """
    objs = sorted({s["object"] for s in ss})
    L, v = curve(ss, y, objs)
    held = np.array([curve(ss, y, [o for o in objs if o != h])[1] for h in objs])
    f = lambda a: " ".join(
        f"{np.sqrt(max(x, 0)) * scale:5.2f}" if np.isfinite(x) else "    -" for x in a
    )
    (s2, th), rms = fit_ou(L, v)
    print(
        f"{tag:34s} {f(v)}  | held lo {f(np.nanmin(held, 0))[:47]}... hi {f(np.nanmax(held, 0))[:47]}..."
    )
    print(
        f"{'':34s} OU: sigma {np.sqrt(s2) * scale:.2f} {unit}, decay {th:.2f} s, rel rms {rms:.2f}; objects {len(objs)}"
    )


print("lag range centres (s): " + " ".join(f"{c:5.2f}" for c in C))
for y, scale, unit in (("pos", 1000, "mm"), ("ori", 1000, "mrad")):
    print(
        f"\n=== {y}: sqrt of median over objects of the unexplained variance [{unit}]"
    )
    for name, S in (("extrapolation", X), ("gap", G)):
        for fold in (True, False):
            base = [s for s in S if fold or s["object"] != "foldingrule"]
            for kind in (None, "REVOLUTE", "PRISMATIC"):
                ss = [s for s in base if kind is None or kind in s["kind"]]
                show(
                    f"{name} {'all' if fold else 'no fold'} {kind or 'pooled'}",
                    ss,
                    y,
                    scale,
                    unit,
                )
            if name == "gap":
                show(
                    f"gap {'all' if fold else 'no fold'} pooled RAW (no axis)",
                    [dict(s, **{y: s[y + "_raw"]}) for s in base],
                    y,
                    scale,
                    unit,
                )
print(
    "\nshare of gap samples' squared error that the axis spread explains (pooled, median over objects):"
)
for y in ("pos", "ori"):
    r = [
        np.sum(np.concatenate([s[y + "_raw"] - s[y] for s in G if s["object"] == o]))
        / np.sum(np.concatenate([s[y + "_raw"] for s in G if s["object"] == o]))
        for o in sorted({s["object"] for s in G})
    ]
    print(f"  {y}: {np.median(r):.2f}")
