"""
Gap error by handle travel from the gap's edge instead of time, and travel against time
at fixed lag.
"""

from __future__ import annotations

from typing_extensions import Any
import numpy.typing as npt
import pickle, numpy as np

G = [
    s for s in pickle.load(open("gap_travel.pkl", "rb")) if s["object"] != "foldingrule"
]
TE = np.geomspace(0.005, 0.3, 9)
LE = np.array([0.1, 0.3, 0.6, 1.2, 2.5])


def curve(ss: list[dict[str, Any]], x: str, edges: npt.NDArray[np.float64]) -> str:
    """
    :return: The square root of the median over objects of the mean position variance
        per range of ``x``, in mm.
    """
    per = []
    for o in sorted({s["object"] for s in ss}):
        xs = np.concatenate([s[x] for s in ss if s["object"] == o])
        v = np.concatenate([s["pos"] for s in ss if s["object"] == o])
        per.append(
            [
                v[m].mean() if (m := (xs >= a) & (xs < b)).sum() >= 5 else np.nan
                for a, b in zip(edges[:-1], edges[1:])
            ]
        )
    return " ".join(
        f"{1000 * np.sqrt(max(x, 0)):5.2f}" if np.isfinite(x) else "    -"
        for x in np.nanmedian(per, 0)
    )


print(
    "travel bins (cm): "
    + " ".join(f"{100 * np.sqrt(a * b):5.1f}" for a, b in zip(TE[:-1], TE[1:]))
)
for k in ("REVOLUTE", "PRISMATIC", ""):
    ss = [s for s in G if k in s["kind"]]
    print(f"  {k or 'pooled':9s} by travel, position mm: {curve(ss, 'travel', TE)}")
    print(f"  {k or 'pooled':9s} by lag {list(LE)}: {curve(ss, 'lag', LE)}")
print(
    "\nat fixed lag, mean position variance of the fastest third over the slowest third by travel (median over objects):"
)
for k in ("REVOLUTE", "PRISMATIC"):
    row = []
    for a, b in zip(LE[:-1], LE[1:]):
        r = []
        for o in sorted({s["object"] for s in G if k in s["kind"]}):
            ss = [s for s in G if s["object"] == o]
            l = np.concatenate([s["lag"] for s in ss])
            t = np.concatenate([s["travel"] for s in ss])
            v = np.concatenate([s["pos"] for s in ss])
            m = (l >= a) & (l < b)
            if m.sum() < 15:
                continue
            q1, q2 = np.quantile(t[m], [1 / 3, 2 / 3])
            slow = v[m][t[m] <= q1].mean()
            fast = v[m][t[m] >= q2].mean()
            if slow > 0:
                r.append(fast / slow)
        row.append(
            f"{a}-{b} s: {np.median(r):.2f} (n{len(r)})" if r else f"{a}-{b} s: -"
        )
    print(f"  {k}: " + "; ".join(row))
