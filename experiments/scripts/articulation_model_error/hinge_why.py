"""
The unexplained position variance of hinges split by start fraction, gap length and
direction.
"""

from __future__ import annotations

from typing_extensions import Any
import numpy.typing as npt

import pickle, numpy as np

G = pickle.load(open("gap.pkl", "rb"))
X = pickle.load(open("../curve/samples.pkl", "rb"))
E = np.array([0.1, 0.3, 0.6, 1.2, 2.5])


def curve(ss: list[dict[str, Any]], y: str = "pos") -> str:
    """
    :return: The square root of the median over objects per lag range, in mm.
    """
    objs = sorted({s["object"] for s in ss})
    per = []
    for o in objs:
        l = np.concatenate([s["lag"] for s in ss if s["object"] == o])
        v = np.concatenate([s[y] for s in ss if s["object"] == o])
        per.append(
            [
                v[(l >= a) & (l < b)].mean()
                if ((l >= a) & (l < b)).sum() >= 5
                else np.nan
                for a, b in zip(E[:-1], E[1:])
            ]
        )
    return (
        " ".join(f"{1000 * np.sqrt(max(x, 0)):5.2f}" for x in np.nanmedian(per, 0))
        + f"  ({len(objs)} obj)"
    )


H = lambda S: [s for s in S if "REVOLUTE" in s["kind"] and s["object"] != "foldingrule"]
print("hinges without folding rule, position mm, lag ranges", list(zip(E[:-1], E[1:])))
for f in (0, 1, 2):
    print(
        f"  extrapolation from {[10, 25, 50][f]} %:",
        curve([s for s in H(X) if s["fraction"] == f]),
    )
print("  extrapolation all:", curve(H(X)))
G2 = [dict(s) for s in G]
for g in (0.5, 1.0, 2.0, 4.0):
    print(f"  gap ~{g} s:", curve([s for s in H(G2) if abs(s["gap"] - g) < 0.05]))
for side in ("forward", "backward"):
    print(f"  gap {side}:", curve([s for s in H(G2) if s["side"] == side]))
print(
    "  gap raw (no axis spread subtracted):",
    curve([dict(s, pos=s["pos_raw"]) for s in H(G2)]),
)
