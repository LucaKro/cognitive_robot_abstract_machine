"""
Brier and >=90 % reliability with the set's prior as run, and with the favored kind's
mass set to how often the favored belief's kind is right on the other objects (within
each kind the odds stay as run).

argv: results.json ...
"""

from __future__ import annotations

from typing_extensions import Any
import numpy.typing as npt
import json, sys
import numpy as np
from scipy.special import logsumexp

src = open("next/summarize.py").read().split('print("=== main table')[0]
for path in sys.argv[1:]:
    g = {"__name__": "x"}
    sys.argv = ["", path]
    exec(src, g)
    W = g["withsets"]
    objs = sorted({r["object_name"] for r in W})
    right_rate = {
        o: np.mean(
            [
                g["at"](s["shares"], 0.1)["favored"]["is_revolute"] == g["revolute"](r)
                for r in W
                if r["object_name"] != o
                for s in g["sets"](r)
            ]
        )
        for o in objs
    }

    def probs(ms: list[dict[str, Any]], f: float | None) -> npt.NDArray[np.float64]:
        """
        :return: The members' probabilities, with the favored kind's share ``f`` if given.
        """
        n = len(ms) - 1
        prior = np.array([0.5] + [0.5 / n] * n)
        same = np.array([m["is_revolute"] == ms[0]["is_revolute"] for m in ms])
        if f is not None:
            prior = np.where(
                same,
                prior * f / prior[same].sum(),
                prior * (1 - f) / prior[~same].sum(),
            )
        lp = np.log(prior) + np.array([m["log_evidence"] for m in ms])
        return np.exp(lp - logsumexp(lp))

    print(
        f"\n{path}  (favored kind right on the other objects: {min(right_rate.values()):.3f}..{max(right_rate.values()):.3f})"
    )
    for tag, held in (
        ("prior as run (favored kind 0.90 hinge / 0.60 slide)", False),
        ("favored kind mass from held-out rate", True),
    ):
        print(f"  {tag}")
        for kind in ("PRISMATIC", "REVOLUTE", None):
            rs = [r for r in W if kind is None or g["name"](r["kind"]) == kind]
            cells = []
            for f in (0.1, 0.25, 0.5):
                pr, conf, ok = [], [], []
                for r in rs:
                    for s in g["sets"](r):
                        ms = g["members"](r, s, f)
                        p = probs(ms, right_rate[r["object_name"]] if held else None)
                        truth = np.array(
                            [m["is_revolute"] == g["revolute"](r) for m in ms]
                        )
                        p_right = p[truth].sum()
                        chosen_right = ms[int(np.argmax(p))]["is_revolute"] == g[
                            "revolute"
                        ](r)
                        pr.append(p_right)
                        ok.append(chosen_right)
                        conf.append(p_right if chosen_right else 1 - p_right)
                pr, conf, ok = map(np.array, (pr, conf, ok))
                m = conf >= 0.9
                cells.append(
                    f"Brier {np.mean((pr - 1) ** 2):.3f}, >=90 %: {ok[m].sum()}/{m.sum()} = {100 * ok[m].mean():.0f} %, right {100 * ok.mean():.0f} %"
                )
            print(f"    {kind or 'ALL':9s} " + " | ".join(cells))
