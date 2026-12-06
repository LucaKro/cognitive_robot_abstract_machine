"""
Sets of the next run: the main table, the prior by kind (item 1), calibration (item 4)
and the favored odds chosen with objects held out.

argv: results.json
"""

from __future__ import annotations

from typing_extensions import Any
import numpy.typing as npt

import json, sys
import numpy as np
from scipy.special import logsumexp

results = json.load(open(sys.argv[1]))
FRACTIONS = (0.1, 0.25, 0.5)
name = lambda v: v["name"] if isinstance(v, dict) and "name" in v else v
items = lambda v: v["__items__"] if isinstance(v, dict) and "__items__" in v else v
cell = lambda v: f"{100 * np.median(v):.2f} [{100 * np.percentile(v, 90):.1f}]"
key = lambda e: (
    name(e.get("favored_condition", e.get("condition"))),
    round(e["off_angle"], 4),
)
partial = lambda r, f: next(
    p for p in items(r["partial_fits"]) if abs(p["excursion_fraction"] - f) < 1e-9
)
at = lambda xs, f: next(x for x in items(xs) if abs(x["excursion_fraction"] - f) < 1e-9)
sets = lambda r: items(r["competing_beliefs"]["hypothesis_sets"])
revolute = lambda r: name(r["kind"]) == "REVOLUTE"
withsets = [r for r in results if sets(r)]


def members(r: dict[str, Any], s: dict[str, Any], f: float) -> list[dict[str, Any]]:
    """
    Favored outcome + alternatives' outcomes at f.
    """
    return [
        at(s["shares"], f)["favored"],
        *items(at(r["competing_beliefs"]["alternative_outcomes"], f)["outcomes"]),
    ]


def weigh(
    ms: list[dict[str, Any]], favored_probability: float, by_kind: bool
) -> npt.NDArray[np.float64]:
    """
    :return: The probabilities of the set's members under the given prior.
    """
    alt = ms[1:]
    if by_kind:
        nh = sum(m["is_revolute"] for m in alt)
        ns = len(alt) - nh
        priors = [favored_probability] + [
            (1 - favored_probability) / 2 / (nh if m["is_revolute"] else ns)
            for m in alt
        ]
    else:
        priors = [favored_probability] + [(1 - favored_probability) / len(alt)] * len(
            alt
        )
    lp = np.array([np.log(p) + m["log_evidence"] for p, m in zip(priors, ms)])
    return np.exp(lp - logsumexp(lp))


def outcome(
    r: dict[str, Any],
    s: dict[str, Any],
    f: float,
    favored_probability: float = 0.5,
    by_kind: bool = False,
) -> dict[str, Any]:
    """
    :return: The chosen member's error and kind, and the probabilities of the right
        kind and of the favored belief.
    """
    ms = members(r, s, f)
    p = weigh(ms, favored_probability, by_kind)
    chosen = ms[int(np.argmax(p))]
    p_right = sum(q for q, m in zip(p, ms) if m["is_revolute"] == revolute(r))
    return dict(
        error=chosen["prediction_errors"]["median_meters"],
        right=chosen["is_revolute"] == revolute(r),
        p_right=p_right,
        p_favored=p[0],
    )


print("=== main table: median [p90] cm at 10/25/50 %; right kind %; favored p")
for kind in ("REVOLUTE", "PRISMATIC"):
    rs = [r for r in withsets if name(r["kind"]) == kind]
    print(f"{kind}: {len(rs)} motions")
    print(
        "  none:  "
        + " | ".join(
            cell(
                [
                    partial(r, f)["tracker_noise_prediction_errors"]["median_meters"]
                    for r in rs
                ]
            )
            for f in FRACTIONS
        )
    )
    for k in [key(s) for s in sets(rs[0])]:
        alone = [
            cell(
                [
                    b["prediction_errors"]["median_meters"]
                    for r in rs
                    for b in items(partial(r, f)["belief_fits"])
                    if key(b) == k
                ]
            )
            for f in FRACTIONS
        ]
        o = [
            [outcome(r, s, f) for r in rs for s in sets(r) if key(s) == k]
            for f in FRACTIONS
        ]
        print(f"  {k[0]} {np.degrees(k[1]):.0f}: alone " + " | ".join(alone))
        print(
            "      set   "
            + " | ".join(cell([x["error"] for x in xs]) for xs in o)
            + "  right "
            + " / ".join(f"{100 * np.mean([x['right'] for x in xs]):.0f}" for xs in o)
            + "  fav p "
            + " / ".join(f"{np.median([x['p_favored'] for x in xs]):.2f}" for xs in o)
        )

print(
    "\n=== item 1: prior by kind (right-kind % equal / by kind) at 10/25/50 %, per favored condition"
)
for kind in ("REVOLUTE", "PRISMATIC"):
    rs = [r for r in withsets if name(r["kind"]) == kind]
    for k in [key(s) for s in sets(rs[0])]:
        row = []
        for f in FRACTIONS:
            eq = np.mean(
                [outcome(r, s, f)["right"] for r in rs for s in sets(r) if key(s) == k]
            )
            bk = np.mean(
                [
                    outcome(r, s, f, by_kind=True)["right"]
                    for r in rs
                    for s in sets(r)
                    if key(s) == k
                ]
            )
            ebk = np.median(
                [
                    outcome(r, s, f, by_kind=True)["error"]
                    for r in rs
                    for s in sets(r)
                    if key(s) == k
                ]
            )
            row.append(f"{100 * eq:.0f} -> {100 * bk:.0f} ({100 * ebk:.2f} cm)")
        print(f"  {kind[:5]} {k[0]} {np.degrees(k[1]):.0f}: " + " | ".join(row))

print(
    "\n=== item 4: calibration of P(right kind): Brier score and reliability, all sets"
)
bins = np.array([0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0001])
for kind in ("REVOLUTE", "PRISMATIC", None):
    rs = [r for r in withsets if kind is None or name(r["kind"]) == kind]
    for f in FRACTIONS:
        o = [outcome(r, s, f) for r in rs for s in sets(r)]
        p = np.array([x["p_right"] for x in o])
        y = np.ones_like(p)
        # P(right kind) is about the truth: the event is "the joint is of the right kind" = 1 by construction, so
        # calibration is P(true kind) against frequency the true kind is ... use the chosen kind's probability instead:
        pc = np.array([x["p_right"] if x["right"] else 1 - x["p_right"] for x in o])
        yc = np.array([x["right"] for x in o], float)
        brier = np.mean((p - 1) ** 2)
        rel = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (pc >= lo) & (pc < hi)
            if m.sum():
                rel.append(
                    f"[{lo:.1f},{min(hi, 1):.1f}) n{m.sum()} said {pc[m].mean():.2f} was {yc[m].mean():.2f}"
                )
        print(
            f"  {kind or 'ALL'} {int(f * 100)} %: Brier of P(true kind) {brier:.3f}; reliability of the chosen kind's probability: "
            + "; ".join(rel)
        )

print(
    "\n=== item 4: coverage of the set's handle spread (share within 68 % / 95 % regions), mean over sets"
)
for kind in ("REVOLUTE", "PRISMATIC"):
    rs = [r for r in withsets if name(r["kind"]) == kind]
    for f in FRACTIONS:
        c = [at(s["shares"], f)["spread_coverage"] for r in rs for s in sets(r)]
        print(
            f"  {kind[:5]} {int(f * 100)} %: inner {np.mean([x['inner_share'] for x in c]):.2f}  outer {np.mean([x['outer_share'] for x in c]):.2f}"
        )

print(
    "\n=== favored odds chosen with objects held out (grid, by median handle error over all sets and fractions)"
)
grid = [0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9]
objects = sorted({r["object_name"] for r in withsets})


def score(rs: list[dict[str, Any]], q: float) -> float:
    """
    :return: The mean handle error over ``rs`` at favored odds ``q``.
    """
    return np.mean(
        [outcome(r, s, f, q)["error"] for r in rs for s in sets(r) for f in FRACTIONS]
    )


chosen = {}
for o in objects:
    train = [r for r in withsets if r["object_name"] != o]
    chosen[o] = min(grid, key=lambda q: score(train, q))
print("  chosen per held-out object:", chosen)
for kind in ("REVOLUTE", "PRISMATIC"):
    rs = [r for r in withsets if name(r["kind"]) == kind]
    for f in FRACTIONS:
        held = [outcome(r, s, f, chosen[r["object_name"]]) for r in rs for s in sets(r)]
        half = [outcome(r, s, f, 0.5) for r in rs for s in sets(r)]
        print(
            f"  {kind[:5]} {int(f * 100)} %: mean error held-out odds {100 * np.mean([x['error'] for x in held]):.2f} cm vs 0.5 {100 * np.mean([x['error'] for x in half]):.2f}; right {100 * np.mean([x['right'] for x in held]):.0f} vs {100 * np.mean([x['right'] for x in half]):.0f} %"
        )

seconds = np.array(
    [t for r in withsets for s in sets(r) for t in items(s["update_seconds"])]
)
print(
    f"\nupdate of a set of 16: median {1000 * np.median(seconds):.1f} ms, p90 {1000 * np.percentile(seconds, 90):.1f}, p99 {1000 * np.percentile(seconds, 99):.1f}, max {1000 * seconds.max():.0f} ms, over 100 ms {100 * np.mean(seconds > 0.1):.2f} %"
)
