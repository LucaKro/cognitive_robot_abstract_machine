"""
The log posterior parts of the chosen hypothesis against the best hypothesis of the
other kind.
"""

from __future__ import annotations

from typing_extensions import Any
import numpy.typing as npt

from collections import Counter
import pickle
import numpy as np
from scipy.special import logsumexp

M = pickle.load(open("split.pkl", "rb"))
PARTS = ("log_prior_probability", "belief", "data", "volume")
rows = []
for m in M:
    hs = m["hypotheses"]
    nf = len(m["favored"])
    for i, (cond, off) in enumerate(m["favored"]):
        members = [hs[i], *hs[nf:]]
        ok = [h for h in members if h is not None]
        lp = np.array([sum(h[p] for p in PARTS) for h in ok])
        prob = np.exp(lp - logsumexp(lp))
        chosen = ok[int(np.argmax(lp))]
        right = chosen["is_revolute"] == m["is_revolute"]
        p_chosen_kind = prob[
            [h["is_revolute"] == chosen["is_revolute"] for h in ok]
        ].sum()
        rival_kind = [
            k for k, h in enumerate(ok) if h["is_revolute"] != chosen["is_revolute"]
        ]
        rival = ok[max(rival_kind, key=lambda k: lp[k])] if rival_kind else None
        rows.append(
            dict(
                object=m["object"],
                kind=m["kind"],
                cond=cond,
                off=off,
                right=right,
                p=p_chosen_kind,
                delta={p: chosen[p] - rival[p] for p in PARTS} if rival else None,
                favored_wrong_kind=hs[i] is not None
                and hs[i]["is_revolute"] != m["is_revolute"],
            )
        )
pris = [r for r in rows if "PRISMATIC" in r["kind"]]


def report(tag: str, rs: list[dict[str, Any]]) -> None:
    """
    Prints the parts of the chosen minus the best other-kind hypothesis for ``rs``.
    """
    print(
        f"\n{tag}: n {len(rs)}, right kind {100 * np.mean([r['right'] for r in rs]):.0f} %"
    )
    for right in (False, True):
        sub = [r for r in rs if r["right"] == right and r["delta"]]
        if not sub:
            continue
        print(
            f"  chosen {'RIGHT' if right else 'WRONG'} kind (n {len(sub)}), median P(chosen kind) {np.median([r['p'] for r in sub]):.3f}; "
            "chosen minus best of the other kind, nats: median [p25, p75], share favoring the chosen"
        )
        for p in PARTS + ("belief + volume",):
            d = np.array(
                [
                    r["delta"][p]
                    if p != "belief + volume"
                    else r["delta"]["volume"] + r["delta"]["belief"]
                    for r in sub
                ]
            )
            print(
                f"    {p:22s} {np.median(d):8.2f} [{np.percentile(d, 25):8.2f}, {np.percentile(d, 75):8.2f}]  {100 * np.mean(d > 0):3.0f} %"
            )


report(
    "slides, favored belief of the wrong kind (hinge), 10 %",
    [r for r in pris if "wrong_kind" in r["cond"]],
)
report(
    "slides, all sets, >= 0.9 sure of the chosen kind, 10 %",
    [r for r in pris if r["p"] >= 0.9],
)
report("slides, all sets, 10 %", pris)
print("\nwrong-kind picks among >=0.9-sure slides by favored condition and object:")

print(
    Counter((r["cond"], r["object"]) for r in pris if r["p"] >= 0.9 and not r["right"])
)

print("\nright kind % at 10 % by favored condition (slides / hinges):")
for c in sorted({r["cond"] for r in rows}):
    print(
        " ",
        c,
        " / ".join(
            f"{100 * np.mean([r['right'] for r in rows if r['cond'] == c and k in r['kind']]):.0f}"
            for k in ("PRISMATIC", "REVOLUTE")
        ),
    )
