"""
The log posterior parts of slide sets favoring the wrong-kind hinge, under #204's and
the curve's model error.
"""

from __future__ import annotations

from typing_extensions import Any
import numpy.typing as npt

import pickle, numpy as np
from scipy.special import logsumexp

P = ("log_prior_probability", "belief", "data", "volume")
A = {
    m["object"] + str(k): m for k, m in enumerate(pickle.load(open("split.pkl", "rb")))
}


def sets(path: str) -> list[dict[str, Any]]:
    """
    :return: Per slide set favoring the wrong-kind hinge, the chosen member and the
        parts of the favored hinge, the best edge hinge and the best slide.
    """
    out = []
    for m in pickle.load(open(path, "rb")):
        if "PRISMATIC" not in m["kind"]:
            continue
        hs = m["hypotheses"]
        nf = len(m["favored"])
        i = next(k for k, (c, _) in enumerate(m["favored"]) if "wrong_kind" in c)
        fav = hs[i]
        alts = hs[nf:]
        members = [("favored hinge", fav)] + [
            ("edge hinge" if h and h["is_revolute"] else "slide", h) for h in alts
        ]
        members = [(n, h) for n, h in members if h is not None]
        lp = np.array([sum(h[p] for p in P) for _, h in members])
        chosen = members[int(np.argmax(lp))][0]
        slides = [h for n, h in members if n == "slide"]
        best_slide = max(slides, key=lambda h: sum(h[p] for p in P))
        edges = [h for n, h in members if n == "edge hinge"]
        best_edge = max(edges, key=lambda h: sum(h[p] for p in P))
        out.append(
            dict(
                object=m["object"],
                chosen=chosen,
                fav=fav,
                slide=best_slide,
                edge=best_edge,
                p_hinge=float(
                    np.exp(
                        logsumexp(lp[[n != "slide" for n, _ in members]])
                        - logsumexp(lp)
                    )
                ),
            )
        )
    return out


for tag, path in (
    ("#204 (0.8 mm)", "split.pkl"),
    ("measured curve (3.96 mm, held out)", "split_curve.pkl"),
):
    S = sets(path)
    print(f"\n{tag}: {len(S)} slide sets favoring the wrong-kind hinge, at 10 %")
    for c in ("favored hinge", "edge hinge", "slide"):
        print(f"  chosen {c}: {sum(s['chosen'] == c for s in S)}")
    for a, b in (("fav", "slide"), ("edge", "slide")):
        print(f"  {a} minus best slide, median [p25, p75] nats:")
        for p in P + ("belief + volume", "total"):
            d = np.array(
                [
                    (s[a][p] - s[b][p])
                    if p in P
                    else (
                        (
                            s[a]["belief"]
                            + s[a]["volume"]
                            - s[b]["belief"]
                            - s[b]["volume"]
                        )
                        if p != "total"
                        else sum(s[a][q] - s[b][q] for q in P)
                    )
                    for s in S
                ]
            )
            print(
                f"    {p:22s} {np.median(d):8.2f} [{np.percentile(d, 25):8.2f}, {np.percentile(d, 75):8.2f}]  >0 in {100 * np.mean(d > 0):3.0f} %"
            )
    pw = np.array([[s["fav"]["prior_weight"], s["slide"]["prior_weight"]] for s in S])
    print(
        f"  prior_weight (tempering) median favored hinge {np.median(pw[:, 0]):.1f}, best slide {np.median(pw[:, 1]):.1f}"
    )
