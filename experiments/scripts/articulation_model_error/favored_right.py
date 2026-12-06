"""
How often the favored belief of a set is of the joint's kind, over all sets and with
each object held out.
"""

from __future__ import annotations


import json, sys, numpy as np

src = open("next/summarize.py").read().split('print("=== main table')[0]
g = {"__name__": "x"}
sys.argv = ["", "next/results_me.json"]
exec(src, g)
W = g["withsets"]
objs = sorted({r["object_name"] for r in W})
rows = [
    (
        r["object_name"],
        g["name"](r["kind"]),
        g["at"](s["shares"], 0.1)["favored"]["is_revolute"] == g["revolute"](r),
    )
    for r in W
    for s in g["sets"](r)
]
y = np.array([x[2] for x in rows])
print(f"sets {len(rows)}, favored belief of the right kind {100 * y.mean():.1f} %")
for k in ("REVOLUTE", "PRISMATIC"):
    print(f"  {k}: {100 * np.mean([x[2] for x in rows if x[1] == k]):.1f} %")
held = [np.mean([x[2] for x in rows if x[0] != o]) for o in objs]
print(f"held out by object: {100 * min(held):.1f}..{100 * max(held):.1f} %")
