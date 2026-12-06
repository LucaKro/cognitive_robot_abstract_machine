"""
Share right among sets >= 90 % sure of the chosen kind.

argv: results.json ...
"""

from __future__ import annotations


import json, sys, importlib.util
import numpy as np

spec = importlib.util.spec_from_file_location("s", "next/summarize.py")
for path in sys.argv[1:]:
    src = open("next/summarize.py").read().split('print("=== main table')[0]
    g = {"__name__": "x"}
    sys.argv_backup = sys.argv
    sys.argv = ["", path]
    exec(src, g)
    sys.argv = sys.argv_backup
    print(f"\n{path}")
    for kind in ("REVOLUTE", "PRISMATIC", None):
        rs = [r for r in g["withsets"] if kind is None or g["name"](r["kind"]) == kind]
        row = []
        for f in (0.1, 0.25, 0.5):
            o = [g["outcome"](r, s, f) for r in rs for s in g["sets"](r)]
            pc = np.array([x["p_right"] if x["right"] else 1 - x["p_right"] for x in o])
            y = np.array([x["right"] for x in o])
            m = pc >= 0.9
            row.append(
                f"{y[m].sum()}/{m.sum()} = {100 * y[m].mean():.0f} % (of {len(o)} sets)"
            )
        print(f"  {kind or 'ALL'}: " + " | ".join(row))
