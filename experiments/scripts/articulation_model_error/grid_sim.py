"""
Debias the residual-based model error: simulate a grid of (sd, decay) and measure as the
0.8 mm was.

argv: evaluations.pkl out.pkl
"""

from __future__ import annotations

import pickle, sys
from multiprocessing import Pool

sys.path.insert(0, ".")
import resid_sim

resid_sim.MODELS = {
    f"{sp}/{so}/{th}": (sp / 1000, th, so / 1000, th)
    for sp, so in ((1.0, 11), (1.25, 13), (1.5, 15), (1.75, 17))
    for th in (0.25, 0.5, 0.75)
}
resid_sim.DRAWS = 1
if __name__ == "__main__":
    evaluations = pickle.load(open(sys.argv[1], "rb"))
    with Pool(3, maxtasksperchild=20) as pool:
        rows = [
            r for r in pool.imap_unordered(resid_sim.run, evaluations) if r is not None
        ]
    pickle.dump(rows, open(sys.argv[2], "wb"))
    print(len(rows), "motions")
