"""
Which simulated model error leaves whole-fit residuals as large and as long correlated
as the recorded ones.
"""

from __future__ import annotations


import pickle, numpy as np

R = pickle.load(open("grid.pkl", "rb"))
keys = [k for k in R[0] if "/" in k]
real = {
    n: (
        np.sqrt(np.median([r["real"][n][0] for r in R])),
        np.median([r["real"][n][1] for r in R]),
    )
    for n in ("position", "orientation")
}
print(
    "real: pos rms %.3f mm corr %.2f s; ori rms %.2f mrad corr %.2f s"
    % (
        1000 * real["position"][0],
        real["position"][1],
        1000 * real["orientation"][0],
        real["orientation"][1],
    )
)
for k in keys:
    s = {
        n: (
            np.sqrt(np.median([r[k][0][n][0] for r in R])),
            np.median([r[k][0][n][1] for r in R]),
        )
        for n in ("position", "orientation")
    }
    sp, so, th = k.split("/")
    print(
        f"  true {sp} mm / {so} mrad, decay {th} s (summed corr {2 * float(th):.1f} s): pos rms {1000 * s['position'][0]:.3f} corr {s['position'][1]:.2f} | ori rms {1000 * s['orientation'][0]:.2f} corr {s['orientation'][1]:.2f}"
    )
