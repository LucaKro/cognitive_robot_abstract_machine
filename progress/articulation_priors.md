Step 1 of #173 (calibrated fit uncertainty), uncommitted; decide open choices by experiment.
Done: uncertainty.py (sandwich x n/(n-10) x AR(1) tau; AxisLineEstimate, SlidingDirectionEstimate,
UncertaintyCalibration), fits.py estimates, experiments calibration.py + UncertaintyErrors, tests, docs.
Rejected (measured): Newey-West HAC, Sokal tau, power law, Gaussian-likelihood calibration.
Calibration (factor, floors, block shrinkage 0.9) measured and in library + RBO doc; tests pass; reported.
Step 1 tails can't be calibrated: they are fits in a wrong minimum (40 % of early fits on 7 joints).
Scratch experiment (prior_fusion.py): prior as an error term inside the fit (weight tau*factor) beats
fusing afterwards: revolute 10 % 10.85 [79.6] -> 2.07 [6.9] deg (correct), 4.18 [8.4] (5 deg off);
without tau*factor no gain. Cauchy prior term scale 5 escapes overconfident priors by 50 % at ~no cost.
Luca's vision: prior from context + high-rate refit on observations (no ground truth, no demo needed).
Scratch ambiguity.py: clean poses fit perfectly; hypothesis sets (true + 3 wrong, both kinds) pick
true 95 % rev / 53 % pris at 10 %. realnoise_local.py: real error ORDER (smooth drift, lag-1 0.9,
not repeatable across recordings) causes the median (rev 10 %: 10.8 deg real vs 1.5 shuffled);
tails (>30 deg) equal in all variants = error size vs short motion -> prior needed.
Autonomous loop (Luca 11-30): target 10 Hz, accuracy first, speed argued for a deployment machine.
Live log artifact https://claude.ai/artifact/WkqDey6Yrxc4XT38LyrtPm (scratchpad online_estimation.html).
GLS/AR(1) whitening: worse everywhere, discarded. Warm refit = cold accuracy at ~1/10 cost (smoke).
Warm hypothesis sets (online_hyp.py): rev 10 % 3.99 [8.6] vs 8.44 [79.5] no prior; pris 4.48 [75.0];
a single wrong-kind prior never recovers. Compiled SE(3) exp 14-32x faster than scipy.
Next: incremental + closedloop.py results; drawer-vs-tilted-hinge selection; compiled update loop.
