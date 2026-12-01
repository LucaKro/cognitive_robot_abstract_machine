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
Discarded (measured): GLS whitening, capped/reseeded/cold-checked warm steps, hysteresis and
orientation-down-weighted selection. Adopted: warm refit; belief replaces its vague match in a set of
both kinds; belief credited with its prior normalization (constant 100 balances right vs wrong belief).
Compiled warm update (scratch fastrefine.py, numba, MAP too): identical estimates, 9-12x faster.
Early drawer confusion = real handle tilt (3.75 deg at 10 %), not selection.
Next: online_fast.py results (413 motions, pose thinning x1/2/3/5, both belief modes).
