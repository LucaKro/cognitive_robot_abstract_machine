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
both kinds, chosen by plain summed cost (crediting the tight belief: discarded on 413 motions).
Compiled warm update (scratch fastrefine.py, numba, MAP too): identical estimates, 9-12x faster.
Early drawer confusion = real handle tilt (3.75 deg at 10 %), not selection.
Every 3rd pose: same accuracy, set update ~10 ms p50 / 30 ms p90 (online_fast.py, 413 motions).
Each track starts from its own prior (7 ms, better than multi-start). Closed loop with final pipeline: same/lower misalignment.
Goal met in scratch. Luca 12-01: numba OK as dependency; belief/alternatives interface: discuss later.
12-01: 100-pose budget (stride doubles) = no accuracy loss, update 3.4 ms p50 / 22.5 max serial, 1.9/15 parallel.
Hoi! dataset (CVPR 2026, gripper @1 kHz + annotated axes; scratch dl_hoi/, hoi_*.py): handle direction 5-6 deg p50
at 10 %; context-built set sim (ctx_sim.py): ~3 deg, true type 87-98 % at 10 %. RBO drawer tail = RBO-specific.
Re-checked on Hoi!: selection rule, thin 3, budget hold. Adopted fixed noise per sensor (oracle full-fit noise was
unrealistic; costs little). Discarded: online noise, swivel-axis rotation down-weighting (fastrefine_aniso.py).
12-01: method moved into the library (uncommitted): screw_motion_least_squares.py (numba), priors.py, hypotheses.py;
numpy refinement steps + lie_group_derivatives.py deleted (Vector3Stack -> uncertainty.py); numba in pyproject.
Same choice as scratch in 772/772 updates; 96 tests pass (--noconftest: conftest ORM import fails locally).
Backup of the pre-transfer step-1 files: scratchpad library_backup_before_transfer/. Next: Luca reviews, commits.
