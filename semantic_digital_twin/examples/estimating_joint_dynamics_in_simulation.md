# How well the joint dynamics estimate holds up in simulation

{doc}`estimating_joint_dynamics` explains the estimator. This page measures it on simulated parts whose
resistance is known: how close the estimates of inertia, damping and dry friction come to the truth, and
how often the stated standard deviations cover the error.

## The parts

`experiments.joint_dynamics_estimation` simulates four kinds of parts in MuJoCo, 30 of each, with
resistance drawn uniformly:

| Part | Joint | Mass | Damping | Dry friction | Spring | Latch |
|---|---|---|---|---|---|---|
| door | vertical hinge | 5–25 kg | 0.2–2 N m s | 0.1–1.5 N m | 0–3 N m/rad | none |
| latched door | vertical hinge | 5–25 kg | 0.2–2 N m s | 0.1–1.5 N m | 0–3 N m/rad | 1–4 N m near 0.1 rad |
| drawer | horizontal slide | 2–10 kg | 2–20 N s/m | 0.5–5 N | none | none |
| lid | horizontal hinge | 1–4 kg | 0.1–1 N m s | 0.05–0.5 N m | gravity | none |

A compliant controller pulls each part through random waypoints: it opens the part, closes it partly,
opens it further and closes it partly again, over 4 to 10 seconds. The robot measures the joint position
and the generalized force it applies at 500 Hz, with normal noise of 0.1 mrad (0.1 mm) and 0.3 N m (0.3 N).
MuJoCo simulates dry friction with `frictionloss`, which it softens near standstill, so the law the
estimator fits does not describe the simulated friction exactly: the experiment includes a small model
mismatch, as a real joint would.

## Results

The first 15 parts of each kind calibrate how far the standard deviations have to be widened so that the
median error lies at the median of a normal error; the other 15 test it.

| Part | Parts | Median relative error (inertia, damping, dry friction) | 68 % coverage, stated | 68 % coverage, widened | 95 % coverage, widened |
|---|---|---|---|---|---|
| door | 15 | 0.3%, 2.8%, 1.8% | 0.47, 0.47, 0.40 | 0.53, 0.73, 0.80 | 0.80, 0.87, 0.93 |
| latched door | 15 | 0.4%, 4.3%, 3.7% | 0.33, 0.33, 0.27 | 0.53, 0.47, 0.40 | 0.73, 0.87, 0.87 |
| drawer | 15 | 0.8%, 1.8%, 1.1% | 0.53, 0.40, 0.33 | 0.60, 0.67, 0.67 | 0.93, 0.93, 0.93 |
| lid | 15 | 13.5%, 16.0%, 12.4% | 0.40, 0.33, 0.40 | 0.67, 0.60, 0.80 | 0.93, 0.93, 1.00 |

Widening factors (inertia, damping, dry friction): 1.51, 1.58, 1.75.

- **Doors and drawers** come out within 0.3–4.3 % at the median. The latch adds eight localized forces
  to the law and costs some accuracy on damping and friction.
- **The stated standard deviations are too narrow**: they cover 27–53 % of the errors where 68 % would be
  right. They account for noise, including noise correlated by the filters, but not for the softened
  friction the law does not describe.
- **Widening them by 1.5–1.75** brings the 68 % intervals to 40–80 % and the 95 % intervals to 73–100 %,
  closer but not uniformly calibrated across kinds; the latched door stays overconfident. A single set of
  factors is a stopgap, not a model of the mismatch.
- **Lids** are hard: a light lid's inertial torque is small next to gravity and next to the noise, and even
  without noise the median errors of eight lids were 5.2 %, 7.9 % and 3.6 %, so part of their error is a mismatch still to be
  understood.

## Reproducing

```bash
python -m experiments.joint_dynamics_estimation.runner --output results.json --parts-per-kind 30 --seed 0
```

prints the table above and writes every estimate to `results.json`. It takes about half a minute.
