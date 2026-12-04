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

The estimator is told the sensors' noise, from which it computes how its filters correlate the residuals
(see {doc}`estimating_joint_dynamics`). Nothing is fitted to these results.

| Part | Parts | Median relative error (inertia, damping, dry friction) | 68 % coverage | 95 % coverage |
|---|---|---|---|---|
| door | 30 | 0.4%, 2.2%, 2.2% | 0.60, 0.70, 0.77 | 0.93, 0.97, 0.97 |
| latched door | 30 | 0.4%, 2.8%, 2.1% | 0.67, 0.67, 0.80 | 0.93, 0.93, 0.97 |
| drawer | 30 | 0.7%, 1.5%, 0.8% | 0.63, 0.70, 0.63 | 0.97, 0.90, 0.90 |
| lid | 30 | 5.4%, 6.6%, 4.6% | 0.73, 0.73, 0.77 | 0.93, 0.93, 0.93 |

- **Doors and drawers** come out within 0.4–2.8 % at the median.
- **The stated standard deviations are calibrated**: 60–80 % of the errors lie within one, where 68 % is
  right, and 90–97 % within 1.96, where 95 % is right, for every kind of part.
- **Lids** are the hardest: a light lid's inertial torque is small next to gravity and next to the noise,
  so their errors are larger, and their stated standard deviations grow with them.

```{note}
The softened friction is a small mismatch: without any noise, the median errors are 0.0–1.3 %. The
stated standard deviations cover noise, so where such a mismatch is not small next to the noise, as in a
noise-free simulation, they are too narrow and the law would need a term for it.
```

## Reproducing

```bash
python -m experiments.joint_dynamics_estimation.runner --output results.json --parts-per-kind 30 --seed 0
```

prints the table above and writes every estimate to `results.json`. It takes about half a minute.
