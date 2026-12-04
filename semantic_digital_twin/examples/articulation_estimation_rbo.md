# Estimating connections from recorded motions

The [screw motion fit](articulation_estimation.md) predicts where the handle of a real door, lid or
drawer, recorded by motion capture, goes next. After seeing a tenth of the motion, its median error
over the rest of the motion is 1.8 cm for hinges and 2.7 cm for slides; after half, 0.54 cm and
1.0 cm. This page describes the experiment behind these numbers, how to run it, and the other
estimators measured on the same recordings.

## The recordings

The RBO dataset {cite:p}`martin2018rbo,martin2017rbodata` holds 358 recordings of people moving 14
articulated objects, among them a microwave, a cabinet, a laptop, a book, pliers and a folding rule.
Motion capture tracks a set of markers on each part at 100 Hz. Each object comes with a model naming
its joints, each joint by the marker sets on its two parts and by its kind, revolute or prismatic.

The experiment uses only the poses of the marker sets and the object models. For each joint of each
recording it takes the poses at which both marker sets were seen, and the pose of the child part
relative to the parent part at each of them is one observation. A recording therefore yields one
joint motion per joint that moved, with a median of 869 observations for revolute joints and 1,038
for prismatic ones, and up to 6,911.

## How a fit is judged

The dataset gives no axes for its joints, and the axes of its URDF models were themselves fitted to
the motion capture. What the dataset does measure accurately is the motion of each part. A fit is
therefore judged by how well its screw axis predicts that motion:

- The *handle* of a joint is the point of the child part where a hand or a gripper would usually
  pull: for a revolute joint the point of its surface farthest from the axis, among those near the
  middle of the part along the axis; for a prismatic joint the point foremost in the direction of
  motion. The surface comes from the dataset's meshes of the parts, and the axis that places the
  handle is the fit of the whole motion.
- From the last observation a fit has seen on, the prediction moves the child along the fitted screw
  axis $S$ to the position that comes closest to each later observation: the projection of the
  logarithm of the displacement since the last seen observation onto $S$. The error is the distance
  between the predicted and the recorded handle.
- The results report the median of that distance over the rest of the motion and its largest value.

A fit thus has to get the direction, the location and the pitch of the axis right to the degree that
they matter where the part is held, and is not asked when the joint will be at which position, which
depends on the person moving it. The fit of the whole motion, predicting its own motion, shows what a
screw cannot explain, such as the play of a hinge or markers shaking on a flexible part.

A recording counts only if the joint moved at least 15° or 5 cm in it, since a part that barely
moves shows little of its axis.

## The noise

Each fit needs the noise of its observations. The experiment fits each joint motion three times,
the first time assuming 1 mm and 5 mrad and each further time with the noise estimated from the
errors of the fit before. The estimate is the median absolute error scaled to a standard deviation,
so that outliers barely change it. It is biased low for orientations: the fit absorbs the noise about
the axis into each observation's position, which makes one of the three orientation errors small. On
a simulated door with 2 mrad of orientation noise the estimate was 1.15 mrad.

## Results

The distance between the predicted and the recorded handle, median over the motions [90th
percentile], for the fit of the whole motion and for the fits of the observations up to a share of
the motion's *excursion*, the farthest the joint has moved. The excursion is the fitted angle for a
revolute joint and the distance the child's origin travelled for a prismatic one, each a running
median over 25 observations, so that an outlier, which the fit may place whole revolutions away,
does not count.

| Observations seen | Revolute, 288 motions of 11 objects | Prismatic, 147 motions of 5 objects |
| --- | --- | --- |
| 10 % of the excursion | 1.79 cm [8.76 cm] | 2.71 cm [11.4 cm] |
| 25 % | 0.87 cm [4.30 cm] | 2.22 cm [8.17 cm] |
| 50 % | 0.54 cm [1.74 cm] | 1.02 cm [6.29 cm] |
| all | 0.27 cm [0.71 cm] | 0.42 cm [1.17 cm] |

The largest distance along the rest of the motion, median over the motions, is 5.41 cm, 2.50 cm and
1.53 cm for revolute joints after 10 %, 25 % and 50 %, and 11.6 cm, 6.83 cm and 2.93 cm for
prismatic ones. After 10 %, the median distance is more than 5 cm for 23 % of the revolute and 32 %
of the prismatic motions; after 50 %, for 5 % and 16 %.

By object, the median distance after 10 % over the object's motions and the largest of them, and
the median for the fit of the whole motion:

| Object | Kind | Motions | After 10 %, median | Largest | Whole motion |
| --- | --- | --- | --- | --- | --- |
| cardboardbox | revolute | 26 | 0.4 cm | 2.5 cm | 0.13 cm |
| treasurebox | revolute | 26 | 0.8 cm | 3.5 cm | 0.16 cm |
| ikea | revolute | 16 | 1.2 cm | 6.1 cm | 0.25 cm |
| rubikscube | revolute | 27 | 1.3 cm | 12.6 cm | 0.18 cm |
| tripod | revolute | 20 | 1.9 cm | 11.1 cm | 0.35 cm |
| book | revolute | 25 | 2.2 cm | 8.9 cm | 0.44 cm |
| globe | revolute | 25 | 2.4 cm | 10.2 cm | 0.43 cm |
| pliers | revolute | 25 | 2.7 cm | 12.7 cm | 0.21 cm |
| microwave | revolute | 25 | 3.1 cm | 8.4 cm | 0.46 cm |
| laptop | revolute | 24 | 4.2 cm | 28.5 cm | 0.32 cm |
| foldingrule | revolute | 49 | 5.7 cm | 30.9 cm | 0.30 cm |
| ikeasmall | prismatic | 46 | 1.9 cm | 12.8 cm | 0.28 cm |
| cabinet | prismatic | 47 | 2.4 cm | 18.6 cm | 0.53 cm |
| ikea | prismatic | 16 | 2.5 cm | 16.8 cm | 0.56 cm |
| tripod | prismatic | 12 | 4.1 cm | 9.4 cm | 0.21 cm |
| clamp | prismatic | 26 | 9.2 cm | 20.3 cm | 0.52 cm |

### Time

A fit of a whole motion took a median of 0.36 s and at most 21.4 s, for a motion of 5,631 observations, with six fits
running at once on a 12-core machine.

## How sure the fit is

The [uncertainty of a fit](articulation_estimation.md#how-sure-the-fit-is) is the covariance of its
screw axis. The experiment carries it to the handle that each partial fit predicts over the rest of the
motion, and adds the tracker noise of the pose the prediction starts from and of each recorded pose,
with the noise the full fit estimates. For a calibrated spread, the recorded handle lies within the
region it predicts 68 % of the time, and within the region of about two standard deviations 95 % of the
time. The share of later observations in which it does, averaged over the motions, the second region in
brackets:

| Share of the excursion | Revolute, correlation from the errors | Revolute, correlation of the tracker | Prismatic, from the errors | Prismatic, of the tracker |
| --- | --- | --- | --- | --- |
| 10 % | 18 % [33 %] | 16 % [30 %] | 9 % [14 %] | 11 % [17 %] |
| 25 % | 26 % [44 %] | 22 % [37 %] | 13 % [25 %] | 15 % [25 %] |
| 50 % | 31 % [50 %] | 27 % [45 %] | 20 % [35 %] | 19 % [35 %] |

The spread is several times too small for both kinds, whichever correlation it assumes: it holds only
what the tracker's noise explains, while a real joint is not an exact screw. It is not calibrated for
that here.

The tracker's own noise is measured where a part stands still for at least 100 observations before it
moves, in 215 revolute and 96 prismatic motions: a spread of 0.33 mm and 3.5 mrad around a slow drift,
correlated over a median of 5.3 observations for positions and 6.0 for orientations, which
`KnownErrorCorrelation.motion_capture_at_100_hz()` takes. For revolute joints, that spread is about half
of the noise the full fit estimates from its errors, the rest being the motion's departure from a screw.

## With a belief

A [belief about the joint](articulation_estimation.md#a-belief-about-the-joint) is faked from the fit of
the whole motion, in three conditions:
- **right**: its axis, believed to within 5° and 5 cm;
- **off**: that axis turned by 10° and, for a hinge, moved by 10 cm, believed to within 10° and 10 cm;
- **wrong kind**: for a hinge, a slide along the handle's first direction of motion; for a slide, a hinge
  30 cm from the handle that starts it moving the same way, believed to within 5° and 5 cm.

Each fit of the observations up to a share of the excursion is refined with each belief, weighted by
the errors' correlation time times a factor. These fits, and the fit without a belief they are compared
with, assume one noise level for the whole dataset, 0.53 mm and 6.7 mrad, the median of what the full
fits estimate, since a robot does not know a motion's noise before it has seen it. The distance between
the predicted and the recorded handle at a tenth of the excursion, median [90th percentile], and the
share of motions more than 5 cm off:

| Belief | Factor 1 | 3 | 10 | 30 |
| --- | --- | --- | --- | --- |
| Revolute, none | 1.94 cm [8.7 cm] 23 % | | | |
| Revolute, right | 1.46 cm [7.2 cm] 19 % | 1.29 cm [5.8 cm] 14 % | 0.95 cm [3.7 cm] 7 % | 0.74 cm [2.2 cm] 3 % |
| Revolute, off | 1.70 cm [8.2 cm] 20 % | 1.55 cm [7.4 cm] 19 % | 1.35 cm [5.6 cm] 13 % | 1.45 cm [5.3 cm] 11 % |
| Revolute, wrong kind | 2.96 cm [11.6 cm] 33 % | 4.60 cm [19.1 cm] 47 % | 6.20 cm [24.1 cm] 60 % | 6.79 cm [25.4 cm] 64 % |
| Prismatic, none | 2.64 cm [11.4 cm] 30 % | | | |
| Prismatic, right | 1.19 cm [7.2 cm] 15 % | 0.84 cm [4.2 cm] 8 % | 0.59 cm [2.1 cm] 2 % | 0.46 cm [1.5 cm] 1 % |
| Prismatic, off | 1.38 cm [7.6 cm] 16 % | 1.01 cm [5.6 cm] 11 % | 0.93 cm [3.6 cm] 5 % | 0.98 cm [2.9 cm] 3 % |
| Prismatic, wrong kind | 3.27 cm [12.4 cm] 31 % | 3.41 cm [12.7 cm] 34 % | 3.64 cm [12.2 cm] 35 % | 3.76 cm [12.2 cm] 37 % |

A right belief cuts the early error by half for hinges and by up to five times for slides; one that is
off still helps. A belief of the wrong kind harms, the more the more it is trusted, and for long: at half
the excursion, with factor 30, the handle is 2.70 cm off for hinges and 4.95 cm for slides at the median,
against 0.57 cm and 0.90 cm without a belief. No factor serves both, so a single belief is only safe among
alternatives that the observations choose from.

A slide's belief allows it to turn by 0.15 rad per meter of sliding: with 0.5, a right belief about a
slide at factor 10 left the handle 0.82 cm [3.5 cm] off at a tenth of the excursion, against 0.59 cm
[2.1 cm].

## Competing beliefs

[Competing beliefs](articulation_estimation.md#competing-beliefs) make a belief safe. Each set holds the
faked belief the twin favors and a vague alternative of the other kind, believed to within 10° and 10 cm:
a belief of the wrong kind competes with the right axis, a right or an off one with the wrong kind. The
set is updated every 10 observations, at 10 Hz, as the motion arrives, and its most likely hypothesis
predicts the handle from the latest observation. The distance at a tenth of the excursion, median [90th
percentile], and how often the most likely hypothesis is of the right kind:

| Favored belief | Factor 3 | 10 | 30 | 100 |
| --- | --- | --- | --- | --- |
| Revolute, none | 1.94 cm [8.7 cm] | | | |
| Revolute, right | 0.88 cm [4.0 cm] 98 % | 0.72 cm [2.3 cm] 99 % | 0.61 cm [1.8 cm] 98 % | 0.49 cm [1.3 cm] 98 % |
| Revolute, off | 1.24 cm [5.8 cm] 99 % | 1.25 cm [4.8 cm] 98 % | 1.58 cm [5.4 cm] 94 % | 2.64 cm [9.9 cm] 83 % |
| Revolute, wrong kind | 1.14 cm [5.8 cm] 99 % | 0.89 cm [3.5 cm] 100 % | 0.74 cm [2.4 cm] 99 % | 0.63 cm [1.9 cm] 98 % |
| Prismatic, none | 2.64 cm [11.4 cm] | | | |
| Prismatic, right | 0.90 cm [7.1 cm] 65 % | 0.65 cm [4.1 cm] 80 % | 0.54 cm [3.2 cm] 85 % | 0.45 cm [2.4 cm] 89 % |
| Prismatic, off | 1.15 cm [7.1 cm] 66 % | 1.08 cm [4.5 cm] 78 % | 1.16 cm [4.2 cm] 79 % | 1.21 cm [4.2 cm] 81 % |
| Prismatic, wrong kind | 0.85 cm [3.7 cm] 89 % | 0.70 cm [3.1 cm] 91 % | 0.57 cm [2.3 cm] 90 % | 0.45 cm [2.4 cm] 90 % |

A belief of the wrong kind, which alone left hinges 6.20 cm off at factor 10, costs the set almost
nothing: at factor 10, the right kind wins in 91–100 % of the motions at a tenth of the excursion, and by half of it in
95–100 %. A right belief keeps improving with the factor, but it is the axis of the whole motion's fit,
so trusting it more is bound to look better. A belief that is off shows what trusting too much costs:
for hinges, its set is best at factors 3 and 10 and worse from 30 on. `PriorWeight.motion_capture()`
therefore takes 10. Slides remain the weak case: early in a motion, the vague hinge explains a short
slide that turns slightly about as well, and wins in a fifth of the slides with a right belief at a tenth
of the excursion.

An update of a set of two took a median of 3.9 ms and at most 76 ms, with six motions running at once.

## Running it

The experiment lives in the `experiments` package, in `experiments.articulation_estimation`. It
downloads what it needs from the dataset's Zenodo record into the given directory on first use and
keeps only the poses of each recording and the object models, about 470 MB for all of them:

```bash
python -m experiments.articulation_estimation.runner \
    --directory <data directory> --output results.json --processes 6
```

`--objects microwave cabinet` limits it to some objects. The results hold, for every joint motion,
how well the fit of the whole motion predicts its handle, the noise estimated for it, the tracker's
noise where the part stood still, and the fits of the observations up to
10 %, 25 % and 50 % of its excursion with how often their spread holds the recorded handle, and with
each faked belief, and the sets of competing beliefs.

## Other estimators measured

These were measured to choose the estimator; only the fit above is part of the experiment.

### Solvers for the fit

The fit minimizes the summed `soft_l1` loss over the pose at position zero, the screw axis and one
position per observation. Seven slow recordings of the microwave, from 183 to 2,114 observations:

| Solver | Time per fit | Result |
| --- | --- | --- |
| `scipy.optimize.least_squares`, dense Jacobian (the earlier fit) | 6–285 s | the reference minimum |
| the same, with the Jacobian's sparsity given | stopped at its limit of 3,000 evaluations on 3 of 4 recordings | the same axis when it finished |
| the same, with tolerances of $10^{-12}$ for its inner solver | up to 7 s on partial motions, 85–414 s on whole ones | the same minimum |
| `least_squares` with `method="dogbox"` | 0.2–4.4 s | stops early: cost up to 0.7 % above |
| the structured Levenberg–Marquardt solver, finite differences | 0.1–12 s, two of the seven at its limit of 200 steps | axes within about $10^{-4}$ |
| the same, with all positions free | 0.2–2.4 s | the same axes, 21–32 steps |
| the same, with exact derivatives, compiled with numba (the fit above) | 0.03–0.27 s | the cost of `least_squares` to $10^{-8}$ on the first 600 observations of all 25 microwave motions |

Pinning the first and the last position, as the earlier fit did to fix the scale of the screw axis
and where position zero lies, ties both to two observations. When those are outliers, the solver
crept along the nearly flat direction this leaves for 160 of its 200 steps while the axis no longer
changed.

On 355 motions of 10 objects, each cut to its first 600 observations, the fit above reaches the
same cost as `least_squares` to 0.01 % on 339, a cost up to 0.39 % lower on 14 and a cost 1.1–1.5 %
higher on 2. It took a median of 0.20 s and at most 0.62 s, against 1.22 s and 1,192 s. Starting from
the best initial guess alone, 5 of those motions ended in a minimum with a cost 1.1–6.7 % higher;
refining the three best guesses for ten steps each and going on with the lowest brought four of them
to the same cost as `least_squares`, and the fifth to 1.1 % above it.

### The step limit

The fit goes on with the lowest start for at most a number of steps, whether or not it has converged.
A long motion that a screw explains poorly, such as the second joint of the folding rule, can need
hundreds. All 435 motions, with six fits running at once on a 12-core machine:

| Step limit | Revolute, all [after 10 %] | Prismatic, all [after 10 %] | Time per fit, median and largest |
| --- | --- | --- | --- |
| 100 | 0.27 cm [1.80 cm] | 0.41 cm [2.71 cm] | 0.38 s, 4.2 s |
| 1,000 (the fit above) | 0.27 cm [1.79 cm] | 0.42 cm [2.71 cm] | 0.36 s, 21.4 s |
| 10,000 | 0.27 cm [1.79 cm] | 0.42 cm [2.71 cm] | 0.36 s, 66.5 s |

From 100 to 1,000 steps, the fit of the whole motion predicts its handle more than 1 mm better on
four motions, by up to 0.94 cm on a drawer of the ikea object, and more than 1 mm worse on two, by
up to 0.38 cm on the cabinet. From 1,000 to 10,000 steps no motion changes by more than 1 mm.

### Loss functions

On a simulated drawer whose first pose jumped, over 10 seeds, the Cauchy loss left the direction a
median of 18.6° off (39.5° at most), against 0.23° for `soft_l1`.

### Estimators that follow the motion

Estimators that update with each new observation, on the same recordings cut to their first 3,000
observations. These were measured before the handle measure, against a reference axis for each
joint made from the fits of the other recordings of the same object, joint and day. The direction error of revolute
joints, median [90th percentile], over 271 motions:

| Estimator | 10 % | 25 % | 50 % | all | Time per update |
| --- | --- | --- | --- | --- | --- |
| Refit at each new keyframe | 9.24° [61.2°] | 3.70° [15.7°] | 2.07° [7.78°] | 1.55° [5.14°] | 225 ms, 4.8 s at most |
| Extended Kalman filter from a first fit | 27.5° [86.7°] | 10.1° [84.6°] | 8.83° [84.0°] | 8.69° [84.2°] | 2.3 ms |
| The same, restarted from a refit after rejected observations | 14.7° [86.9°] | 4.78° [72.7°] | 2.46° [10.7°] | 1.62° [5.18°] | 2.5 ms, 312 s per recording |
| The same filter assuming 10 times the noise | 18.4° [84.5°] | 6.19° [74.2°] | 3.36° [62.3°] | 2.08° [52.1°] | 2.3 ms |

For the 138 prismatic motions the refit was 54.9°, 11.7°, 4.6° and 3.47° off at the same shares, and
the filter assuming 10 times the noise 69.5°, 47.7°, 13.5° and 8.53°.

- **The filters believe the recordings too much.** The errors of a fit stay correlated over 40–100
  consecutive observations, so 100 Hz carries far fewer independent observations than it seems. The
  normalized error of the axis against the reference, about 4.4 for a consistent estimator, had a
  median of 164 for the refit and 11.5 for a filter assuming 30 times the noise. On simulated motions
  with independent noise, the mean was between 3.8 and 5.7 for every estimator, against 5 expected.
- **Starting late helps the filters.** Waiting until the joint has moved 10° or 5 cm before the first
  estimate lowered the share of motions more than 10° off at the end from 20 % to 4 % for the filter
  assuming 10 times the noise, on 100 joints of the pliers, laptop, globe and treasure box.
- **A refit handing over to a filter** once three refits in a row agree within 1° left none of those
  motions more than 10° off at the end, at about 2.6 ms per update and one fit of about 0.5 s at the
  hand-over.

## References

```{bibliography}
:filter: docname in docnames
```
