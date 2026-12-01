# Estimating connections from recorded motions

The [screw motion fit](articulation_estimation.md) recovers the axis of a real joint, recorded by
motion capture, to a median of 1.32° in direction and 2.15 mm in position for hinges, and 1.40° in
direction for slides. With a tenth of the motion seen, its median error is 10.8° for hinges and 17.0°
for slides. This page describes the experiment behind these numbers, how to run it, and the other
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

## What the fit is compared with

The dataset gives no axes for its joints. Each joint motion is therefore compared with a *reference*
made from the fits of the other recordings of the same joint: the same object, the same recording
date (which fixes where the markers sat) and the same joint. The reference takes the mean direction
of those fits and, for a revolute joint, the median of their axis points and of their pitches, so
that one poor fit does not move it.

- A joint is evaluated only with at least three recordings, so that every reference combines at
  least two fits.
- A recording counts only if the joint moved at least 15° or 5 cm in it, since a part that barely
  moves shows little of its axis.
- The reference is not ground truth. A bias all recordings of a joint share, such as a marker set
  placed off the part's true frame, does not show in it.

The comparison reports:
- the angle between the fitted direction and the reference's;
- for a revolute joint, the distance between the two axes next to the child part, and the
  difference in pitch;
- for a prismatic joint, how much the fit turns the child per meter it slides.

For a prismatic joint the fitted direction is the direction in which the child's origin moves,
$v + \omega \times p$ for a screw axis $(\omega, v)$ and the child's position $p$: $v$ alone is the
velocity of the parent's origin, which depends on where that origin lies once the fit turns at all.

## The noise

Each fit needs the noise of its observations. The experiment fits each joint motion three times,
the first time assuming 1 mm and 5 mrad and each further time with the noise estimated from the
errors of the fit before. The estimate is the median absolute error scaled to a standard deviation,
so that outliers barely change it. It is biased low for orientations: the fit absorbs the noise about
the axis into each observation's position, which makes one of the three orientation errors small. On
a simulated door with 2 mrad of orientation noise the estimate was 1.15 mrad.

## Results

| Joint kind | Motions | Objects | Direction, median [90th percentile] | Axis distance | Pitch |
| --- | --- | --- | --- | --- | --- |
| Revolute | 275 | 11 | 1.32° [5.06°] | 2.15 mm [11.1 mm] | 0.53 mm/rad |
| Prismatic | 138 | 5 | 1.40° [3.75°] | | |

Five revolute and five prismatic motions are more than 10° off their reference. The prismatic ones are
slides that the fit describes as a tight turn, up to 8,565° per meter, which is a question of which
kind of joint the motion is rather than of its axis.

The error by object, as a median and the largest:

| Object | Kind | Motions | Direction, median | Largest |
| --- | --- | --- | --- | --- |
| ikea | revolute | 14 | 0.41° | 4.2° |
| treasurebox | revolute | 26 | 0.57° | 2.0° |
| cardboardbox | revolute | 24 | 0.72° | 2.1° |
| globe | revolute | 25 | 0.75° | 4.3° |
| microwave | revolute | 24 | 1.21° | 7.5° |
| rubikscube | revolute | 26 | 1.24° | 5.0° |
| laptop | revolute | 24 | 1.30° | 4.8° |
| tripod | revolute | 18 | 1.48° | 7.7° |
| book | revolute | 20 | 1.99° | 5.0° |
| pliers | revolute | 25 | 3.45° | 12.7° |
| foldingrule | revolute | 49 | 3.82° | 77.2° |
| tripod | prismatic | 9 | 0.70° | 2.4° |
| clamp | prismatic | 24 | 0.88° | 5.3° |
| ikeasmall | prismatic | 46 | 1.19° | 71.2° |
| cabinet | prismatic | 47 | 2.17° | 78.6° |
| ikea | prismatic | 12 | 2.84° | 34.1° |

### Early estimates

The fit of the observations up to a share of a motion's *excursion*, the farthest the joint has
moved, shows how well the axis is known while the motion is still going on. The excursion is the
fitted angle for a revolute joint and the distance the child's origin travelled for a prismatic one,
each a running median over 25 observations, so that an outlier, which the fit may place whole
revolutions away, does not count.

| Share of the excursion | Revolute direction, median [90th percentile] | Prismatic direction |
| --- | --- | --- |
| 10 % | 10.8° [79.9°] | 17.0° [82.8°] |
| 25 % | 4.2° [34.0°] | 4.4° [75.0°] |
| 50 % | 2.5° [9.9°] | 2.6° [64.9°] |
| all | 1.32° [5.06°] | 1.40° [3.75°] |

### Time

A fit took a median of 0.33 s and at most 15.5 s, for a motion of 5,631 observations, with six fits
running at once on a 12-core machine.

## How sure the fit is

The [uncertainty of a fit](articulation_estimation.md) states a spread for each quantity a prior on the
joint would state. The experiment compares each with the error against the reference, in the
quantities across the reference's direction:
- for a revolute joint, the direction (two numbers), the axis line next to the child (two) and the pitch;
- for a prismatic joint, the direction the child's origin slides in (two).

The reference's own spread, from the fits it combines, is added to the fit's. A calibrated spread holds
68 % of the errors within one standard deviation, and its *normalized error*, the squared length of the
errors in the metric of their covariance, has the median of a chi-squared distribution: 4.35 for five
numbers, 1.39 for two.

As the observations alone give it, the spread is far too small for both kinds, at every share of the
excursion:

| Share of the excursion | Revolute: within one spread | Normalized error, median | Prismatic: within one spread | Normalized error |
| --- | --- | --- | --- | --- |
| 10 % | 31 % | 241 | 33 % | 42 |
| 25 % | 31 % | 168 | 33 % | 15 |
| 50 % | 26 % | 148 | 38 % | 19 |
| all | 27 % | 122 | 37 % | 16 |

A real joint is not an exact screw: a hinge has play, and the markers sit differently between
recordings. The `UncertaintyCalibration` of each kind therefore multiplies the spread by a factor,
adds a floor that does not shrink with more observations, and weakens the correlations between the
direction, the line and the pitch. Factor and floors are chosen so that 68 % of the errors lie within
one spread for each share of the excursion and for each quarter of the predicted spreads; the shrinkage
so that the median normalized error is consistent at each share. For revolute joints that drops the
correlations altogether, though 0.9 does nearly as well.

| | Factor | Direction floor | Line floor | Pitch floor | Shrinkage |
| --- | --- | --- | --- | --- | --- |
| Revolute | 7.7 | 0.83° | 1.3 mm | 0.23 mm/rad | 1.0 |
| Prismatic | 12.4 | 0.36° | | | |

Each object's errors, against the calibration fit to all other objects:

| Share of the excursion | Revolute: within one spread | Normalized error, median | Within the 95 % bound | Prismatic: within one spread | Normalized error | Within the 95 % bound |
| --- | --- | --- | --- | --- | --- | --- |
| 10 % | 66 % | 4.88 | 68 % | 60 % | 3.49 | 53 % |
| 25 % | 68 % | 4.77 | 72 % | 71 % | 1.07 | 74 % |
| 50 % | 68 % | 4.83 | 80 % | 73 % | 1.16 | 80 % |
| all | 73 % | 4.08 | 81 % | 77 % | 0.69 | 85 % |

- **The tails are heavy.** Far fewer than 95 % of the errors lie within the 95 % bound, most of all early
  in a motion: no spread that fits the typical error also covers the few gross misfits. An estimator
  that combines the fit with a prior has to allow for a fit that is far off more often than a normal
  distribution says.
- **Prismatic fits early in a motion are too sure**, 60 % within one spread at a tenth of the
  excursion, and too cautious at its end, 77 %. None of the ways of widening the spread below kept both
  within ten points of 68 %.

## Running it

The experiment lives in the `experiments` package, in `experiments.articulation_estimation`. It
downloads what it needs from the dataset's Zenodo record into the given directory on first use and
keeps only the poses of each recording and the object models, about 470 MB for all of them:

```bash
python -m experiments.articulation_estimation.runner \
    --directory <data directory> --output results.json --processes 6
```

`--objects microwave cabinet` limits it to some objects. The results hold, for every joint motion,
its errors against the reference, the noise estimated for it, and the fits of the observations up to
10 %, 25 % and 50 % of its excursion, each also with the uncalibrated spreads of the fit and of the
reference. The calibration is fit to the results, in about half a minute:

```bash
python -m experiments.articulation_estimation.calibration \
    --results results.json --output calibration.json
```

It writes, for each kind of joint, the calibration fit to all objects and the table above.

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
hundreds. All 413 motions, with six fits running at once on a 12-core machine:

| Step limit | Revolute direction, median [90th percentile] | Axis distance | Prismatic direction | Prismatic direction at 10 % | Time per fit, median and largest |
| --- | --- | --- | --- | --- | --- |
| 100 | 1.31° [5.18°] | 2.26 mm [10.4 mm] | 1.41° [3.77°] | 18.9° | 0.38 s, 4.8 s |
| 1,000 (the fit above) | 1.32° [5.06°] | 2.15 mm [11.1 mm] | 1.40° [3.75°] | 17.0° | 0.33 s, 15.5 s |
| 10,000 | 1.32° [5.06°] | 2.15 mm [11.1 mm] | 1.38° [3.75°] | 17.0° | 0.34 s, 61.1 s |

From 100 to 1,000 steps, 38 motions change by more than 0.1°, 27 of them towards the reference: a
book's hinge from 54.0° to 3.5° off, two recordings of the folding rule by about 16°, one closer and
one farther, and the others by 0.1–2.4°. From 1,000 to 10,000 steps one motion changes by more than
0.1°, by 0.9°.

### The spread of a fit

Ways of widening the spread the observations give, for the revolute joints, each fit to the other
objects so that 68 % of the errors lie within one spread at each share of the excursion:

| Widening | Within one spread at 10 / 25 / 50 % / all |
| --- | --- |
| A constant factor, 137 | 82 / 75 / 68 / 53 % |
| The correlation time from the errors' correlation at lag one, times 9.6 | 73 / 70 / 67 / 63 % |
| The correlation time summed over lags as Sokal's window does, times 6.1 | 72 / 69 / 66 / 68 % |
| The correlation time at lag one, times 7.6, with floors | 69 / 68 / 67 / 70 % |

- **Correlation in time.** The errors of a fit are correlated over many consecutive observations, so
  the spread grows with the correlation time. Estimated from a fit's own errors, it comes out short of
  the noise's: for simulated errors each correlated with the one before by 0.9, a correlation time of
  19, a fit's errors gave 16.5 at lag one and 11.2 summed. The calibration's factor makes up for it.
  The Newey–West estimator, which sums the products of the errors' gradients up to a lag, grew with
  that lag on simulated motions even with independent errors, whose gradients sum to zero at the fit.
- **Few observations.** On simulated motions of a door with independent errors, the spread was too
  small for short motions: a mean normalized error of 14.9 for 15 observations, 8.0 for 30 and 5.1
  for 400, against 5. Multiplying by $n / (n - 10)$ made it 4.95, 5.34 and 4.96.
- **Fitting to the likelihood.** Choosing factor and floor by the likelihood of a normal distribution
  instead put the median normalized error of the full revolute fits at 0.9–2.4, against 4.35: the few
  gross misfits made every spread wide. A heavy-tailed Student-t likelihood put it at 5.1–8.6.
- **A power of the predicted spread**, a standard deviation of $a\,\sigma^\beta$, gave $\beta$ of
  0.94–0.98 for revolute joints, no better than a factor. For prismatic ones it gave 0.72, with 54 %
  of the errors within one spread at a tenth of the excursion.
- **Without the shrinkage** the median normalized error of the revolute fits was 22.6, 10.8, 7.6 and
  4.5 at 10 %, 25 %, 50 % and all of the excursion, while each error alone lay within its spread as
  often as with it: early in a motion the fit predicts the direction, the line and the pitch to err
  together far more than they do.

### Loss functions

On a simulated drawer whose first pose jumped, over 10 seeds, the Cauchy loss left the direction a
median of 18.6° off (39.5° at most), against 0.23° for `soft_l1`.

### Estimators that follow the motion

Estimators that update with each new observation, on the same recordings cut to their first 3,000
observations, against references from the other recordings' fits. The direction error of revolute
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
