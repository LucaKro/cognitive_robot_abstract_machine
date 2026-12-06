# Estimating connections from recorded motions

The [screw motion fit](articulation_estimation.md) predicts where the handle of a real door, lid or
drawer, recorded by motion capture, goes next. After seeing a tenth of the motion, its median error
over the rest of the motion is 1.7 cm for hinges and 2.7 cm for slides; after half, 0.54 cm and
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
moves shows little of its axis, and, for a revolute joint, only if its handle lies no farther from
the axis than the diagonal of the part's mesh. In 20 recordings it does not, as the mesh sits where
the recording does not have the part: in microwave12 to microwave25 the door's marker set was mounted
turned by about 180° against microwave06 to microwave11 of the same day, whose object model both
share, which puts the handle 0.76 m from the hinge of a 0.41 m door; five recordings of the pliers
and one of the folding rule fail in the same way.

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

| Observations seen | Revolute, 268 motions of 11 objects | Prismatic, 147 motions of 5 objects |
| --- | --- | --- |
| 10 % of the excursion | 1.70 cm [8.91 cm] | 2.71 cm [11.4 cm] |
| 25 % | 0.86 cm [4.19 cm] | 2.22 cm [8.17 cm] |
| 50 % | 0.54 cm [1.74 cm] | 1.02 cm [6.29 cm] |
| all | 0.26 cm [0.71 cm] | 0.42 cm [1.17 cm] |

The largest distance along the rest of the motion, median over the motions, is 5.12 cm, 2.41 cm and
1.45 cm for revolute joints after 10 %, 25 % and 50 %, and 11.6 cm, 6.83 cm and 2.93 cm for
prismatic ones. After 10 %, the median distance is more than 5 cm for 23 % of the revolute and 32 %
of the prismatic motions; after 50 %, for 4 % and 16 %.

By object, the median distance after 10 % over the object's motions and the largest of them, and
the median for the fit of the whole motion:

| Object | Kind | Motions | After 10 %, median | Largest | Whole motion |
| --- | --- | --- | --- | --- | --- |
| cardboardbox | revolute | 26 | 0.4 cm | 2.5 cm | 0.13 cm |
| treasurebox | revolute | 26 | 0.8 cm | 3.5 cm | 0.16 cm |
| ikea | revolute | 16 | 1.2 cm | 6.1 cm | 0.25 cm |
| rubikscube | revolute | 27 | 1.3 cm | 12.6 cm | 0.18 cm |
| tripod | revolute | 20 | 1.9 cm | 11.1 cm | 0.35 cm |
| pliers | revolute | 20 | 2.0 cm | 12.7 cm | 0.19 cm |
| book | revolute | 25 | 2.2 cm | 8.9 cm | 0.44 cm |
| globe | revolute | 25 | 2.4 cm | 10.2 cm | 0.43 cm |
| microwave | revolute | 11 | 3.5 cm | 8.4 cm | 0.62 cm |
| laptop | revolute | 24 | 4.2 cm | 28.5 cm | 0.32 cm |
| foldingrule | revolute | 48 | 5.7 cm | 30.9 cm | 0.30 cm |
| ikeasmall | prismatic | 46 | 1.9 cm | 12.8 cm | 0.28 cm |
| cabinet | prismatic | 47 | 2.4 cm | 18.6 cm | 0.53 cm |
| ikea | prismatic | 16 | 2.5 cm | 16.8 cm | 0.56 cm |
| tripod | prismatic | 12 | 4.1 cm | 9.4 cm | 0.21 cm |
| clamp | prismatic | 26 | 9.2 cm | 20.3 cm | 0.52 cm |

### Time

A fit of a whole motion took a median of 0.26 s and at most 17.2 s, for a motion of 5,631
observations, with four fits running at once on a 12-core machine.

## How sure the fit is

The [uncertainty of a fit](articulation_estimation.md#how-sure-the-fit-is) is the covariance of its
screw axis. The experiment fits the same observations again with one noise level for the whole
dataset, 0.53 mm and 6.7 mrad (the median the full fits estimate), as a robot would assume for its
sensor, carries the covariance to the handle point that the fit predicts over the rest of the motion,
and adds the tracker noise of the pose the prediction starts from and of each recorded pose. For a
calibrated spread, the recorded handle lies within the region it predicts 68 % of the time, and within
the region of about two standard deviations 95 % of the time. The share of later observations in which
it does, averaged over the motions, the second region in brackets:

| Share of the excursion | Correlation from the errors | Correlation of the tracker | The same, with the model error |
| --- | --- | --- | --- |
| Revolute, 10 % | 17 % [30 %] | 25 % [42 %] | 58 % [69 %] |
| 25 % | 23 % [38 %] | 27 % [44 %] | 73 % [83 %] |
| 50 % | 25 % [42 %] | 27 % [45 %] | 80 % [88 %] |
| Prismatic, 10 % | 12 % [19 %] | 19 % [28 %] | 65 % [74 %] |
| 25 % | 21 % [34 %] | 32 % [44 %] | 74 % [83 %] |
| 50 % | 27 % [43 %] | 36 % [53 %] | 86 % [92 %] |

The covariance alone is several times too small for both kinds, whichever correlation it assumes: it
holds only what the tracker's noise explains, while a real joint is not an exact screw. Scaling it up
does not fix that for slides: no single factor brings them near 68 % at all three shares. The
experiment instead adds a *model error* to the spread of each predicted handle point, the same in every
direction, with a variance of $\sigma_0^2 + (s\,d)^2$ for a handle that has travelled $d$ past the
last fitted pose (`ScrewModelError`). Fitted to these coverages at the three shares, it is about
1 mm + 3.6 % of the travel for hinges, the play of a hinge growing with the lever, and 23.5 mm + 1.6 %
for slides, which a hand moves with wobble. With each object held out of the fit, the parameters
change little (hinges 0–2 mm and 2.8–4.7 %, slides 18–31 mm), and the coverage, pooled over the
predicted points, is 61 %, 77 % and 83 % [69 %, 86 % and 90 %] for hinges and 71 %, 80 % and 90 %
[79 %, 89 % and 95 %] for slides. It is too small early and too large late, and the 95 % region holds
less than it should: the errors have heavier tails than a normal distribution.

The tracker's own noise is measured where a part stands still for at least 4 s before it moves, in 12
revolute and 15 prismatic motions: correlated over a median of 0.18 s for positions and 0.20 s for
orientations, from how much less the means over one second vary than the single observations, which
`KnownErrorCorrelation.motion_capture_at_100_hz()` takes as 0.2 s. The correlation at lag one, which
`EstimatedErrorCorrelation` uses, suggests a median of 0.04 s on the 346 stretches of at least 1 s: it
misses the part of the noise that fades slowly. Means over one second still miss a little of that part
themselves.

## With a belief

A [belief about the joint](articulation_estimation.md#a-belief-about-the-joint) is made, as a twin
could make it, without the motion it is tested on:
- **from another recording**: the axis of the fit of another recording of the same joint, drawn at
  random among those whose child passes within 2 cm and 3° of this motion's first pose. Only then do
  both recordings have their marker sets in the same places: in microwave12 to microwave25 the door's
  marker set was mounted turned against the earlier recordings of the same day. Its spreads are how
  far two such recordings' axes lie apart, the median as the spread of a two-dimensional normal error:
  1.5° and 2.6 mm for hinges, 2.15° for slides, 1 mm per radian of pitch; a slide may turn by
  0.02 rad per meter, chosen from 0.02, 0.05, 0.15 and 0.5 with each object held out by how well
  the [sets of competing beliefs](#competing-beliefs) predict the handle;
- **off**: that axis turned by 5°, 10° or 20° and, for a hinge, moved by 2, 5 or 10 cm, held with the
  same spreads: as confident as a belief from another recording, but wrong;
- **wrong kind**: of the box around the part's mesh at the first pose, along its principal axes, the
  edge hinge for a slide, or the axis slide for a hinge, that starts the handle point moving most nearly
  as the other recording's axis does, with the same spreads.

Each fit of the observations up to a share of the excursion is refined with each belief, counted as
much as the motion capture's correlation time, 20 observations, with no further factor. These fits, and
the fit without a belief they are compared with, assume one noise level for the whole dataset, 0.53 mm
and 6.7 mrad. Of the motions, 257 revolute and 142 prismatic have another recording to take a belief
from. The distance between the predicted and the recorded handle, median [90th percentile], and the
share of motions more than 5 cm off, at 10 %, 25 % and 50 % of the excursion:

| Belief | 10 % | 25 % | 50 % |
| --- | --- | --- | --- |
| Revolute, none | 1.93 cm [9.0 cm] 25 % | 0.93 cm [4.5 cm] 9 % | 0.57 cm [1.8 cm] 6 % |
| from another recording | 0.65 cm [4.9 cm] 10 % | 0.61 cm [2.2 cm] 4 % | 0.44 cm [1.4 cm] 1 % |
| off, 5° and 2 cm | 1.36 cm [5.2 cm] 11 % | 0.84 cm [2.7 cm] 4 % | 0.52 cm [1.3 cm] 1 % |
| off, 10° and 5 cm | 2.40 cm [7.7 cm] 22 % | 1.14 cm [3.8 cm] 5 % | 0.63 cm [1.5 cm] 2 % |
| off, 20° and 10 cm | 3.94 cm [11.1 cm] 39 % | 1.33 cm [4.9 cm] 10 % | 0.63 cm [1.6 cm] 2 % |
| wrong kind | 6.82 cm [22.2 cm] 62 % | 1.66 cm [9.8 cm] 23 % | 0.69 cm [2.5 cm] 5 % |
| Prismatic, none | 2.62 cm [12.4 cm] 30 % | 1.88 cm [9.0 cm] 21 % | 0.94 cm [7.0 cm] 15 % |
| from another recording | 0.82 cm [4.0 cm] 7 % | 0.65 cm [3.5 cm] 7 % | 0.47 cm [2.4 cm] 6 % |
| off, 5° | 0.97 cm [4.0 cm] 6 % | 0.68 cm [2.4 cm] 6 % | 0.47 cm [2.2 cm] 6 % |
| off, 10° | 1.36 cm [4.1 cm] 7 % | 0.73 cm [2.1 cm] 6 % | 0.48 cm [2.6 cm] 6 % |
| off, 20° | 1.85 cm [5.2 cm] 11 % | 0.88 cm [3.4 cm] 7 % | 0.48 cm [2.5 cm] 6 % |
| wrong kind | 3.67 cm [13.2 cm] 39 % | 3.62 cm [10.4 cm] 35 % | 2.35 cm [6.8 cm] 17 % |

A belief from another recording cuts the early error to a third for both kinds. One as confident but
wrong costs a hinge more than having none at first, from 10° and 5 cm off, and helps a slide even
20° off, whose belief holds only its direction. A belief of the wrong kind harms most, a slide for its
whole motion: a single belief is only safe among alternatives the observations can choose from.

## Competing beliefs

[Competing beliefs](articulation_estimation.md#competing-beliefs) make a belief safe. Each set holds one
of the beliefs above, favored at even odds against all alternatives together, and as alternatives the
twelve hinges along the edges of the box around the part's mesh and the three slides along its axes, the
rest of the odds shared equally. Their spreads are how far the nearest edge or axis lies from the
joints: 3.9° and 1.75 cm for hinges, 3.6° for slides. Every hypothesis counts its belief as much as the
motion capture's correlation time at the stride it fits, 0.2 s, and weighs the errors by the tracker's
noise together with `RBODataset.model_error`, how far the joints stray from a screw: the errors of fits
of whole motions of at least 4 s have a median of 0.96 mm and 13 mrad and stay correlated for about
0.5 s, which leaves 0.8 mm and 11 mrad beyond the tracker's noise. One model error serves both kinds,
as the hypotheses' evidence only compares under one weighting; leaving out the motions of any one object
changes its long-run variance by at most 18 %. The set is updated every 10 observations, at 10 Hz, as the
motion arrives, and its most probable hypothesis predicts the handle from the latest observation. The
distance, median [90th percentile] and the share more than 5 cm off, with the favored belief alone and
in its set, then how often the set's most probable hypothesis is of the right kind and the favored
belief's median probability, at 10 %, 25 % and 50 % of the excursion:

| Favored belief | | 10 % | 25 % | 50 % |
| --- | --- | --- | --- | --- |
| Revolute, none | | 1.93 cm [9.0 cm] 25 % | 0.93 cm [4.5 cm] 9 % | 0.57 cm [1.8 cm] 6 % |
| from another recording | alone | 0.65 cm [4.9 cm] 10 % | 0.61 cm [2.2 cm] 4 % | 0.44 cm [1.4 cm] 1 % |
| | set | 0.57 cm [4.8 cm] 9 % | 0.51 cm [2.2 cm] 4 % | 0.46 cm [1.3 cm] 2 % |
| | kind, probability | 99 %, 0.96 | 100 %, 0.99 | 100 %, 1.00 |
| off, 5° and 2 cm | alone | 1.36 cm [5.2 cm] 11 % | 0.84 cm [2.7 cm] 4 % | 0.52 cm [1.3 cm] 1 % |
| | set | 1.34 cm [4.8 cm] 9 % | 0.90 cm [2.6 cm] 4 % | 0.65 cm [1.4 cm] 2 % |
| | kind, probability | 99 %, 0.87 | 100 %, 0.48 | 100 %, 0.01 |
| off, 10° and 5 cm | alone | 2.40 cm [7.7 cm] 22 % | 1.14 cm [3.8 cm] 5 % | 0.63 cm [1.5 cm] 2 % |
| | set | 1.81 cm [6.9 cm] 17 % | 1.01 cm [3.8 cm] 5 % | 0.69 cm [1.6 cm] 2 % |
| | kind, probability | 98 %, 0.05 | 100 %, 0.00 | 100 %, 0.00 |
| off, 20° and 10 cm | alone | 3.94 cm [11.1 cm] 39 % | 1.33 cm [4.9 cm] 10 % | 0.63 cm [1.6 cm] 2 % |
| | set | 1.90 cm [10.7 cm] 24 % | 1.04 cm [4.6 cm] 9 % | 0.66 cm [1.7 cm] 2 % |
| | kind, probability | 97 %, 0.00 | 100 %, 0.00 | 100 %, 0.00 |
| wrong kind | alone | 6.82 cm [22.2 cm] 62 % | 1.66 cm [9.8 cm] 23 % | 0.69 cm [2.5 cm] 5 % |
| | set | 1.90 cm [11.4 cm] 25 % | 1.03 cm [4.5 cm] 9 % | 0.68 cm [1.7 cm] 2 % |
| | kind, probability | 88 %, 0.00 | 98 %, 0.00 | 99 %, 0.00 |
| Prismatic, none | | 2.62 cm [12.4 cm] 30 % | 1.88 cm [9.0 cm] 21 % | 0.94 cm [7.0 cm] 15 % |
| from another recording | alone | 0.82 cm [4.0 cm] 7 % | 0.65 cm [3.5 cm] 7 % | 0.47 cm [2.4 cm] 6 % |
| | set | 0.81 cm [3.6 cm] 7 % | 0.52 cm [1.9 cm] 6 % | 0.44 cm [1.8 cm] 3 % |
| | kind, probability | 79 %, 0.93 | 92 %, 0.96 | 96 %, 0.97 |
| off, 5° | alone | 0.97 cm [4.0 cm] 6 % | 0.68 cm [2.4 cm] 6 % | 0.47 cm [2.2 cm] 6 % |
| | set | 0.96 cm [3.7 cm] 7 % | 0.58 cm [2.0 cm] 6 % | 0.47 cm [1.7 cm] 3 % |
| | kind, probability | 80 %, 0.88 | 92 %, 0.86 | 96 %, 0.80 |
| off, 10° | alone | 1.36 cm [4.1 cm] 7 % | 0.73 cm [2.1 cm] 6 % | 0.48 cm [2.6 cm] 6 % |
| | set | 1.35 cm [4.0 cm] 8 % | 0.78 cm [2.3 cm] 6 % | 0.52 cm [2.0 cm] 3 % |
| | kind, probability | 79 %, 0.80 | 93 %, 0.40 | 96 %, 0.09 |
| off, 20° | alone | 1.85 cm [5.2 cm] 11 % | 0.88 cm [3.4 cm] 7 % | 0.48 cm [2.5 cm] 6 % |
| | set | 1.31 cm [4.3 cm] 10 % | 0.59 cm [2.9 cm] 6 % | 0.47 cm [1.7 cm] 3 % |
| | kind, probability | 78 %, 0.18 | 92 %, 0.00 | 96 %, 0.00 |
| wrong kind | alone | 3.67 cm [13.2 cm] 39 % | 3.62 cm [10.4 cm] 35 % | 2.35 cm [6.8 cm] 17 % |
| | set | 1.12 cm [6.7 cm] 12 % | 0.57 cm [3.4 cm] 7 % | 0.47 cm [1.7 cm] 3 % |
| | kind, probability | 68 %, 0.00 | 90 %, 0.00 | 96 %, 0.00 |

A set gives up a belief the observations contradict: one of the wrong kind or 10° off ends with a
probability near zero, and the set predicts the handle from its alternatives, the wrong kind's 6.82 cm
for hinges becoming 1.90 cm and 3.67 cm for slides 1.12 cm. A right belief does as well in its set as
alone, or better: 0.57 cm instead of 0.65 cm for hinges and 0.81 cm instead of 0.82 cm for slides at a
tenth of the excursion, with a shorter tail.

Slides remain the harder kind. The set picks a slide in 78–80 % of them at a tenth of the excursion and
92–96 % from a quarter on. In the slides where a set favoring the other recording picks a hinge with the
tracker's noise alone, the part has turned: a median of 2.2° by a tenth of the excursion, against 0.9°
for the slides it gets right, while the screw of the whole motion turns it
only 0.13° over the same distance. The early turn is a hand's wobble that later reverts, and an edge
hinge of the box reproduces it; over that stretch the poses cannot tell the two apart, only a longer
or deliberate pull can.

Without the model error, the tracker's noise alone, a set picks a slide in only 65–70 % of the slides at
a tenth and 88–90 % at half of the excursion, as each hypothesis counts the wobble as evidence, and a
right belief costs 0.80 cm instead of 0.65 cm for hinges and 1.09 cm instead of 0.82 cm for slides. The
model error has a price for hinges favored as slides: the set gives that belief up more slowly, and picks
a hinge in 88 % of them at a tenth of the excursion instead of 98 %.

How well the probabilities are calibrated, as the Brier score of the probability of the joint's true
kind, at 10 %, 25 % and 50 % of the excursion over all sets (lower is better, zero is a certain right
answer), and the share of the recorded handles within the 68 % and 95 % regions of the set's spread, the
hypotheses' handle spreads weighed by their probabilities, each with its kind's
`ScrewModelError.measured_on_rbo`:

| | Brier score | Revolute, 68 % / 95 % | Prismatic, 68 % / 95 % |
| --- | --- | --- | --- |
| model error | 0.092 / 0.032 / 0.013 | 0.69 / 0.80, 0.76 / 0.86, 0.83 / 0.92 | 0.81 / 0.84, 0.92 / 0.93, 0.96 / 0.98 |
| tracker's noise alone | 0.112 / 0.075 / 0.042 | 0.61 / 0.71, 0.73 / 0.83, 0.82 / 0.90 | 0.71 / 0.74, 0.82 / 0.84, 0.89 / 0.91 |

Both are still too sure early: of the slides whose kind the set is at least 90 % sure of at a tenth of
the excursion, it is right for 78 %, and the 95 % region holds 80 % of the hinges' handles there.

Two choices were checked on the recorded evidence of every hypothesis. Splitting the alternatives' odds
by kind, half to the three slides and half to the twelve hinges, changes how often the set picks the
right kind by at most 6 points, up for slides and down for hinges, and is not used. Choosing the favored
belief's odds among 0.1 to 0.9 by the mean handle distance with each object held out picks 0.3 for every
object, which moves that distance by at most 0.07 cm from even odds; without the model error it picks
0.9, with as little effect.

An update of a set of 16 took a median of 40 ms, 72 ms at the 90th percentile, 109 ms at the 99th and at
most 194 ms, with three motions running at once; 1.8 % of the updates took longer than the 100 ms
between two updates at 10 Hz.

## Running it

The experiment lives in the `experiments` package, in `experiments.articulation_estimation`. It
downloads what it needs from the dataset's Zenodo record into the given directory on first use and
keeps only the poses of each recording and the object models, about 470 MB for all of them:

```bash
python -m experiments.articulation_estimation.runner \
    --directory <data directory> --output results.json --processes 3
```

It needs about 10 GB of memory with 3 processes and takes about 20 minutes with them.

`--objects microwave cabinet` limits it to some objects. The results hold, for every joint motion,
how well the fit of the whole motion predicts its handle, the noise estimated for it, the tracker's
noise where the part stood still, and the fits of the observations up to
10 %, 25 % and 50 % of its excursion with how often their spread holds the recorded handle, and with
each belief, and the sets of competing beliefs.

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
hundreds. All 435 motions, measured before the 20 with a misplaced mesh were left out, with six fits
running at once on a 12-core machine:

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
