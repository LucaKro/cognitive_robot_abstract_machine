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

| Observations seen | Revolute, 269 motions of 11 objects | Prismatic, 147 motions of 5 objects |
| --- | --- | --- |
| 10 % of the excursion | 1.73 cm [8.90 cm] | 2.63 cm [11.4 cm] |
| 25 % | 0.85 cm [4.17 cm] | 2.22 cm [8.17 cm] |
| 50 % | 0.54 cm [1.65 cm] | 1.01 cm [6.29 cm] |
| all | 0.26 cm [0.71 cm] | 0.42 cm [1.17 cm] |

The largest distance along the rest of the motion, median over the motions, is 5.16 cm, 2.39 cm and
1.44 cm for revolute joints after 10 %, 25 % and 50 %, and 11.6 cm, 6.83 cm and 2.87 cm for
prismatic ones. After 10 %, the median distance is more than 5 cm for 23 % of the revolute and 31 %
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
| foldingrule | revolute | 49 | 5.7 cm | 30.9 cm | 0.29 cm |
| ikeasmall | prismatic | 46 | 1.9 cm | 12.8 cm | 0.28 cm |
| cabinet | prismatic | 47 | 2.2 cm | 18.6 cm | 0.53 cm |
| ikea | prismatic | 16 | 2.5 cm | 16.8 cm | 0.57 cm |
| tripod | prismatic | 12 | 4.1 cm | 9.4 cm | 0.21 cm |
| clamp | prismatic | 26 | 9.2 cm | 20.3 cm | 0.52 cm |

### Time

A fit of a whole motion took a median of 0.19 s and at most 10.7 s, for a motion of 5,631
observations, with three fits running at once on a 4-core machine.

## How sure the fit is

The [uncertainty of a fit](articulation_estimation.md#how-sure-the-fit-is) is the covariance of its screw
axis. The experiment fits the same observations again with one noise level for the whole dataset, 0.53 mm
and 6.7 mrad (near the median the full fits estimate, 0.56 mm and 6.7 mrad), as a robot would assume for
its sensor, carries the covariance to the handle point that the fit predicts over the rest of the motion,
and adds the tracker noise of the pose the prediction starts from and of each recorded pose. For a
calibrated spread, the recorded handle lies within the region it predicts 68 % of the time, and within
the region of about two standard deviations 95 % of the time. The share of later observations in which it
does, averaged over the motions, the second region in brackets:

| Share of the excursion | Correlation from the errors | Correlation of the tracker | The same, with the model error |
| --- | --- | --- | --- |
| Revolute, 10 % | 17 % [30 %] | 25 % [42 %] | 58 % [69 %] |
| 25 % | 23 % [38 %] | 27 % [45 %] | 73 % [83 %] |
| 50 % | 25 % [42 %] | 27 % [45 %] | 81 % [88 %] |
| Prismatic, 10 % | 12 % [19 %] | 19 % [28 %] | 65 % [74 %] |
| 25 % | 21 % [34 %] | 32 % [44 %] | 74 % [83 %] |
| 50 % | 27 % [44 %] | 36 % [54 %] | 87 % [92 %] |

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
and 6.7 mrad. Of the motions, 258 revolute and 142 prismatic have another recording to take a belief
from. The distance between the predicted and the recorded handle, median [90th percentile], and the
share of motions more than 5 cm off, at 10 %, 25 % and 50 % of the excursion:

| Belief | 10 % | 25 % | 50 % |
| --- | --- | --- | --- |
| Revolute, none | 1.91 cm [9.0 cm] 24 % | 0.94 cm [4.5 cm] 9 % | 0.56 cm [1.9 cm] 6 % |
| from another recording | 0.64 cm [4.9 cm] 10 % | 0.61 cm [2.2 cm] 4 % | 0.45 cm [1.4 cm] 1 % |
| off, 5° and 2 cm | 1.36 cm [5.2 cm] 11 % | 0.84 cm [2.6 cm] 4 % | 0.52 cm [1.3 cm] 1 % |
| off, 10° and 5 cm | 2.43 cm [7.7 cm] 22 % | 1.15 cm [3.7 cm] 5 % | 0.63 cm [1.5 cm] 2 % |
| off, 20° and 10 cm | 3.97 cm [11.1 cm] 39 % | 1.34 cm [5.1 cm] 10 % | 0.63 cm [1.6 cm] 2 % |
| wrong kind | 6.99 cm [22.7 cm] 63 % | 1.90 cm [11.7 cm] 26 % | 0.72 cm [2.5 cm] 5 % |
| Prismatic, none | 2.62 cm [12.4 cm] 30 % | 1.88 cm [9.0 cm] 21 % | 0.94 cm [6.5 cm] 15 % |
| from another recording | 0.82 cm [3.7 cm] 7 % | 0.65 cm [2.0 cm] 6 % | 0.47 cm [2.4 cm] 6 % |
| off, 5° | 0.95 cm [3.9 cm] 8 % | 0.68 cm [2.1 cm] 6 % | 0.47 cm [2.4 cm] 6 % |
| off, 10° | 1.36 cm [4.0 cm] 6 % | 0.73 cm [2.0 cm] 6 % | 0.48 cm [2.4 cm] 6 % |
| off, 20° | 1.76 cm [5.2 cm] 11 % | 0.83 cm [2.6 cm] 6 % | 0.48 cm [2.5 cm] 6 % |
| wrong kind | 3.59 cm [13.2 cm] 38 % | 3.33 cm [10.4 cm] 33 % | 2.36 cm [6.8 cm] 17 % |

A belief from another recording cuts the early error to a third for both kinds. One as confident but
wrong costs a hinge more than having none at first, from 10° and 5 cm off, and helps a slide even
20° off, whose belief holds only its direction. A belief of the wrong kind harms most, a slide for its
whole motion: a single belief is only safe among alternatives the observations can choose from.

## Competing beliefs

[Competing beliefs](articulation_estimation.md#competing-beliefs) make a belief safe. Each set holds one
of the beliefs above, favored at even odds against all alternatives together rather than at the
estimator's default of 0.2, and as alternatives the
twelve hinges along the edges of the box around the part's mesh and the three slides along its axes, the
rest of the odds shared equally. Their spreads are how far the nearest edge or axis lies from the
joints: 3.9° and 1.75 cm for hinges, 3.6° for slides. Every hypothesis counts its belief as much as the
motion capture's correlation time at the stride it fits, 0.2 s, and weighs the errors by the tracker's
noise together with `RBODataset.model_error`, how far the joints stray from a screw. It is measured on
the errors of fits of whole motions of at least 4 s, a median of 0.96 mm and 13 mrad per axis that stay
correlated for about 0.45 s. A fit absorbs part of any error into its axis and its positions, so these
errors understate the error that made them: simulated on the fitted motions with the tracker's noise, an
error of 1.05 mm and 14 mrad per axis whose correlation decays over about 0.7 s leaves errors as large
and as long correlated as the recorded ones. One model error serves both kinds, as the hypotheses'
evidence only compares under one weighting. The set is updated every 10 observations, at 10 Hz, as the
motion arrives, and its most probable hypothesis predicts the handle from the latest observation. The
distance, median [90th percentile] and the share more than 5 cm off, with the favored belief alone and
in its set, then how often the set's most probable hypothesis is of the right kind and the favored
belief's median probability, at 10 %, 25 % and 50 % of the excursion:

| Favored belief | | 10 % | 25 % | 50 % |
| --- | --- | --- | --- | --- |
| Revolute, none | | 1.91 cm [9.0 cm] 24 % | 0.94 cm [4.5 cm] 9 % | 0.56 cm [1.9 cm] 6 % |
| from another recording | alone | 0.64 cm [4.9 cm] 10 % | 0.61 cm [2.2 cm] 4 % | 0.45 cm [1.4 cm] 1 % |
| | set | 0.56 cm [1.9 cm] 6 % | 0.52 cm [1.6 cm] 3 % | 0.45 cm [1.3 cm] 1 % |
| | kind, probability | 98 %, 0.92 | 99 %, 0.99 | 100 %, 1.00 |
| off, 5° and 2 cm | alone | 1.36 cm [5.2 cm] 11 % | 0.84 cm [2.6 cm] 4 % | 0.52 cm [1.3 cm] 1 % |
| | set | 1.46 cm [4.6 cm] 7 % | 1.11 cm [2.8 cm] 3 % | 0.77 cm [1.7 cm] 1 % |
| | kind, probability | 98 %, 0.90 | 99 %, 0.91 | 100 %, 0.60 |
| off, 10° and 5 cm | alone | 2.43 cm [7.7 cm] 22 % | 1.15 cm [3.7 cm] 5 % | 0.63 cm [1.5 cm] 2 % |
| | set | 2.29 cm [6.9 cm] 20 % | 1.22 cm [4.1 cm] 7 % | 0.73 cm [2.3 cm] 2 % |
| | kind, probability | 98 %, 0.66 | 99 %, 0.01 | 100 %, 0.00 |
| off, 20° and 10 cm | alone | 3.97 cm [11.1 cm] 39 % | 1.34 cm [5.1 cm] 10 % | 0.63 cm [1.6 cm] 2 % |
| | set | 2.41 cm [12.7 cm] 29 % | 1.26 cm [5.4 cm] 12 % | 0.73 cm [2.8 cm] 3 % |
| | kind, probability | 94 %, 0.09 | 98 %, 0.00 | 100 %, 0.00 |
| wrong kind | alone | 6.99 cm [22.7 cm] 63 % | 1.90 cm [11.7 cm] 26 % | 0.72 cm [2.5 cm] 5 % |
| | set | 3.50 cm [16.1 cm] 39 % | 1.29 cm [7.3 cm] 16 % | 0.73 cm [3.0 cm] 4 % |
| | kind, probability | 58 %, 0.15 | 88 %, 0.00 | 96 %, 0.00 |
| Prismatic, none | | 2.62 cm [12.4 cm] 30 % | 1.88 cm [9.0 cm] 21 % | 0.94 cm [6.5 cm] 15 % |
| from another recording | alone | 0.82 cm [3.7 cm] 7 % | 0.65 cm [2.0 cm] 6 % | 0.47 cm [2.4 cm] 6 % |
| | set | 0.69 cm [2.9 cm] 4 % | 0.48 cm [1.8 cm] 6 % | 0.44 cm [1.7 cm] 2 % |
| | kind, probability | 89 %, 0.92 | 96 %, 0.95 | 99 %, 0.96 |
| off, 5° | alone | 0.95 cm [3.9 cm] 8 % | 0.68 cm [2.1 cm] 6 % | 0.47 cm [2.4 cm] 6 % |
| | set | 1.02 cm [3.3 cm] 4 % | 0.70 cm [1.9 cm] 5 % | 0.54 cm [1.7 cm] 2 % |
| | kind, probability | 89 %, 0.90 | 96 %, 0.92 | 99 %, 0.90 |
| off, 10° | alone | 1.36 cm [4.0 cm] 6 % | 0.73 cm [2.0 cm] 6 % | 0.48 cm [2.4 cm] 6 % |
| | set | 1.38 cm [3.7 cm] 5 % | 0.95 cm [2.3 cm] 5 % | 0.68 cm [1.9 cm] 2 % |
| | kind, probability | 89 %, 0.87 | 96 %, 0.84 | 99 %, 0.51 |
| off, 20° | alone | 1.76 cm [5.2 cm] 11 % | 0.83 cm [2.6 cm] 6 % | 0.48 cm [2.5 cm] 6 % |
| | set | 1.74 cm [5.1 cm] 11 % | 0.88 cm [3.2 cm] 5 % | 0.55 cm [1.9 cm] 2 % |
| | kind, probability | 90 %, 0.79 | 96 %, 0.09 | 99 %, 0.00 |
| wrong kind | alone | 3.59 cm [13.2 cm] 38 % | 3.33 cm [10.4 cm] 33 % | 2.36 cm [6.8 cm] 17 % |
| | set | 1.34 cm [6.7 cm] 15 % | 0.74 cm [3.8 cm] 7 % | 0.52 cm [1.8 cm] 2 % |
| | kind, probability | 65 %, 0.04 | 91 %, 0.00 | 98 %, 0.00 |

A set gives up a belief the observations contradict: one of the wrong kind ends with a probability
near zero by a quarter of the excursion, one 20° off by half, and the set predicts the handle from its
alternatives, the wrong kind's 6.99 cm for hinges becoming 3.50 cm and 3.59 cm for slides 1.34 cm at a
tenth of the excursion. A right belief does better in its set than alone: 0.56 cm instead of 0.64 cm for
hinges and 0.69 cm instead of 0.82 cm for slides at a tenth of the excursion, with a shorter tail.

Slides remain the harder kind. The set picks a slide in 89–90 % of them at a tenth of the excursion and
96 % from a quarter on, and in 65 % at a tenth when it favors a hinge. In the slides where a set favoring
the other recording picks a hinge with the tracker's noise alone, the part has turned, as measured before
a set shared one error correlation: a median of 2.2° by a tenth of the excursion, against 0.9° for the
slides it gets right, while the screw of the whole motion turns it only 0.13° over the same distance. The
early turn is a hand's wobble that later reverts, and an edge hinge of the box reproduces it; over that
stretch the poses cannot tell the two apart, only a longer or deliberate pull can.

Without the model error, the tracker's noise alone, a set picks a slide in only 65–70 % of the slides at
a tenth and 88–90 % at half of the excursion, as each hypothesis counts the wobble as evidence, and a set
with a right belief costs 0.81 cm instead of 0.56 cm for hinges and 1.09 cm instead of 0.69 cm for
slides. The model error has a price for hinges favored as slides or off: the set gives that belief up
more slowly, picks a hinge in 58 % of the hinges favored as slides at a tenth of the excursion instead of
98 %, and its most probable hypothesis predicts their handle 3.50 cm off instead of 1.59 cm. The set
gives the right kind a median probability of 0.76 there, a mean of 0.63, but is too sure of its picks: of
those it gives 0.7 to 0.9, 45 % are right, and of those it gives at least 0.9, 76 %. The hypotheses'
errors weighed by their probabilities are a median 3.64 cm, a bound on the error of their weighed mean,
and the spread of the mixture holds 69 % of these handles in its 68 % region and 80 % in its 95 % region.

How well the probabilities are calibrated, as the Brier score of the probability of the joint's true
kind, at 10 %, 25 % and 50 % of the excursion over all sets (lower is better, zero is a certain right
answer), and the share of the recorded handles within the 68 % and 95 % regions of the set's spread, the
hypotheses' handle spreads weighed by their probabilities, each with its kind's
`ScrewModelError.measured_on_rbo`:

| | Brier score | Revolute, 68 % / 95 % | Prismatic, 68 % / 95 % |
| --- | --- | --- | --- |
| model error | 0.090 / 0.029 / 0.008 | 0.76 / 0.86, 0.78 / 0.88, 0.83 / 0.92 | 0.87 / 0.92, 0.95 / 0.97, 0.97 / 0.99 |
| tracker's noise alone | 0.112 / 0.075 / 0.042 | 0.60 / 0.71, 0.74 / 0.83, 0.82 / 0.90 | 0.71 / 0.74, 0.82 / 0.84, 0.89 / 0.91 |

Of the sets at least 90 % sure of the kind they pick, the pick is right for 91 %, 98 % and 99 % of the
slides (461 of 505 at a tenth of the excursion) and 97 %, 99 % and 100 % of the hinges. These shares
hold for this experiment's mix of favored beliefs, four of five of the right kind. By the favored
belief, which does not depend on the mix:

| Favored belief | Revolute | Prismatic |
| --- | --- | --- |
| from another recording | 100 / 100 / 100 % (222 at 10 %) | 93 / 99 / 99 % (117) |
| off, all three offsets | 100 / 99 / 100 % (611) | 94 / 98 / 99 % (340) |
| wrong kind | 76 / 96 / 99 % (135) | 71 / 96 / 99 % (48) |

```{warning}
The set is still too sure at the start. At a tenth of the excursion it picks the wrong kind for 9 % of
the slides and 3 % of the hinges it is at least 90 % sure of, for a quarter of both when the favored
belief is of the wrong kind. Its spread is too narrow there too: the 95 % region holds 86 % of the
hinges' handles and 92 % of the slides', and the 68 % region 87 % of the slides', more than it should,
while their 95 % region holds too few: the slides' errors have heavy tails.
```

A second measurement of the model error disagrees for position. Each motion fitted with a gap of 0.5–4 s
and predicted into it from both edges leaves position errors that grow over about 0.7 s and level off,
fitted as 2.5 mm per axis, leaving out the folding rule, which is a chain of hinges rather than one
joint. On simulated motions this measurement reads a true 2.5 mm as 2.4 mm but a true 0.8 mm as 1.6 mm,
so it does not match an error that leaves the recorded residuals. It reads a known orientation error too
low and is not used for orientation. A smooth deviation from a screw over the joint's travel, which a fit
of the whole motion absorbs, would explain the difference: in the gaps, the position error at the same
lag under 1.2 s grows with the handle's travel, and a cubic in the joint value explains a median 14 % of
the residual variance of the recorded whole-motion fits against 9 % in the simulated ones. Weighing the
errors by the gap's larger error made the choice of kind worse, measured before a set shared one error
correlation: a Brier score of 0.122 / 0.061 / 0.022, and right for 56 % of the slides the set is at least
90 % sure of at a tenth of the excursion.

Three choices were checked on the recorded evidence of every hypothesis. Splitting the alternatives' odds
by kind, half to the three slides and half to the twelve hinges, changes how often the set picks the
right kind by at most 5 points, up for slides and down for hinges, and is not used. Choosing the favored
belief's odds among 0.1 to 0.9 by the mean handle distance with each object held out picks 0.2 for 11 of
the 14 objects, 0.3 for two and 0.4 for one. That lowers the distance over the other objects by at most
0.04 cm from even odds, and changes it for the held-out object by -0.17 cm to 0.37 cm, 1.90 cm over all
objects either way.
Giving the favored belief's kind as much of the odds as the favored beliefs of the other objects are of
the right kind, 80 % in this experiment, where four of the five favored beliefs of each motion are, leaves
the sets at least 90 % sure right about as often over both kinds, 94 % against 95 % at a tenth of the
excursion, and is not
used, as that share is set by the experiment's mix and says nothing of a real belief's.

The estimator trusts a favored belief at 0.2 unless told otherwise, the odds the held-out choice above
picks for 11 of the 14 objects. Like that choice, it is set by this experiment's mix, four of five favored
beliefs of the right kind, and says nothing of how often a real belief is right; on the held-out objects
it predicts the handle no better than even odds.

```{note}
An analytic simulation of a robot opening doors, drawers and flaps, not in the repository, favored 0.35.
```

The odds the set does use depend on the alternatives as well: as the favored belief's even odds are
shared with twelve hinges and three slides, a favored hinge's kind starts at 90 % and a favored slide's
at 60 %. That split is set by how many alternatives of each kind the part's box offers, not measured,
the same objection as against the odds above; it is kept, and the probabilities early in a motion carry
it.

An update of a set of 16 took a median of 34 ms, 51 ms at the 90th percentile, 80 ms at the 99th and at
most 180 ms, with three motions running at once on a 4-core machine; 0.2 % of the updates took longer
than the 100 ms between two updates at 10 Hz.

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
