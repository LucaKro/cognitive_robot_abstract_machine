---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.16.4
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# Estimating connections from observed poses

A robot that opens a door, a drawer or a jar it has never seen does not know in advance whether the
part turns on a hinge, slides or screws, nor where its axis lies. It can observe the part's pose while
the part moves, for example with a camera tracking a marker on it. The `articulation_estimation`
package turns such observations into a [screw axis connection](screw_axis_connections.md).

{cite:t}`sturm2011probabilistic` fit each kind of joint separately and then choose among them. This
package fits one motion instead: the child moves along a screw axis, turning about a line and sliding
along it in proportion. A hinge turns without sliding, a drawer slides without turning and a lid does
both, so one fit describes all three, and deciding which kind of connection the motion is is left to
a later step.

## Observing a door

The poses below are those of a door, observed fifteen times while it swings open by 70 degrees. Each
observed position is off by about a millimeter and each orientation by about a quarter of a degree, as
with a good motion tracker:

```{code-cell} ipython3
:tags: [hide-input]

import numpy as np
import plotly.graph_objects as go
from IPython.display import HTML
from scipy.spatial.transform import Rotation

from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix3Dimensional, ScrewAxis, Vector3Dimensional
from semantic_digital_twin.articulation_estimation.fits import (
    ScrewMotionFit,
    ScrewMotionParameters,
)
from semantic_digital_twin.articulation_estimation.observations import (
    ObservationNoise,
    PoseObservations,
)
from semantic_digital_twin.articulation_estimation.hypotheses import (
    ScrewMotionHypotheses,
    ScrewMotionHypothesis,
)
from semantic_digital_twin.articulation_estimation.priors import ArticulationPrior
from semantic_digital_twin.articulation_estimation.uncertainty import (
    EstimatedErrorCorrelation,
    KnownErrorCorrelation,
    ModelError,
)
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import ScrewAxisConnection
from semantic_digital_twin.world_description.world_entity import Body


def observed_poses(
    *,
    screw_axis,
    positions: np.ndarray,
    parent_T_connection: HomogeneousTransformationMatrix3Dimensional,
    connection_T_child: HomogeneousTransformationMatrix3Dimensional,
    noise: ObservationNoise,
    seed: int,
) -> np.ndarray:
    world = World()
    parent = Body(name=PrefixedName(name="parent"))
    child = Body(name=PrefixedName(name="child"))
    with world.modify_world():
        connection = ScrewAxisConnection.create_with_dofs(
            world=world,
            parent=parent,
            child=child,
            parent_T_connection_expression=parent_T_connection,
            connection_T_child_expression=connection_T_child,
            screw_axis=screw_axis,
        )
        world.add_connection(connection=connection)
    poses = []
    for position in positions:
        connection.position = position
        poses.append(world.compute_forward_kinematics_np(root=parent, tip=child))
    poses = np.stack(poses)
    random_numbers = np.random.default_rng(seed)
    poses[:, :3, 3] += random_numbers.normal(
        scale=noise.position_standard_deviation, size=(len(poses), 3)
    )
    poses[:, :3, :3] = (
        Rotation.from_matrix(poses[:, :3, :3])
        * Rotation.from_rotvec(
            random_numbers.normal(
                scale=noise.orientation_standard_deviations, size=(len(poses), 3)
            )
        )
    ).as_matrix()
    return poses


tracker_noise = ObservationNoise.isotropic(
    position_standard_deviation=0.001, orientation_standard_deviation=0.005
)
door_poses = observed_poses(
    screw_axis=ScrewAxisConnection.create_revolute_screw_axis(axis=Vector3Dimensional.Z()),
    positions=np.linspace(0.0, np.radians(70), 15),
    parent_T_connection=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(x=0.3, y=-0.4, z=0.9),
    connection_T_child=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(x=0.4, y=0.02),
    noise=tracker_noise,
    seed=0,
)
```

`PoseObservations` holds the observed poses of the door relative to its cabinet, in the order they were
observed. `ObservationNoise` states how far an observed pose may lie from the true one, as standard
deviations: one for each coordinate of the position, and one for the orientation about each axis of the
door's frame, here the same about all three. The fit has to be told the noise: without it, a millimeter
of wobble could be taken as a motion, or a real motion as wobble.

An infinite orientation standard deviation marks an axis whose orientation is not observed. A robot that
holds a handle in a grasp that turns freely about the handle's bar reports the gripper's orientation, not
the handle's, about that axis; leaving it unobserved keeps the fit from reading the gripper's orientation
as the door's. The positions and the other axes still pin down the motion.

A robot without a wrist force-torque sensor can still observe the handle rather than its own command:
`DeflectionCorrection` takes the gripper's poses from the kinematics and the wrench estimated at the
grasp, for example from joint efforts, and takes out how far the grasp gives under that wrench. It takes
`WrenchesOnHandle`, the wrench the gripper exerts on the handle with its torque about the gripper's
origin; an effort estimate gives the opposite, the wrench on the gripper, which
`WrenchesOnHandle.from_wrenches_on_gripper` turns around. Its
`HandleObservations` carry the noise, error correlation and model error a hypothesis weighs them by: the
wrench's noise spreads each observation, while its bias offsets a whole run alike and is a model error
of the run. The grasp's play is taken up along the force and taken out with the deflection; under a force
no larger than its noise, its direction is uncertain. The kinematic poses alone echo what the robot was commanded to do, so a
door the robot pushes along a straight line looks like a slide in them.

```{code-cell} ipython3
door_fit = ScrewMotionFit.fit(
    observations=PoseObservations(parent_T_child_stack=door_poses), noise=tracker_noise
)
```

The fit holds the motion as a `ScrewAxis` in the cabinet's frame, and the position of the door at each
observation. The screw axis gives the line the door turns about and how far the door advances along it
per radian, as the page
[Rates of motion](https://cram2.github.io/cognitive_robot_abstract_machine/krrood_spatial_math/rates_of_motion.html)
explains:

```{code-cell} ipython3
screw_axis = door_fit.screw_axis
print("axis direction:", np.round(screw_axis.unit_direction[:3].to_list(), 3))
print("axis point:", np.round(screw_axis.axis_point_closest_to_origin[:3].to_list(), 3))
print("advance per radian in mm:", round(1000 * float(screw_axis.translation_per_radian), 2))
print("opening angle in degrees:", np.degrees(door_fit.positions[-1]).round(1))
```

The axis point is the point of the axis closest to the cabinet's origin, so the hinge is the vertical
line through $(0.3, -0.4)$. The door advances along it by a fraction of a millimeter per radian. That is
noise: the fit describes the motion it sees and does not round it to a hinge.

The figure shows the observed origins of the door, the hinge the fit found, and the path the fit
predicts between the observations. Drag it to look at it from another side:

```{code-cell} ipython3
:tags: [hide-input]


def fit_figure(fit: ScrewMotionFit, title: str) -> go.Figure:
    observed = fit.observations.parent_T_child_stack[:, :3, 3]
    swept = ScrewMotionParameters(
        reference_parent_T_child=fit.reference_parent_T_child,
        positions=np.linspace(fit.positions[0], fit.positions[-1], 100),
        screw_axis_entries=fit.screw_axis.to_np(),
    ).predicted_parent_T_child_stack[:, :3, 3]
    direction = np.array(fit.screw_axis.unit_direction[:3].to_list())
    axis_point = (
        np.array(fit.screw_axis.axis_point_closest_to_origin[:3].to_list())
        if fit.screw_axis.turns_body()
        else observed[0]
    )
    axis_point = axis_point + direction * np.dot(observed.mean(axis=0) - axis_point, direction)
    axis_ends = np.stack([axis_point - 0.3 * direction, axis_point + 0.3 * direction])
    figure = go.Figure(
        [
            go.Scatter3d(
                x=observed[:, 0],
                y=observed[:, 1],
                z=observed[:, 2],
                mode="markers",
                marker={"size": 4},
                name="observed origin of the child",
            ),
            go.Scatter3d(
                x=swept[:, 0],
                y=swept[:, 1],
                z=swept[:, 2],
                mode="lines",
                line={"width": 4},
                name="path the fit predicts",
            ),
            go.Scatter3d(
                x=axis_ends[:, 0],
                y=axis_ends[:, 1],
                z=axis_ends[:, 2],
                mode="lines",
                line={"width": 8},
                name="fitted screw axis",
            ),
        ]
    )
    figure.update_layout(
        title=title,
        scene={"aspectmode": "data"},
        margin={"l": 0, "r": 0, "t": 40, "b": 0},
        legend={"x": 0, "y": 1},
    )
    return figure


def embedded(figure: go.Figure) -> HTML:
    return HTML(
        figure.to_html(full_html=False, include_plotlyjs="cdn", include_mathjax=False)
    )


embedded(fit_figure(door_fit, "A door swinging open"))
```

## A drawer and a jar lid

The same fit describes a drawer pulled out by 40 centimeters and a jar lid unscrewed by one and a half
turns of a 4 millimeter thread:

```{code-cell} ipython3
:tags: [hide-input]

drawer_poses = observed_poses(
    screw_axis=ScrewAxisConnection.create_prismatic_screw_axis(axis=Vector3Dimensional.X()),
    positions=np.linspace(0.0, 0.4, 15),
    parent_T_connection=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(x=0.3, z=0.7),
    connection_T_child=HomogeneousTransformationMatrix3Dimensional(),
    noise=tracker_noise,
    seed=1,
)
lid_poses = observed_poses(
    screw_axis=ScrewAxisConnection.create_helical_screw_axis(
        axis=Vector3Dimensional.Z(), pitch=0.004
    ),
    positions=np.linspace(0.0, 3 * np.pi, 15),
    parent_T_connection=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(z=0.12),
    connection_T_child=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(x=0.03),
    noise=tracker_noise,
    seed=2,
)
fits = {
    name: ScrewMotionFit.fit(
        observations=PoseObservations(parent_T_child_stack=poses), noise=tracker_noise
    )
    for name, poses in [("Door", door_poses), ("Drawer", drawer_poses), ("Jar lid", lid_poses)]
}


def written_out(numbers: list[float], *, decimals: int) -> str:
    written = [f"{round(number, decimals) + 0.0:.{decimals}f}" for number in numbers]
    return f"({', '.join(written)})"


def table_row(name: str, fit: ScrewMotionFit) -> str:
    screw_axis = fit.screw_axis
    predicted = fit.predicted_parent_T_child_stack
    cells = [
        f"{np.degrees(fit.positions[-1]) if screw_axis.turns_body() else 0:.2f}°",
        f"{100 * np.linalg.norm(predicted[-1, :3, 3] - predicted[0, :3, 3]):.1f} cm",
        written_out(screw_axis.unit_direction[:3].to_list(), decimals=3),
        written_out(screw_axis.axis_point_closest_to_origin[:3].to_list(), decimals=2),
        f"{float(screw_axis.translation_per_radian):.4g} m",
    ]
    return f"<tr><th>{name}</th>{''.join(f'<td>{cell}</td>' for cell in cells)}</tr>"


header = "".join(
    f"<th>{column}</th>"
    for column in [
        "Observed",
        "turned by",
        "moved its origin by",
        "axis direction",
        "axis point",
        "advance per radian",
    ]
)
HTML(
    f"<table><thead><tr>{header}</tr></thead><tbody>"
    f"{''.join(table_row(name, fit) for name, fit in fits.items())}</tbody></table>"
)
```

The lid advances by about 0.64 mm per radian, which is 4 mm per turn, and its position follows it past
half a revolution to one and a half turns.

The drawer's row shows what noise does to a slide. A screw axis that does not turn at all fits only
poses without any noise in their orientation, so the fit lets the drawer turn by less than a tenth of a
degree, about a line more than a hundred meters away, along which it advances hundreds of meters per
radian. Over the observed motion, this is a slide of 40 cm along x, and the line and the turn are
within the noise. The fit does not decide that the drawer slides; that is up to the later step that
chooses the kind of connection.

```{code-cell} ipython3
:tags: [hide-input]

embedded(fit_figure(fits["Jar lid"], "A jar lid unscrewed"))
```

## When the tracker jumps

A tracker sometimes loses a marker for a moment and reports a pose far from the true one. Below, two of
the door's observations jumped by 5 centimeters and 0.2 radians:

```{code-cell} ipython3
jumped_door_poses = door_poses.copy()
jumped_door_poses[[4, 9], :3, 3] += [[0.0, 0.03, 0.04], [0.05, 0.0, 0.0]]
jumped_door_poses[[4, 9], :3, :3] = (
    Rotation.from_rotvec([[0.2, 0.0, 0.0], [0.0, 0.0, -0.2]])
    * Rotation.from_matrix(jumped_door_poses[[4, 9], :3, :3])
).as_matrix()

jumped_door_fit = ScrewMotionFit.fit(
    observations=PoseObservations(parent_T_child_stack=jumped_door_poses),
    noise=tracker_noise,
)
print("axis direction:", np.round(jumped_door_fit.screw_axis.unit_direction[:3].to_list(), 3))
print(
    "axis point:",
    np.round(jumped_door_fit.screw_axis.axis_point_closest_to_origin[:3].to_list(), 3),
)
```

The fit still finds the hinge. It treats errors of more than three standard deviations as outliers, as
the next section explains, so the two jumps do not pull it away. The figure shows each observation's
errors, in standard deviations, as the root mean square of its three position and three orientation
errors. The two jumps stand far out, and the other observations stay near one:

```{code-cell} ipython3
:tags: [hide-input]

errors_per_observation = np.sqrt(
    np.mean(jumped_door_fit.standardized_errors.reshape(-1, 6) ** 2, axis=1)
)
figure = go.Figure(go.Bar(x=np.arange(len(errors_per_observation)), y=errors_per_observation))
figure.add_hline(
    y=ScrewMotionParameters.outlier_threshold, line_dash="dash", annotation_text="outlier threshold"
)
figure.update_layout(
    xaxis_title="observation",
    yaxis_title="error in standard deviations",
    yaxis_type="log",
    margin={"l": 0, "r": 0, "t": 20, "b": 0},
)
embedded(figure)
```

## Turning a fit into a connection

`create_connection` turns a fit into a connection that moves the child as the fit does. It creates the
connection's degree of freedom in the given world, and the connection is then added like any other:

```{code-cell} ipython3
cabinet_world = World()
cabinet = Body(name=PrefixedName(name="cabinet"))
door = Body(name=PrefixedName(name="door"))
with cabinet_world.modify_world():
    door_connection = door_fit.create_connection(
        world=cabinet_world, parent=cabinet, child=door
    )
    cabinet_world.add_connection(connection=door_connection)

door_connection.position = door_fit.positions[-1]
print(cabinet_world.compute_forward_kinematics_np(root=cabinet, tip=door).round(3))
```

At each fitted position, the connection puts the child where the fit predicts it for that observation.

The connection frame is the parent's, and the connection's screw axis is the fitted one as it is: a
screw axis connection may have its axis anywhere in its frame. Parsed joints have their frame on the
axis instead, and `move_connection_frame_onto_axis` moves it there, to the point of the axis closest
to the frame's origin, without changing how the child moves:

```{code-cell} ipython3
door_connection = door_connection.move_connection_frame_onto_axis()
print(door_connection.parent_T_connection_expression.to_np().round(3))
print(cabinet_world.compute_forward_kinematics_np(root=cabinet, tip=door).round(3))
```

The observations leave the frame's orientation open, since turning the frame about the axis does not
change the motion, so the parent's orientation is a choice.

The positions the fit observed are not limits of the connection: the door may well open further than it
was seen to.

## How sure the fit is

A robot that acts on a fit while the part still moves, or that combines it with what it already
believes about the part, needs to know how far the fit may be off. `axis_line_estimate` states the
fit in the quantities that describe a hinge or a screw, whatever the scale of the screw axis: the axis's
direction, its point closest to the child's origin at position zero, and its pitch, the advance per
radian, with their covariance. `sliding_direction_estimate` does the same for the direction the child's
origin slides in:

```{code-cell} ipython3
door_line = door_fit.axis_line_estimate(error_correlation=EstimatedErrorCorrelation())
door_spreads = np.sqrt(np.diag(door_line.covariance_matrix))
print("direction:", door_line.direction.round(3))
print("direction spread in degrees:", np.degrees(np.linalg.norm(door_spreads[:3])).round(2))
print("axis point:", door_line.point.round(3))
print("axis point spread in mm:", (1000 * np.linalg.norm(door_spreads[3:6])).round(2))
print("pitch spread in mm per radian:", (1000 * door_spreads[6]).round(2))
```

The spread of the direction and of the point is across the axis only: along it, the direction is a unit
vector and the point is the one closest to the child.

The covariance starts from the spread the observations' errors leave, through the derivatives of the
fit. A tracker's errors drift rather than jump, so consecutive observations carry less than independent
ones, and the covariance grows by their *correlation time*, how many consecutive observations carry
about as much as one independent observation: $1 + 2 \sum_k \rho_k$, with $\rho_k$ the correlation of
errors $k$ observations apart. Where it comes from is up to the caller:
- `EstimatedErrorCorrelation` estimates it from the fit's own errors as $(1 + \phi) / (1 - \phi)$,
  with $\phi$ the correlation of each error with the one before. That is the sum only if each error
  is correlated with the one before and with nothing else; for noise that is partly white and partly
  correlated over many observations, it is several times too short.
- `KnownErrorCorrelation` takes the sensor's, in seconds, measured where nothing moves, and the rate at
  which the observations arrive. `KnownErrorCorrelation.motion_capture_at_100_hz()` is that of the
  [recorded motions](articulation_estimation_rbo.md): 0.2 s, or 20 observations at 100 Hz.

```{code-cell} ipython3
door_line_with_known_correlation = door_fit.axis_line_estimate(
    error_correlation=KnownErrorCorrelation.motion_capture_at_100_hz()
)
```

The covariance assumes that the child moves along one screw axis and that only the observations err. A
real joint is not an exact screw: a hinge has play, and the parts flex. On
[recorded motions](articulation_estimation_rbo.md#how-sure-the-fit-is) the covariance alone is
therefore several times too small; the experiment adds the joint's departure from a screw, measured
there, to the spread of each prediction instead of scaling the covariance.

[Estimating connections from recorded motions](articulation_estimation_rbo.md) measures how well the
fit predicts the motion of real parts recorded by motion capture, and compares it with other
estimators.

## A belief about the joint

A semantic digital twin usually believes something about a part before it moves: that a door turns
about the edge opposite its handle, or that a drawer slides along its front's normal. An
`ArticulationPrior` states such a belief as a `ScrewAxis` in the parent frame, with how far its
direction, its line and its pitch may be off, and, for a slide, how much the part may turn per meter
of sliding. The twin may know the hinge in the door's own frame; the
door's pose carries it into the cabinet's frame:

```{code-cell} ipython3
hinge_in_door_frame = ScrewAxis(
    rotation_per_unit_position=Vector3Dimensional.Z(),
    translation_per_unit_position=Vector3Dimensional(*np.cross([-0.4, -0.02, 0.0], [0.0, 0.0, 1.0])),
)
cabinet_T_door = HomogeneousTransformationMatrix3Dimensional(data=door_poses[0])
door_belief = ArticulationPrior(
    screw_axis=cabinet_T_door.dot(other=hinge_in_door_frame),
    direction_standard_deviation=np.radians(5.0),
    line_standard_deviation=0.05,
    pitch_standard_deviation=0.001,
    rotation_rate_standard_deviation=0.02,
)
```

`refined_with_prior` combines a fit with the belief. After the first four observations, 15° of the
door's opening, the fit alone is still unsure of the axis; the belief pulls it towards the hinge:

```{code-cell} ipython3
start_fit = ScrewMotionFit.fit(
    observations=PoseObservations(parent_T_child_stack=door_poses[:4]), noise=tracker_noise
)
start_fit_with_belief = start_fit.refined_with_prior(
    prior=door_belief, error_correlation=EstimatedErrorCorrelation()
)


def axis_errors(fit: ScrewMotionFit) -> tuple[float, float]:
    rotation = fit.screw_axis.to_np()[:3]
    angle = np.degrees(np.arccos(abs(rotation[2]) / np.linalg.norm(rotation)))
    point = np.array(fit.screw_axis.axis_point_closest_to_origin[:3].to_list(), dtype=float)
    return angle, 1000 * np.linalg.norm(point[:2] - [0.3, -0.4])


for name, fit in [("alone", start_fit), ("with the belief", start_fit_with_belief)]:
    angle, distance = axis_errors(fit)
    print(f"{name}: axis {angle:.2f}° off, its line {distance:.1f} mm off")
```

The belief's cost grows only logarithmically beyond `robust_scale` standard deviations, so that
enough observations overrule it. It counts as much as the observations' correlation time, as for the
[covariance](#how-sure-the-fit-is): as much as that many observations, which carry about as much as one
independent observation. A right belief helps much; one of the wrong kind harms as much, on
[recorded motions](articulation_estimation_rbo.md#with-a-belief) more than having no belief. A single
belief is therefore only safe among alternatives that the observations can choose from, as below.

```{code-cell} ipython3
:tags: [remove-cell]
assert np.allclose(door_belief.direction, [0, 0, 1], atol=0.02)
assert axis_errors(start_fit_with_belief)[0] < axis_errors(start_fit)[0]
assert axis_errors(start_fit_with_belief)[1] < axis_errors(start_fit)[1]
```

## Competing beliefs

`ScrewMotionHypotheses` holds several beliefs, typically the one the twin favors among alternatives of
both kinds. Each `ScrewMotionHypothesis` is refit whenever new observations arrive, starting from its
previous fit, and then weighed by its evidence: how probable its belief made the observations. A belief
that explains them only by bending its motion far from what it expects, or that allows many axes it does
not need, has less. `probabilities` are each belief's probability before any observation times its
evidence, normalized, and `most_likely` is the most probable. Here the twin wrongly believes that the
door slides along the way its handle first moves, and keeps a hinge as the alternative:

```{code-cell} ipython3
first_step = door_poses[1, :3, 3] - door_poses[0, :3, 3]
slide_belief = ArticulationPrior(
    screw_axis=ScrewAxisConnection.create_prismatic_screw_axis(
        axis=Vector3Dimensional(*(first_step / np.linalg.norm(first_step)))
    ),
    direction_standard_deviation=np.radians(5.0),
    line_standard_deviation=0.05,
    pitch_standard_deviation=0.001,
    rotation_rate_standard_deviation=0.02,
)
vague_hinge = ArticulationPrior(
    screw_axis=door_belief.screw_axis,
    direction_standard_deviation=np.radians(10.0),
    line_standard_deviation=0.1,
    pitch_standard_deviation=0.001,
    rotation_rate_standard_deviation=0.02,
)
door_hypotheses = ScrewMotionHypotheses(
    hypotheses=[
        ScrewMotionHypothesis(
            prior=prior,
            prior_probability=probability,
            noise=tracker_noise,
            model_error=ModelError.none(),
            error_correlation=EstimatedErrorCorrelation(),
            observation_stride=1,
        )
        for prior, probability in ((slide_belief, 0.8), (vague_hinge, 0.2))
    ]
)
for count in range(2, len(door_poses) + 1):
    door_hypotheses.update(
        observations=PoseObservations(parent_T_child_stack=door_poses[:count])
    )
    if count in (2, 4, 8, len(door_poses)):
        print(
            f"{count} poses: the hinge has probability {door_hypotheses.probabilities[1]:.3f}"
        )
```

The door's turn shows in its orientation from the second pose on, so the hinge wins at once, though the
twin gave the slide four times its odds. All hypotheses take the same `ErrorCorrelation`, and each
update weighs all of them by one correlation time, the shortest their own errors show: their evidence
is only comparable under one weighting of the observations, and a belief that misfits leaves slowly
varying errors, which would otherwise earn it a longer correlation time and a softer loss. Each fits every third observation
by default, since a tracker at 100 Hz repeats nearly the same error in consecutive poses, and at most
100 of them, doubling the stride beyond, so that an update takes about the same time however long the
motion goes on; a `KnownErrorCorrelation` in seconds is converted to that stride. This door is observed
only 15 times, so every observation is used.

A real joint strays from any screw motion, as a drawer wobbles in the hand that pulls it. Such a
`ModelError` adds its spread $\sigma_m$ to the sensor's noise $\sigma_n$ for as many times as it stays
correlated longer: each hypothesis weighs the errors by $\sigma^2 = \sigma_n^2 + \sigma_m^2 \tau_m / \tau_n$
for the correlation times $\tau_m$ of the model error and $\tau_n$ of the noise, the variance of the
errors' long-run mean. Without it, a wobble counts as evidence for whichever belief bends with it. This
door is simulated as an exact hinge, so it has `ModelError.none()`.

The alternatives are best located from what the twin knows, such as the hinges and slides along the
edges of the part's bounding box, rather than left free. A hinge believed only to lie within 2 m of the
handle, in any direction, recovers hinges up to about 3 m away under a motion tracker's noise and about
2 m under a robot's; it fits farther ones too close, and one 10 m away loses to a free slide. In
simulated openings of drawers, doors and flaps with no belief from the twin, such a free hinge and free
slide ended at least 90 % sure of the wrong kind in 54-67 % of runs with the robot's own kinematics and
efforts, and in 64-68 % with a head camera, against 0-7 % and 0-1 % with 15 alternatives along a
bounding box. The free hinge's wide belief allows many axes it does not need, which costs it evidence: it
trailed the free slide by 5-10 nats early in every door and flap, more than a robot's observations make
up for.

```{code-cell} ipython3
:tags: [remove-cell]
assert door_hypotheses.most_likely.prior is vague_hinge
assert np.isclose(door_hypotheses.probabilities.sum(), 1.0)
```

## How the fit works

The fit explains the observed poses $P_i$ by a pose $P_0$ of the child at position zero, a screw axis
$S$ in the parent frame and a position $\theta_i$ at each observation, which predict the poses

$$
\hat{P}_i = e^{[S]\,\theta_i}\,P_0,
$$

where $e^{[S]\,\theta}$ is the displacement by the position $\theta$ along $S$, the same exponential as
`ScrewAxis.to_displacement` and as `from_exp_coords` of
[`scipy.spatial.transform.RigidTransform`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.transform.RigidTransform.html).
The refinement computes it, the logarithm and all derivatives in functions compiled with
[numba](https://numba.pydata.org/).

- **The first guess** comes from pairs of observations, as {cite:t}`sturm2011probabilistic` start from
  minimal sets of observations. The displacement from observation $i$ to a later one $j$ is a move by
  $\theta_j - \theta_i$ along $S$, so its logarithm is a guess for $S$. The positions follow by
  projecting the logarithm of each step between consecutive observations onto it. The fit tries every
  pair, or 30 of them for many observations, and keeps the guess whose errors, each capped at three
  standard deviations, are smallest. A pair that includes an outlier gives a poor guess and loses.
- **The refinement** is [nonlinear least squares](https://en.wikipedia.org/wiki/Non-linear_least_squares)
  over $P_0$, the positions and $S$, by
  [Levenberg–Marquardt](https://en.wikipedia.org/wiki/Levenberg%E2%80%93Marquardt_algorithm) steps.
  Each position error is divided by the position's standard deviation, and each orientation error by
  the orientation's. The loss of an error $r$ is $c(r) = s^2 (\sqrt{1 + (r/s)^2} - 1)$ with $s$ three
  standard deviations: about $r^2/2$ for small errors, and growing only linearly beyond $s$, so that a
  few outliers do not dominate the sum. Each step weights an error by $c''(r)$ and takes the exact
  derivatives of the errors, from the left Jacobians of the exponentials of rotations and rigid
  transformations {cite:p}`barfoot2017state`.
- **The structure.** Only the errors of an observation depend on its position. A step therefore first
  solves for the twelve numbers all observations share, the change of $P_0$ and of $S$, through the
  [Schur complement](https://en.wikipedia.org/wiki/Schur_complement), and then for each position on
  its own, so that it takes time linear in the number of observations.
- **Several starts.** Recorded motions with many outliers can have several minima, and the best first
  guess does not always lead to the lowest. The fit refines the three best guesses for ten steps each
  and goes on with the one that is then lowest, for at most 1,000 steps: a long motion that a screw
  explains poorly can take hundreds.
- **The scale.** Scaling $S$ and dividing the positions by the same factor does not change the
  predicted poses, and neither does moving $P_0$ along $S$ while shifting every position back. The
  refinement leaves every position free and, after each step, expresses the motion again with the
  first position zero and $S$, divided by the standard deviations, of length one. Pinning the first
  and the last position instead would tie these choices to two observations, which may be outliers.
  At the end the screw axis is normalized as {cite:t}`lynch2017modern` define it, the rotation part a
  unit vector if the child turns and the translation part otherwise, which makes the positions radians
  or meters.
- **The uncertainty** of the twelve shared numbers is the sandwich
  $H^{+} \big(\sum_i s_i s_i^T\big) H^{+}$ of [M-estimators](https://en.wikipedia.org/wiki/M-estimator),
  with $H$ the equations of the shared numbers once each position is solved for, $H^{+}$ its inverse
  apart from the two changes above that change no prediction, and $s_i$ the gradient of observation
  $i$'s loss. Unlike $H^{+}$ alone, it holds when the noise is not the one the fit was told. With $n$
  observations and the ten shared numbers that change a prediction, it is multiplied by $n / (n - 10)$,
  since the errors come out smaller than the noise where the fit adapted to them.

```{note}
The angle of a rotation is only known up to whole revolutions, so consecutive observations have to be
less than half a revolution apart. The fit then follows a rotation past half a revolution, as the jar
lid's one and a half turns show.
```

```{code-cell} ipython3
:tags: [remove-cell]


def direction_of(fit: ScrewMotionFit) -> np.ndarray:
    return np.array(fit.screw_axis.unit_direction[:3].to_list())


def axis_point_of(fit: ScrewMotionFit) -> np.ndarray:
    return np.array(fit.screw_axis.axis_point_closest_to_origin[:3].to_list())


drawer_fit, lid_fit = fits["Drawer"], fits["Jar lid"]
assert np.degrees(drawer_fit.positions[-1]) < 0.1
assert np.linalg.norm(axis_point_of(drawer_fit)) > 100
assert float(drawer_fit.screw_axis.translation_per_radian) > 100
assert np.allclose(direction_of(door_fit), [0, 0, 1], atol=0.02)
assert np.allclose(axis_point_of(door_fit)[:2], [0.3, -0.4], atol=0.01)
assert abs(float(door_fit.screw_axis.translation_per_radian)) < 0.001
assert np.isclose(door_fit.positions[-1], np.radians(70), atol=0.01)
drawer_travel = (
    drawer_fit.predicted_parent_T_child_stack[-1, :3, 3]
    - drawer_fit.predicted_parent_T_child_stack[0, :3, 3]
)
assert np.allclose(drawer_travel, [0.4, 0, 0], atol=0.005)
assert np.isclose(
    2 * np.pi * float(lid_fit.screw_axis.translation_per_radian), 0.004, atol=0.0005
)
assert np.isclose(lid_fit.positions[-1], 3 * np.pi, atol=0.02)
assert np.allclose(direction_of(jumped_door_fit), [0, 0, 1], atol=0.02)
assert np.allclose(axis_point_of(jumped_door_fit)[:2], [0.3, -0.4], atol=0.01)
assert set(np.flatnonzero(errors_per_observation > 3)) == {4, 9}
assert np.allclose(
    cabinet_world.compute_forward_kinematics_np(root=cabinet, tip=door),
    door_fit.predicted_parent_T_child_stack[-1],
)
assert np.allclose(door_line.direction, [0, 0, 1], atol=0.02)
assert 0 < np.degrees(np.linalg.norm(door_spreads[:3])) < 5
assert np.linalg.norm(door_line.point[:2] - [0.3, -0.4]) < 0.01
```

## References

```{bibliography}
:filter: docname in docnames
```
