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

# Estimating how a joint resists motion

A robot that opens a door pulls against more than the door's inertia: the hinge damps the motion,
dry friction holds it back, a spring may pull it shut, and a latch resists near the closed position.
The estimator in `semantic_digital_twin.joint_dynamics_estimation` learns these from what the robot
measures while it moves the joint: the joint position and the generalized force it applies along the
joint, a torque for a turning joint and a force for a sliding one. The joint's kinematics are taken as
known, for example from a `ScrewAxisConnection` (see {doc}`screw_axis_connections`).

## The resistance law

The generalized force $\tau$ that moves the joint is a weighted sum of terms, each a function of the
joint's motion:

$$
\tau = I\,\ddot q + c\,\dot q + f\,\operatorname{sgn}(\dot q) + k\,q + \tau_0
+ \sum_i w_i\, \exp\!\left(-\tfrac{1}{2}\left(\tfrac{q - q_i}{\sigma_i}\right)^2\right)
$$

with the inertia $I$, the damping $c$, the dry (Coulomb) friction $f$, the stiffness $k$ of a linear
spring, a constant force $\tau_0$, and localized forces $w_i$ near positions $q_i$, which describe
latches and detents. A part turning about a non-vertical axis adds the gravity torque
$A \cos q + B \sin q$. Each term is a class in `resistance_law`, and a `ResistanceLaw` is a list of them:

| Term | Class | Weight |
|---|---|---|
| $I\,\ddot q$ | `InertiaTerm` | inertia (kg m²) or mass (kg) |
| $c\,\dot q$ | `DampingTerm` | damping |
| $f\,\operatorname{sgn}(\dot q)$ | `DryFrictionTerm` | dry friction |
| $k\,q$ | `StiffnessTerm` | stiffness |
| $\tau_0$ | `ConstantForceTerm` | constant force |
| $A \cos q$, $B \sin q$ | `GravityCosineTerm`, `GravitySineTerm` | gravity torque |
| $w_i\,\exp(\dots)$ | `LocalizedForceTerm` | localized force |

The law is linear in its weights, so for normally distributed noise the distribution over the weights
stays normal and is updated exactly, without sampling.

## Filtering instead of differentiating

The law needs the velocity and the acceleration, but differentiating a noisy position twice amplifies the
noise so much that the inertia comes out near zero. The estimator instead low-pass filters every signal
with the same filter $H(s) = a^2/(s+a)^2$ of bandwidth $a$ (`bandwidth`): the filtered velocity and
acceleration are $sH$ and $s^2H$ applied to the position, which needs no differentiation, and the
generalized force and every other term are filtered by $H$. Since the law is linear, the filtered signals
obey the same law with the same weights, the classic state-variable filter of continuous-time
identification {cite:p}`young1981parameter`. All filters are discretized bilinearly, so the relation also
holds after discretization; a simpler forward-Euler discretization biased the inertia by several percent.
Each filter starts as if its signal had been constant at its first sample, so a joint that does not start
at position zero, or a force already applied at the first sample, causes no transient.

```{note}
Start taking in measurements while the joint still rests. A joint that is already moving at the first
sample gives the filters a jump in velocity, which biases the estimate of a short motion.
```

## Standstill and reversals

At standstill, dry friction holds any force below its breakaway force, so the law does not hold there.
The estimator tells the direction of motion from a separate, faster velocity estimate and leaves
measurements out while the joint stands still or reverses, and for `settling_bandwidth_multiples` filter
time constants after, until the filters have forgotten it.

## Uncertainty

The prior over the weights is given per term in physical units (`prior_mean`,
`prior_standard_deviation`) and does not scale with the noise. The estimator is told the noise of its
sensors as a `MeasurementNoise`: the standard deviations of the generalized force and of the position,
a property of the sensors measured once rather than guessed during a motion.

Filtering correlates the residuals over time, and the two noises differently. Force noise passes through
$H$ and stays correlated over the filter's time scale; position noise passes through $sH$ and $s^2H$,
weighted by the damping and the inertia, and is nearly uncorrelated at the spacing of the kept
measurements. Both filters are the estimator's own, so `parameter_standard_deviations` computes the
residuals' correlation exactly from the filters' impulse responses and the sensors' noise, and uses it
for the covariance of the weights. The size of the residuals is estimated from the residuals themselves,
with the degrees of freedom that correlation leaves. Estimating the correlation from the residuals instead
proved unreliable: they adapt to the fit, so their correlation comes out too short.

```{note}
These standard deviations cover noise, not a law that does not fit the joint. Where the real joint
deviates from the law, for example through friction that is not exactly Coulomb, they are too narrow.
```

## On a robot

A robot does not measure the joint directly. It measures the pose of its gripper, which holds the part,
and the wrench at its wrist. `GraspedJointMeasurements` turns both into what the estimator takes:

- `joint_position(parent_T_gripper=...)` reads the joint position from how far the gripper has turned
  about the joint's axis (or moved along it) since the grasp began;
- `generalized_force(wrench=..., parent_T_sensor=...)` re-expresses the wrist `Wrench` in the joint
  parent's frame and takes the force it exerts along the joint's screw axis, see
  [Wrenches and the force a joint feels](https://cram2.github.io/cognitive_robot_abstract_machine/krrood_spatial_math/wrenches.html).

`GraspedJointMeasurements.from_connection(world=..., connection=..., gripper=...)` sets it up from a
`ScrewAxisConnection` and the robot's gripper body when the grasp begins. The grasp has to stay rigid: a
gripper that slips moves without the joint.

The sensor also carries the hand between it and the part. `GripperLoad` describes that hand by its mass,
centre of mass and inertia in the sensor's frame:

- `wrench_on_part(measured_wrench=..., parent_T_sensor=..., gravity=...)` removes the hand's weight from
  the measured wrench, whatever the sensor's orientation. On a door's vertical hinge the weight exerts no
  torque, but on a lid's horizontal hinge it does, and it would otherwise be read as part of the lid;
- the hand's inertia stays in the wrench. For a rigid grasp it is the same at every position of the
  joint, so the estimated inertia is that of the part and the hand together, and
  `inertia_along_joint(screw_axis=..., parent_T_sensor=...)` gives the hand's share to subtract.

The estimator also needs the sensors' noise: the force/torque sensor's in the direction of the joint,
and that of the joint position read from the gripper pose.

## Example

The joint below follows the law of a door exactly: inertia 3.2 kg m², damping 0.8 N m s, dry friction
0.6 N m and a spring of 1.5 N m per radian. It is moved back and forth for 20 seconds and measured at
500 Hz with noise on the torque and the angle. Its motion fades in from rest over the first second, as a
robot's pull starts.

```{code-cell} ipython3
import numpy as np

from semantic_digital_twin.joint_dynamics_estimation.estimator import OnlineResistanceEstimator
from semantic_digital_twin.joint_dynamics_estimation.measurement_noise import MeasurementNoise
from semantic_digital_twin.joint_dynamics_estimation.resistance_law import (
    DampingTerm,
    DryFrictionTerm,
    InertiaTerm,
    ResistanceLaw,
    StiffnessTerm,
)

law = ResistanceLaw(terms=[InertiaTerm(), DampingTerm(), DryFrictionTerm(), StiffnessTerm()])
true_weights = np.array([3.2, 0.8, 0.6, 1.5])

sampling_period = 0.002
times = np.arange(0.0, 20.0, sampling_period)
wave = 0.4 * (np.sin(1.5 * times) + 0.4 * np.sin(3.45 * times))
wave_rate = 0.4 * (1.5 * np.cos(1.5 * times) + 0.4 * 3.45 * np.cos(3.45 * times))
wave_acceleration = -0.4 * (1.5**2 * np.sin(1.5 * times) + 0.4 * 3.45**2 * np.sin(3.45 * times))
progress = np.clip(times, 0.0, 1.0)
fading = progress**2 * (3 - 2 * progress)
fading_rate = np.where(progress < 1, 6 * progress * (1 - progress), 0.0)
fading_acceleration = np.where(progress < 1, 6 - 12 * progress, 0.0)
angle = fading * wave
velocity = fading_rate * wave + fading * wave_rate
acceleration = fading_acceleration * wave + 2 * fading_rate * wave_rate + fading * wave_acceleration
torque = np.stack([acceleration, velocity, np.sign(velocity), angle], axis=1) @ true_weights

random = np.random.default_rng(0)
measured_angle = angle + random.normal(0.0, 1e-4, len(times))
measured_torque = torque + random.normal(0.0, 0.3, len(times))

estimator = OnlineResistanceEstimator(
    law=law,
    sampling_period=sampling_period,
    measurement_noise=MeasurementNoise(
        generalized_force_standard_deviation=0.3, position_standard_deviation=1e-4
    ),
)
for time, position, generalized_force in zip(times, measured_angle, measured_torque):
    estimator.take_in_measurement(time=time, position=position, generalized_force=generalized_force)

for name, truth, estimate, deviation in zip(
    law.parameter_names,
    true_weights,
    estimator.belief.mean,
    estimator.parameter_standard_deviations(),
):
    print(f"{name:13s} true {truth:5.2f}   estimated {estimate:5.2f} ± {deviation:.3f}")
```

The estimate is updated every `update_period` (0.1 s by default), so a robot can read it while it is
still moving the joint.
