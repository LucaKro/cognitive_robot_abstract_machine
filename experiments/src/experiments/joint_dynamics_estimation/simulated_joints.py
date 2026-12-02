"""
Doors, drawers and lids simulated in MuJoCo with known inertia, damping, dry friction,
springs and latches, pulled open and partly closed by a compliant controller.
"""

from __future__ import annotations

# %% Imports
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from string import Template

import mujoco
import numpy as np
from typing_extensions import Self

from krrood.patterns.classproperty import classproperty
from semantic_digital_twin.joint_dynamics_estimation.resistance_law import (
    ConstantForceTerm,
    DampingTerm,
    DryFrictionTerm,
    GravityCosineTerm,
    GravitySineTerm,
    InertiaTerm,
    LocalizedForceTerm,
    ResistanceLaw,
    ResistanceTerm,
    StiffnessTerm,
)


# %% Kinds of parts
class PartKind(StrEnum):
    """
    The kinds of simulated articulated parts.
    """

    DOOR = "door"
    """
    A door turning about a vertical hinge, with a closing spring.
    """

    LATCHED_DOOR = "latched_door"
    """
    A door like :attr:`DOOR` whose latch resists near the closed position.
    """

    DRAWER = "drawer"
    """
    A drawer sliding horizontally.
    """

    LID = "lid"
    """
    A lid turning about a horizontal hinge, so gravity pulls it shut.
    """

    @property
    def geometry(self) -> PartGeometry:
        """
        The shape of this kind of part and how its joint is placed.
        """
        if self == PartKind.DRAWER:
            return PartGeometry(
                half_size="0.2 0.25 0.1",
                geom_offset=0.0,
                part_euler="0 0 0",
                joint_axis="1 0 0",
            )
        if self == PartKind.LID:
            return PartGeometry(
                half_size="0.2 0.2 0.01",
                geom_offset=0.2,
                part_euler="90 0 0",
                joint_axis="0 0 1",
            )
        return PartGeometry(
            half_size="0.4 0.01 1.0",
            geom_offset=0.4,
            part_euler="0 0 0",
            joint_axis="0 0 1",
        )


@dataclass(kw_only=True)
class PartGeometry:
    """
    The box a part is made of and the axis of its joint, as MJCF attribute values.
    """

    half_size: str
    """
    The box's half extents along x, y and z, in metres.
    """

    geom_offset: float
    """
    How far the box's centre lies from the joint axis along x, in metres.
    """

    part_euler: str
    """
    The orientation of the part's body as Euler angles in degrees; a lid is turned so
    its hinge is horizontal.
    """

    joint_axis: str
    """
    The joint axis in the part's body frame.
    """


class MujocoJointType(StrEnum):
    """
    The MuJoCo joint types the parts use.
    """

    HINGE = "hinge"
    """
    A turning joint.
    """

    SLIDE = "slide"
    """
    A sliding joint.
    """


class ModelFile(StrEnum):
    """
    The files of this package the simulation reads.
    """

    ARTICULATED_PART = "articulated_part.xml"
    """
    The MJCF template of a single articulated part.
    """

    @property
    def path(self) -> Path:
        """
        The file's path, next to this module.
        """
        return Path(__file__).parent / self.value


# %% Parts
@dataclass(kw_only=True)
class SimulatedPart:
    """
    An articulated part with known resistance, in SI units: newton metres and radians
    for turning parts, newtons and metres for sliding ones.
    """

    kind: PartKind
    """
    What kind of part it is.
    """

    mass: float
    """
    The mass of the moving part, in kilograms.
    """

    damping: float
    """
    The viscous friction of the joint.
    """

    dry_friction: float
    """
    The Coulomb friction of the joint, simulated by MuJoCo's ``frictionloss``, which
    softens it near standstill.
    """

    stiffness: float = 0.0
    """
    The stiffness of a spring pulling the part back to position zero.
    """

    latch_force: float = 0.0
    """
    The largest force the latch resists with, at one width from its position.
    """

    latch_position: float = 0.1
    """
    Where the latch acts.
    """

    latch_width: float = 0.04
    """
    How far around :attr:`latch_position` the latch acts.
    """

    @property
    def is_sliding(self) -> bool:
        """
        Whether the part slides rather than turns.
        """
        return self.kind == PartKind.DRAWER

    def create_model(self, *, timestep: float) -> mujoco.MjModel:
        """
        :param timestep: The simulation time step, in seconds.
        :return: The MuJoCo model of the part on its joint.
        """
        template = Template(ModelFile.ARTICULATED_PART.path.read_text())
        geometry = self.kind.geometry
        return mujoco.MjModel.from_xml_string(
            template.substitute(
                timestep=timestep,
                part_euler=geometry.part_euler,
                joint_type=MujocoJointType.SLIDE
                if self.is_sliding
                else MujocoJointType.HINGE,
                joint_axis=geometry.joint_axis,
                damping=self.damping,
                dry_friction=self.dry_friction,
                stiffness=self.stiffness,
                half_size=geometry.half_size,
                geom_offset=geometry.geom_offset,
                mass=self.mass,
            )
        )

    def latch_torque(self, *, position: float) -> float:
        """
        :param position: The joint position.
        :return: The generalized force the latch exerts on the joint, the negative
            slope of a Gaussian bump of potential around :attr:`latch_position`.
        """
        offset = (position - self.latch_position) / self.latch_width
        return self.latch_force * offset * float(np.exp(0.5 - 0.5 * offset * offset))

    def create_resistance_law(self, *, localized_force_count: int = 8) -> ResistanceLaw:
        """
        :param localized_force_count: How many localized forces describe the latch of
            a latched door.
        :return: The law the estimator fits to this kind of part. A lid's law has no
            constant force, which over its range would be nearly the same function as
            the cosine part of gravity.
        """
        friction = [InertiaTerm(), DampingTerm(), DryFrictionTerm()]
        if self.kind == PartKind.LID:
            return ResistanceLaw(
                terms=friction + [GravityCosineTerm(), GravitySineTerm()]
            )
        common = friction + [ConstantForceTerm()]
        if self.kind == PartKind.DRAWER:
            return ResistanceLaw(terms=common)
        if self.kind == PartKind.DOOR:
            return ResistanceLaw(terms=common + [StiffnessTerm()])
        centres = np.linspace(-0.05, 0.35, localized_force_count)
        width = float(centres[1] - centres[0])
        localized: list[ResistanceTerm] = [
            LocalizedForceTerm(centre=float(centre), width=width) for centre in centres
        ]
        return ResistanceLaw(terms=common + [StiffnessTerm()] + localized)


@dataclass(kw_only=True)
class PartSampler:
    """
    Draws parts of a kind with resistance spread over plausible ranges.
    """

    random: np.random.Generator
    """
    The source of the draws.
    """

    def sample(self, *, kind: PartKind) -> SimulatedPart:
        """
        :param kind: The kind of part to draw.
        :return: A part with uniformly drawn mass, damping, dry friction and, where the
            kind has them, spring and latch.
        """
        uniform = self.random.uniform
        if kind == PartKind.DRAWER:
            return SimulatedPart(
                kind=kind,
                mass=uniform(2.0, 10.0),
                damping=uniform(2.0, 20.0),
                dry_friction=uniform(0.5, 5.0),
            )
        if kind == PartKind.LID:
            return SimulatedPart(
                kind=kind,
                mass=uniform(1.0, 4.0),
                damping=uniform(0.1, 1.0),
                dry_friction=uniform(0.05, 0.5),
            )
        return SimulatedPart(
            kind=kind,
            mass=uniform(5.0, 25.0),
            damping=uniform(0.2, 2.0),
            dry_friction=uniform(0.1, 1.5),
            stiffness=uniform(0.0, 3.0),
            latch_force=uniform(1.0, 4.0) if kind == PartKind.LATCHED_DOOR else 0.0,
        )


# %% Recordings
@dataclass(kw_only=True)
class SensorNoise:
    """
    The noise on what the robot measures, as standard deviations of independent
    normal errors.
    """

    generalized_force: float = 0.3
    """
    On the generalized force, in newton metres or newtons.
    """

    position: float = 1e-4
    """
    On the joint position, in radians or metres.
    """


@dataclass(kw_only=True)
class Recording:
    """
    What the robot measured while pulling a part, and the part's true inertia.
    """

    times: np.ndarray
    """
    When each measurement was taken, in seconds.
    """

    positions: np.ndarray
    """
    The measured joint positions.
    """

    generalized_forces: np.ndarray
    """
    The measured generalized forces the robot applied.
    """

    inertia: float
    """
    The true inertia about (turning) or mass along (sliding) the joint, from MuJoCo.
    """


@dataclass(kw_only=True)
class CompliantPull:
    """
    A compliant controller that pulls the joint through :attr:`waypoints`, blending
    between them with half cosines so position and velocity stay continuous.
    """

    waypoints: list[float]
    """
    The joint positions to pass, starting at position zero.
    """

    durations: list[float]
    """
    The time between two consecutive waypoints, in seconds.
    """

    stiffness: float
    """
    The controller's stiffness towards the planned position.
    """

    damping: float
    """
    The controller's damping towards the planned velocity.
    """

    @classproperty
    def simulation_timestep(cls) -> float:
        """
        The MuJoCo time step, in seconds.
        """
        return 0.001

    @classmethod
    def from_random(cls, *, part: SimulatedPart, random: np.random.Generator) -> Self:
        """
        :param part: The part to pull.
        :param random: The source of the draws.
        :return: A pull that opens the part, closes it partly, opens it further and
            closes it partly again, with random waypoints and durations.
        """
        uniform = random.uniform
        if part.is_sliding:
            waypoints = [
                0.0,
                uniform(0.2, 0.3),
                uniform(0.1, 0.15),
                uniform(0.3, 0.4),
                uniform(0.05, 0.1),
            ]
            return cls(
                waypoints=waypoints,
                durations=list(uniform(1.0, 2.5, 4)),
                stiffness=400.0,
                damping=40.0,
            )
        lowest = 0.0 if part.kind == PartKind.LATCHED_DOOR else 0.3
        waypoints = [
            0.0,
            uniform(0.6, 1.0),
            uniform(lowest, lowest + 0.2),
            uniform(0.8, 1.2),
            uniform(0.2, 0.4),
        ]
        return cls(
            waypoints=waypoints,
            durations=list(uniform(1.0, 2.5, 4)),
            stiffness=200.0,
            damping=20.0,
        )

    @property
    def duration(self) -> float:
        """
        How long the pull takes, in seconds.
        """
        return float(sum(self.durations))

    def planned_position(self, *, time: float) -> float:
        """
        :param time: Seconds since the pull started.
        :return: The position the controller pulls towards.
        """
        boundaries = np.concatenate([[0.0], np.cumsum(self.durations)])
        if time >= boundaries[-1]:
            return self.waypoints[-1]
        segment = int(np.searchsorted(boundaries, time, side="right") - 1)
        progress = (time - boundaries[segment]) / self.durations[segment]
        start, end = self.waypoints[segment], self.waypoints[segment + 1]
        return start + (end - start) * (1.0 - np.cos(np.pi * progress)) / 2.0

    def record(
        self,
        *,
        part: SimulatedPart,
        sampling_period: float,
        noise: SensorNoise,
        random: np.random.Generator,
    ) -> Recording:
        """
        :param part: The part to pull.
        :param sampling_period: The time between two measurements, in seconds, a
            multiple of :attr:`simulation_timestep`.
        :param noise: The noise added to the measurements.
        :param random: The source of the noise.
        :return: What the robot measured.
        """
        timestep = self.simulation_timestep
        model = part.create_model(timestep=timestep)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        inertia = float(np.atleast_1d(data.M)[0])
        stride = int(round(sampling_period / timestep))
        step_count = int(self.duration / timestep)
        half_step = 0.5 * timestep
        times, positions, forces = [], [], []
        for step in range(step_count):
            time = step * timestep
            planned_velocity = (
                self.planned_position(time=time + half_step)
                - self.planned_position(time=time - half_step)
            ) / timestep
            generalized_force = self.stiffness * (
                self.planned_position(time=time) - data.qpos[0]
            ) + self.damping * (planned_velocity - data.qvel[0])
            data.qfrc_applied[0] = generalized_force + part.latch_torque(
                position=data.qpos[0]
            )
            if step % stride == 0:
                times.append(time)
                positions.append(float(data.qpos[0]))
                forces.append(generalized_force)
            mujoco.mj_step(model, data)
        count = len(times)
        return Recording(
            times=np.array(times),
            positions=np.array(positions) + random.normal(0.0, noise.position, count),
            generalized_forces=np.array(forces)
            + random.normal(0.0, noise.generalized_force, count),
            inertia=inertia,
        )
