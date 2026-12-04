"""
The X3 UAV, the quadcopter of the Gazebo simulator's examples: a body that flies on a
:class:`~semantic_digital_twin.world_description.connections.FlyingDrive`.
"""

from __future__ import annotations

# %% Imports
from dataclasses import dataclass

from typing_extensions import Self

from krrood.patterns.classproperty import classproperty
from krrood_spatial_math.spatial_types import Vector3Dimensional
from semantic_digital_twin.datastructures.joint_state import JointState
from semantic_digital_twin.robots.robot_part_mixins import HasMobileBase
from semantic_digital_twin.robots.robot_parts import AbstractRobot, MobileBase
from semantic_digital_twin.world_description.connection_properties import (
    DriveVelocityLimits,
)
from semantic_digital_twin.world_description.connections import FlyingDrive
from semantic_digital_twin.world_description.world_entity import (
    KinematicStructureEntity,
)

# %% Robot parts


@dataclass(eq=False, kw_only=True)
class X3UAVBase(MobileBase[FlyingDrive]):
    """
    The frame of the X3 that carries its four rotors.
    """

    @classproperty
    def forward_axis(cls) -> Vector3Dimensional:
        return Vector3Dimensional.X()

    @classproperty
    def drive_velocity_limits(cls) -> DriveVelocityLimits:
        """
        Like :attr:`MobileBase.drive_velocity_limits`, but in m/s for each of the
        translational velocities of the X3's heading.
        """
        return DriveVelocityLimits(translation=0.5, rotation=0.5)

    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, *, robot_root: KinematicStructureEntity
    ) -> Self:
        return cls(root=robot_root)

    def setup_hardware_interfaces(self) -> None:
        pass

    def setup_joint_states(self) -> list[JointState]:
        return []


# %% Robot


@dataclass(eq=False, kw_only=True)
class X3UAV(AbstractRobot, HasMobileBase[X3UAVBase]):
    """
    The X3 UAV quadcopter, steered through the velocities of its heading and its yaw.

    It declares no description file: a running X3 publishes its description, as the
    ``robot_description`` of the Gazebo demo does.
    """

    def _setup_collision_rules(self) -> None:
        pass

    @classmethod
    def get_ros_file_path(cls) -> str:
        return ""

    @classmethod
    def _get_root_body_name(cls) -> str:
        return "base_link"

    def _setup_velocity_limits(self) -> None:
        pass
