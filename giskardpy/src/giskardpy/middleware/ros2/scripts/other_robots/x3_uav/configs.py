"""
The robot interface of the X3 UAV flying in the Gazebo simulator.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from giskardpy.middleware.ros2.robot_interface_config import (
    ClosedLoopRobotInterfaceConfig,
)


class X3UAVTopic(StrEnum):
    """
    The ROS 2 topics the X3 is read from and commanded on, as the Gazebo demo bridges
    them.
    """

    ODOMETRY = "/X3/odom"
    """
    The pose and velocity of the X3 in the frame it took off from.
    """

    VELOCITY_COMMAND = "/X3/cmd_vel"
    """
    The velocities along the X3's heading and its yaw rate, which Gazebo's multicopter
    velocity controller flies.
    """


@dataclass(kw_only=True)
class X3UAVVelocityInterface(ClosedLoopRobotInterfaceConfig):
    """
    Reads the odometry of the X3 into its flying drive and commands the drive through the
    velocity controller of the multicopter.
    """

    def setup(self) -> None:
        drive = self.robot.drive
        self.sync_odometry_topic(joint=drive, odometry_topic=X3UAVTopic.ODOMETRY)
        self.add_drive_velocity_command_topic(
            command_topic=X3UAVTopic.VELOCITY_COMMAND, drive=drive
        )
