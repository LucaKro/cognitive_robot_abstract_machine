"""
Starts the X3 UAV in Gazebo and Giskard flying it.

Run it from this folder::

    ros2 launch x3_gazebo.launch.py headless:=true
"""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

# %% the files of the demo


class DemoFile(StrEnum):
    """
    The files of this folder the launch reads.
    """

    WORLD = "x3_world.sdf"
    BRIDGE = "bridge.yaml"
    DESCRIPTION = "x3_uav.urdf"


class DemoTopic(StrEnum):
    """
    The ROS 2 topics the launch itself publishes on.
    """

    VELOCITY_CONTROLLER_SWITCH = "/X3/enable"
    """
    Turns Gazebo's multicopter velocity controller on with ``true``; until then the X3
    ignores velocity commands.
    """


class DemoModule(StrEnum):
    """
    The Python modules the launch runs, in the environment it is started from.
    """

    GISKARD = "giskardpy.middleware.ros2.scripts.other_robots.x3_uav.x3_uav_velocity"


class LaunchArgument(StrEnum):
    """
    The arguments the launch takes.
    """

    HEADLESS = "headless"
    """
    Whether Gazebo runs without its window.
    """

    WORLD = "world"
    """
    The Gazebo world holding the X3, the world of this folder by default.
    """


# %% the launch


def generate_launch_description() -> LaunchDescription:
    """
    :return: Gazebo with the X3, the bridge between Gazebo and ROS 2, the X3's
        description, the switch that turns on its velocity controller and Giskard.
    """
    folder = Path(__file__).parent
    headless = LaunchConfiguration(LaunchArgument.HEADLESS)
    world = LaunchConfiguration(LaunchArgument.WORLD)
    return LaunchDescription(
        [
            DeclareLaunchArgument(LaunchArgument.HEADLESS, default_value="false"),
            DeclareLaunchArgument(
                LaunchArgument.WORLD, default_value=str(folder / DemoFile.WORLD)
            ),
            ExecuteProcess(
                cmd=["gz", "sim", "-r", "-s", "--headless-rendering", world],
                condition=IfCondition(headless),
                output="screen",
            ),
            ExecuteProcess(
                cmd=["gz", "sim", "-r", world],
                condition=UnlessCondition(headless),
                output="screen",
            ),
            Node(
                package="ros_gz_bridge",
                executable="parameter_bridge",
                parameters=[{"config_file": str(folder / DemoFile.BRIDGE)}],
                output="screen",
            ),
            Node(
                package="robot_state_publisher",
                executable="robot_state_publisher",
                parameters=[
                    {"robot_description": (folder / DemoFile.DESCRIPTION).read_text()}
                ],
            ),
            ExecuteProcess(
                cmd=[
                    "ros2",
                    "topic",
                    "pub",
                    "--times",
                    "5",
                    DemoTopic.VELOCITY_CONTROLLER_SWITCH,
                    "std_msgs/msg/Bool",
                    "{data: true}",
                ],
            ),
            ExecuteProcess(cmd=["python3", "-m", DemoModule.GISKARD], output="screen"),
        ]
    )
