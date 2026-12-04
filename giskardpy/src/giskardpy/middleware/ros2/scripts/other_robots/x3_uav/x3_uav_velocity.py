"""
Runs Giskard as a ROS node that flies the X3 UAV through its velocity controller.
"""

from __future__ import annotations

from rclpy.node import Node

from giskardpy.middleware.ros2.giskard import Giskard
from giskardpy.middleware.ros2.scripts.other_robots.x3_uav.configs import (
    X3UAVVelocityInterface,
)
from giskardpy.middleware.ros2.server_config import GiskardServerConfig
from giskardpy.qp.qp_controller_config import QPControllerConfig
from semantic_digital_twin.adapters.ros.ros_graph import RosGraph
from semantic_digital_twin.robots.x3_uav import X3UAV
from semantic_digital_twin.specifications.robots import RobotSpecification
from semantic_digital_twin.specifications.worlds import WorldSpecification


def create_giskard(node: Node) -> Giskard:
    """
    Build a Giskard that flies the X3, described by what it publishes on
    ``/robot_description``.

    :param node: The node Giskard runs on, which reads the robot description.
    """
    return Giskard(
        world_source=WorldSpecification(
            robots=[
                RobotSpecification.specify_real_robot(
                    semantic_annotation_type=X3UAV,
                    urdf=RosGraph(node=node).robot_description(),
                )
            ]
        ),
        robot_interface_config=X3UAVVelocityInterface(),
        server_config=GiskardServerConfig(),
        qp_controller_config=QPControllerConfig(target_frequency=25),
    )


def main() -> None:
    """
    Run the Giskard :func:`create_giskard` builds as a ros node until ROS shuts down.
    """
    Giskard.launch(create_giskard=create_giskard)


if __name__ == "__main__":
    main()
