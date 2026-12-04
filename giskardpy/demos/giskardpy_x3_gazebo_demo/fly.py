"""
Asks the Giskard of ``x3_gazebo.launch.py`` to fly the X3 UAV along a tour of poses,
ending above the landing pad.

Run it from this folder, while the launch runs::

    python3 fly.py
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from cramph.statechart import Statechart
from giskardpy.middleware.ros2.giskard_client_executor import GiskardClientExecutor
from giskardpy.motion_statechart.graph_node import EndMotion
from giskardpy.motion_statechart.tasks.drive_tasks import FlyingBaseGoal
from krrood_spatial_math.spatial_types import Pose3Dimensional
from semantic_digital_twin.adapters.ros import background_node

# %% the tour


@dataclass(kw_only=True)
class Waypoint:
    """
    A pose of the X3 in the frame it took off from.
    """

    x: float
    """
    Forward from the take-off point, in meters.
    """

    y: float
    """
    Left of the take-off point, in meters.
    """

    z: float
    """
    Height above the ground, in meters.
    """

    yaw: float
    """
    Heading, in radians.
    """


@dataclass(kw_only=True)
class Tour:
    """
    The poses the X3 flies through, one motion each.
    """

    waypoints: list[Waypoint] = field(
        default_factory=lambda: [
            Waypoint(x=0.0, y=0.0, z=1.5, yaw=0.0),
            Waypoint(x=2.0, y=-1.0, z=2.0, yaw=0.0),
            Waypoint(x=2.0, y=2.0, z=1.2, yaw=np.pi / 2),
            Waypoint(x=2.0, y=1.0, z=0.3, yaw=np.pi),
        ]
    )
    """
    Take off, then three legs that change position, height and heading, ending low above
    the landing pad of the world.
    """

    arrival_threshold: float = 0.1
    """
    How far, in meters and in radians, the X3 may be from a waypoint to count as there.

    Gazebo's X3 lags the velocities it is commanded and circles a goal by a few
    centimeters.
    """

    def fly(self, *, giskard: GiskardClientExecutor) -> None:
        """
        Fly to every waypoint in turn, each motion ending once the X3 is there.

        :param giskard: The client of the Giskard flying the X3.
        """
        world = giskard.world
        for waypoint in self.waypoints:
            fly_to_waypoint = FlyingBaseGoal.moving_base_of(
                robot=giskard.robot,
                goal_pose=Pose3Dimensional.from_xyz_rpy(
                    x=waypoint.x,
                    y=waypoint.y,
                    z=waypoint.z,
                    yaw=waypoint.yaw,
                    reference_frame=world.root,
                ),
                threshold=self.arrival_threshold,
            )
            motion_statechart = Statechart(context=giskard.context)
            motion_statechart.add_nodes(
                nodes=[fly_to_waypoint, EndMotion.when_true(node=fly_to_waypoint)]
            )
            giskard.compile(statechart=motion_statechart)
            giskard.execute()


def main() -> None:
    """
    Fly the tour, then leave ROS.
    """
    background_node.init_node("x3_tour")
    Tour().fly(giskard=GiskardClientExecutor(node_handle=background_node.get_node()))
    background_node.shutdown()


if __name__ == "__main__":
    main()
