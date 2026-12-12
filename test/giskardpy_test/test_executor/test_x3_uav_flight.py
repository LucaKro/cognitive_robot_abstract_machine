"""
Giskard flying the X3 UAV to a goal pose in the air, moving its flying drive.
"""

from __future__ import annotations

import pytest

from cramph.context import StatechartContext
from cramph.executor import StatechartExecutor
from cramph.statechart import Statechart
from giskardpy.motion_control import MotionControl
from giskardpy.motion_statechart.graph_node import EndMotion
from giskardpy.motion_statechart.tasks.cartesian_tasks import CartesianPose
from giskardpy.motion_statechart.tasks.drive_tasks import FlyingBaseGoal
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Pose3Dimensional,
)
from semantic_digital_twin.robots.x3_uav import X3UAV
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.kinematic_chain import KinematicChain

# %% flying to a pose


def test_giskard_flies_the_x3_to_a_pose_above_the_floor(x3_uav_world: World):
    x3 = x3_uav_world.get_semantic_annotations_by_type(semantic_annotation_type=X3UAV)[
        0
    ]
    goal = Pose3Dimensional.from_xyz_rpy(
        x=1.0, y=-0.5, z=1.5, yaw=0.8, reference_frame=x3_uav_world.root
    )
    fly_to_goal = CartesianPose(
        kinematic_chain=KinematicChain(root=x3_uav_world.root, tip=x3.root),
        goal_pose=goal,
    )
    executor = StatechartExecutor(
        context=StatechartContext(world=x3_uav_world), extensions=[MotionControl()]
    )
    motion_statechart = Statechart(context=executor.context)
    motion_statechart.add_nodes(
        nodes=[fly_to_goal, EndMotion.when_true(node=fly_to_goal)]
    )
    executor.compile(statechart=motion_statechart)

    executor.tick_until_end(timeout=2000)

    reached = x3_uav_world.compute_forward_kinematics_np(
        root=x3_uav_world.root, tip=x3.root
    )
    assert motion_statechart.is_ended()
    assert reached[:3, 3].tolist() == pytest.approx(
        goal.to_np()[:3, 3].tolist(), abs=0.02
    )
    assert reached[:3, :3].flatten().tolist() == pytest.approx(
        goal.to_np()[:3, :3].flatten().tolist(), abs=0.02
    )


# %% flying the base while it is tilted


def test_a_flying_base_goal_ends_while_the_x3_hovers_tilted(x3_uav_world: World):
    x3 = x3_uav_world.get_semantic_annotations_by_type(semantic_annotation_type=X3UAV)[
        0
    ]
    tilt = 0.1
    x3.drive.origin = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
        z=1.0, roll=tilt, reference_frame=x3_uav_world.root
    )
    goal = Pose3Dimensional.from_xyz_rpy(
        x=1.0, y=-0.5, z=1.5, yaw=0.8, reference_frame=x3_uav_world.root
    )
    fly_to_goal = FlyingBaseGoal.moving_base_of(
        robot=x3, goal_pose=goal, threshold=0.02
    )
    executor = StatechartExecutor(
        context=StatechartContext(world=x3_uav_world), extensions=[MotionControl()]
    )
    motion_statechart = Statechart(context=executor.context)
    motion_statechart.add_nodes(
        nodes=[fly_to_goal, EndMotion.when_true(node=fly_to_goal)]
    )
    executor.compile(statechart=motion_statechart)

    executor.tick_until_end(timeout=2000)

    assert motion_statechart.is_ended()
    state = x3_uav_world.state
    drive = x3.drive
    assert state[drive.roll.id].position == pytest.approx(tilt)
    assert [state[dof.id].position for dof in [drive.x, drive.y, drive.z]] == (
        pytest.approx(goal.to_np()[:3, 3].tolist(), abs=0.02)
    )
    assert state[drive.yaw.id].position == pytest.approx(0.8, abs=0.02)
