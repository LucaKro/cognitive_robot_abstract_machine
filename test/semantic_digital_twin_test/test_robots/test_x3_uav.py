"""
Tests for the X3 UAV, a robot that flies on a flying drive.
"""

from __future__ import annotations

from semantic_digital_twin.robots.x3_uav import X3UAV, X3UAVBase
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import FlyingDrive

# %% the drive the X3 flies on


def test_the_x3_is_attached_by_a_flying_drive(x3_uav_world: World):
    x3 = x3_uav_world.get_semantic_annotations_by_type(semantic_annotation_type=X3UAV)[
        0
    ]
    assert isinstance(x3.drive, FlyingDrive)


def test_the_x3_drive_is_commanded_through_every_active_dof(x3_uav_world: World):
    x3 = x3_uav_world.get_semantic_annotations_by_type(semantic_annotation_type=X3UAV)[
        0
    ]
    assert set(x3.drive.controlled_dofs) == set(x3.drive.active_dofs)


def test_the_x3_drive_flies_within_the_limits_of_its_base(x3_uav_world: World):
    x3 = x3_uav_world.get_semantic_annotations_by_type(semantic_annotation_type=X3UAV)[
        0
    ]
    limits = X3UAVBase.drive_velocity_limits
    assert [
        dof.limits.upper.velocity for dof in x3.drive.translational_velocity_dofs
    ] == [limits.translation] * 3
    assert x3.drive.yaw.limits.upper.velocity == limits.rotation
