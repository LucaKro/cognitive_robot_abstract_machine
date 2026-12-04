"""
Tests of turning a grasping robot's measurements into a joint's position and generalized
force.
"""

from __future__ import annotations

# %% Imports
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    ScrewAxis,
    Vector3Dimensional,
    Wrench,
)
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.joint_dynamics_estimation.grasp_measurements import (
    GraspedJointMeasurements,
    GripperLoad,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import (
    FixedConnection,
    ScrewAxisConnection,
)
from semantic_digital_twin.world_description.world_entity import Body


# %% Helpers
def hinge_pose(
    *, angle: float, hinge_point: np.ndarray, start: np.ndarray
) -> np.ndarray:
    """
    :return: The pose ``start`` reaches after turning by ``angle`` about the vertical
        axis through ``hinge_point``.
    """
    displacement = np.eye(4)
    displacement[:3, :3] = Rotation.from_rotvec([0.0, 0.0, angle]).as_matrix()
    displacement[:3, 3] = hinge_point - displacement[:3, :3] @ hinge_point
    return displacement @ start


@pytest.fixture
def door_handle_start() -> np.ndarray:
    """
    A gripper pose at a door handle 0.75 m from a hinge at (1, 0, 0), turned about z.
    """
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("z", 0.3).as_matrix()
    pose[:3, 3] = [1.75, 0.0, 0.9]
    return pose


@pytest.fixture
def door_measurements(door_handle_start: np.ndarray) -> GraspedJointMeasurements:
    """
    Measurements of a door whose hinge runs vertically through (1, 0, 0).
    """
    hinge = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(x=1.0) @ ScrewAxis(
        rotation_per_unit_position=Vector3Dimensional(0.0, 0.0, 1.0)
    )
    return GraspedJointMeasurements(
        screw_axis=hinge, parent_T_gripper_at_grasp=door_handle_start
    )


# %% Joint position
@pytest.mark.parametrize("angle", [-2.0, -0.4, 0.0, 0.7, 2.5])
def test_door_angle_is_read_from_the_gripper_pose(
    door_measurements: GraspedJointMeasurements,
    door_handle_start: np.ndarray,
    angle: float,
) -> None:
    pose = hinge_pose(
        angle=angle, hinge_point=np.array([1.0, 0.0, 0.0]), start=door_handle_start
    )
    assert door_measurements.joint_position(parent_T_gripper=pose) == pytest.approx(
        angle
    )


def test_drawer_distance_is_read_from_the_gripper_pose() -> None:
    start = np.eye(4)
    measurements = GraspedJointMeasurements(
        screw_axis=ScrewAxis(
            translation_per_unit_position=Vector3Dimensional(0.0, 1.0, 0.0)
        ),
        parent_T_gripper_at_grasp=start,
        position_at_grasp=0.1,
    )
    moved = start.copy()
    moved[:3, 3] = [0.0, 0.25, 0.0]
    assert measurements.joint_position(parent_T_gripper=moved) == pytest.approx(
        measurements.position_at_grasp + 0.25
    )


# %% Generalized force
def test_pull_at_the_handle_turns_the_door_by_its_moment(
    door_measurements: GraspedJointMeasurements, door_handle_start: np.ndarray
) -> None:
    """
    A pull of 10 N along y at the handle, 0.75 m from the hinge, measured by a sensor
    turned like the gripper, turns the door with 7.5 N m.
    """
    pull = 10.0
    lever_arm = door_handle_start[0, 3] - 1.0
    sensor_rotation = door_handle_start[:3, :3]
    force_in_sensor = sensor_rotation.T @ np.array([0.0, pull, 0.0])
    wrench = Wrench(force=Vector3Dimensional(*force_in_sensor))
    parent_T_sensor = HomogeneousTransformationMatrix3Dimensional(
        data=door_handle_start
    )

    assert door_measurements.generalized_force(
        wrench=wrench, parent_T_sensor=parent_T_sensor
    ) == pytest.approx(pull * lever_arm)


# %% From a world
def test_measurements_from_a_world_start_at_the_connection_position() -> None:
    world = World()
    with world.modify_world():
        room = Body(name=PrefixedName(name="room"))
        door = Body(name=PrefixedName(name="door"))
        gripper = Body(name=PrefixedName(name="gripper"))
        hinge = ScrewAxisConnection.create_with_dofs(
            world=world,
            parent=room,
            child=door,
            screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                axis=Vector3Dimensional.Z()
            ),
            parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=1.0
            ),
        )
        world.add_connection(connection=hinge)
        world.add_connection(
            connection=FixedConnection(
                parent=door,
                child=gripper,
                parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=0.75
                ),
            )
        )
    hinge.position = 0.4
    measurements = GraspedJointMeasurements.from_connection(
        world=world, connection=hinge, gripper=gripper
    )
    hinge.position = 0.9

    assert measurements.joint_position(
        parent_T_gripper=world.compute_forward_kinematics_np(root=room, tip=gripper)
    ) == pytest.approx(0.9)


# %% The hand between sensor and part
@pytest.fixture
def hand() -> GripperLoad:
    """
    A 1.2 kg hand whose centre of mass lies 8 cm along the sensor's z axis.
    """
    return GripperLoad(
        mass=1.2,
        center_of_mass=np.array([0.0, 0.0, 0.08]),
        rotational_inertia=np.diag([2e-3, 2e-3, 1e-3]),
    )


@pytest.mark.parametrize("roll, pitch", [(0.0, 0.0), (0.4, -1.1), (2.0, 0.7)])
def test_hand_held_still_applies_nothing_to_a_part(
    hand: GripperLoad, roll: float, pitch: float
) -> None:
    """
    A sensor holding only the hand, at rest, carries its weight: removing the weight
    leaves no wrench on a part, whatever the sensor's orientation.
    """
    gravity = np.array([0.0, 0.0, -9.81])
    parent_T_sensor = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
        x=0.3, z=1.0, roll=roll, pitch=pitch
    )
    weight_in_sensor = hand.mass * (parent_T_sensor.to_np()[:3, :3].T @ gravity)
    measured = Wrench(
        torque=Vector3Dimensional(*-np.cross(hand.center_of_mass, weight_in_sensor)),
        force=Vector3Dimensional(*-weight_in_sensor),
    )

    on_part = hand.wrench_on_part(
        measured_wrench=measured, parent_T_sensor=parent_T_sensor, gravity=gravity
    )

    np.testing.assert_allclose(on_part.to_np().ravel(), np.zeros(6), atol=1e-12)


def test_hand_inertia_about_a_hinge_adds_its_mass_at_its_distance(
    hand: GripperLoad, door_measurements: GraspedJointMeasurements
) -> None:
    """
    About the vertical hinge through (1, 0, 0), the hand turns with its mass at its
    horizontal distance from the hinge and with its own inertia about the vertical.
    """
    parent_T_sensor = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
        x=1.75, z=0.9
    )
    distance = 0.75
    assert hand.inertia_along_joint(
        screw_axis=door_measurements.screw_axis, parent_T_sensor=parent_T_sensor
    ) == pytest.approx(hand.mass * distance**2 + hand.rotational_inertia[2, 2])


def test_hand_inertia_along_a_slide_is_its_mass(hand: GripperLoad) -> None:
    slide = ScrewAxis(translation_per_unit_position=Vector3Dimensional(0.0, 1.0, 0.0))
    parent_T_sensor = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
        x=0.4, yaw=0.6
    )
    assert hand.inertia_along_joint(
        screw_axis=slide, parent_T_sensor=parent_T_sensor
    ) == pytest.approx(hand.mass)
