"""
What a robot that holds the moving part of a joint measures, its gripper pose and the
wrench at its wrist, turned into the joint's position and the generalized force it
applies along the joint, without the weight of the hand that holds the part.
"""

from __future__ import annotations

# %% Imports
from dataclasses import dataclass

import numpy as np
from typing_extensions import Self

from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    ScrewAxis,
    Vector3Dimensional,
    Wrench,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import ScrewAxisConnection
from semantic_digital_twin.world_description.world_entity import (
    KinematicStructureEntity,
)


# %% Measurements of a grasped joint
@dataclass(kw_only=True)
class GraspedJointMeasurements:
    """
    Turns measurements of a robot that holds the child of a one degree of freedom joint
    rigidly into the joint's position and generalized force, from the joint's screw axis
    in its parent's frame and the gripper's pose when the grasp began.

    .. warning:: The grasp has to stay rigid: a gripper that slips moves without the
        joint, and its motion is read as joint motion.
    """

    screw_axis: ScrewAxis
    """
    The joint's screw axis in the frame of its parent, normalized, which stays the same
    whatever the joint's position.
    """

    parent_T_gripper_at_grasp: np.ndarray
    """
    The gripper's pose in the parent's frame when the grasp began, as a 4x4 matrix.
    """

    position_at_grasp: float = 0.0
    """
    The joint's position when the grasp began.
    """

    @classmethod
    def from_connection(
        cls,
        *,
        world: World,
        connection: ScrewAxisConnection,
        gripper: KinematicStructureEntity,
    ) -> Self:
        """
        :param world: The world that holds the joint and the robot in their current
            state.
        :param connection: The joint.
        :param gripper: The robot's body that holds the connection's child.
        :return: The measurements for a grasp that begins now.
        """
        parent_T_connection = HomogeneousTransformationMatrix3Dimensional(
            data=connection.parent_T_connection_expression.to_np()
        )
        return cls(
            screw_axis=parent_T_connection @ connection.screw_axis,
            parent_T_gripper_at_grasp=world.compute_forward_kinematics_np(
                root=connection.parent, tip=gripper
            ),
            position_at_grasp=connection.position,
        )

    def joint_position(self, *, parent_T_gripper: np.ndarray) -> float:
        """
        :param parent_T_gripper: The gripper's current pose in the parent's frame, as a
            4x4 matrix.
        :return: The joint position that moved the gripper there from where the grasp
            began: from the angle turned about the axis if the joint turns, otherwise
            from the distance moved along it.
        """
        displacement = parent_T_gripper @ np.linalg.inv(self.parent_T_gripper_at_grasp)
        parts = self.screw_axis.to_np().ravel()
        rotation_axis, translation_direction = parts[:3], parts[3:6]
        if not self.screw_axis.turns_body():
            return self.position_at_grasp + float(
                displacement[:3, 3] @ translation_direction
            )
        rotation = displacement[:3, :3]
        rotation_vector_sine = 0.5 * np.array(
            [
                rotation[2, 1] - rotation[1, 2],
                rotation[0, 2] - rotation[2, 0],
                rotation[1, 0] - rotation[0, 1],
            ]
        )
        angle = np.arctan2(
            rotation_axis @ rotation_vector_sine, 0.5 * (np.trace(rotation) - 1.0)
        )
        return self.position_at_grasp + float(angle)

    def generalized_force(
        self,
        *,
        wrench: Wrench,
        parent_T_sensor: HomogeneousTransformationMatrix3Dimensional,
    ) -> float:
        """
        :param wrench: The wrench the robot applies to the part, in the frame of its
            force/torque sensor. A sensor that reports the wrench the part exerts on the
            robot gives its negative.
        :param parent_T_sensor: The sensor's current pose in the parent's frame.
        :return: The force (sliding joint) or torque (turning joint) the wrench exerts
            along the joint.
        """
        wrench_in_parent = parent_T_sensor @ wrench
        return float(
            np.ravel(
                wrench_in_parent.generalized_force(screw_axis=self.screw_axis).to_np()
            )[0]
        )


# %% The hand between sensor and part
@dataclass(kw_only=True)
class GripperLoad:
    """
    The rigid hand between a force/torque sensor and the part it holds, whose weight and
    inertia the sensor measures along with the part, in the sensor's frame.
    """

    mass: float
    """
    The hand's mass, in kilograms.
    """

    center_of_mass: np.ndarray
    """
    The hand's centre of mass in the sensor's frame, in metres, shaped (3,).
    """

    rotational_inertia: np.ndarray
    """
    The hand's inertia tensor about its centre of mass, along the sensor's axes, in
    kilogram square metres, shaped (3, 3).
    """

    def wrench_on_part(
        self,
        *,
        measured_wrench: Wrench,
        parent_T_sensor: HomogeneousTransformationMatrix3Dimensional,
        gravity: np.ndarray,
    ) -> Wrench:
        """
        :param measured_wrench: The wrench the robot applies to the hand, in the sensor's
            frame.
        :param parent_T_sensor: The sensor's current pose in the joint parent's frame.
        :param gravity: The acceleration of gravity in the joint parent's frame, in
            metres per square second, shaped (3,).
        :return: The wrench the hand applies to the part, in the sensor's frame: the
            measured one without the hand's weight. The hand's inertia stays in it, see
            :meth:`inertia_along_joint`.
        """
        rotation = parent_T_sensor.to_np()[:3, :3]
        weight = self.mass * (rotation.T @ gravity)
        torque = np.cross(self.center_of_mass, weight)
        return Wrench(
            torque=measured_wrench.torque
            + Vector3Dimensional(
                *torque, reference_frame=measured_wrench.reference_frame
            ),
            force=measured_wrench.force
            + Vector3Dimensional(
                *weight, reference_frame=measured_wrench.reference_frame
            ),
            reference_frame=measured_wrench.reference_frame,
        )

    def inertia_along_joint(
        self,
        *,
        screw_axis: ScrewAxis,
        parent_T_sensor: HomogeneousTransformationMatrix3Dimensional,
    ) -> float:
        """
        :param screw_axis: The joint's screw axis in its parent's frame, normalized.
        :param parent_T_sensor: The sensor's pose in the parent's frame at any position
            of a rigid grasp.
        :return: The hand's inertia along the joint, the same at every position: it
            moves with the part, so an estimate of the part's inertia from the wrench
            on the part includes it.
        """
        transformation = parent_T_sensor.to_np()
        rotation = transformation[:3, :3]
        entries = screw_axis.to_np().ravel()
        rotation_rate, origin_velocity = entries[:3], entries[3:6]
        center = transformation[:3, :3] @ self.center_of_mass + transformation[:3, 3]
        center_velocity = origin_velocity + np.cross(rotation_rate, center)
        rotational_inertia = rotation @ self.rotational_inertia @ rotation.T
        return float(
            self.mass * center_velocity @ center_velocity
            + rotation_rate @ rotational_inertia @ rotation_rate
        )
