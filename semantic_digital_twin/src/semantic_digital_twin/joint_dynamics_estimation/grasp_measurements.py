"""
What a robot that holds the moving part of a joint measures, its gripper pose and the
wrench at its wrist, turned into the joint's position and the generalized force it
applies along the joint.
"""

from __future__ import annotations

# %% Imports
from dataclasses import dataclass

import numpy as np
from typing_extensions import Self

from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix,
    ScrewAxis,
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
        parent_T_connection = HomogeneousTransformationMatrix(
            data=connection.parent_T_connection_expression.to_np()
        )
        return cls(
            screw_axis=parent_T_connection @ connection.screw_axis,
            parent_T_gripper_at_grasp=world.compute_forward_kinematics_np(
                connection.parent, gripper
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
        self, *, wrench: Wrench, parent_T_sensor: HomogeneousTransformationMatrix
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
