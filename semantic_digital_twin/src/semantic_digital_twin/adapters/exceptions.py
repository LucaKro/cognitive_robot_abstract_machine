"""
Exceptions of the adapters that read worlds from files and export them to simulators.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from typing_extensions import TYPE_CHECKING

from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.exceptions import ParsingError, UsageError

if TYPE_CHECKING:
    from semantic_digital_twin.collision_checking.collision_matrix import (
        CollisionCheck,
    )


@dataclass(kw_only=True)
class UnsupportedFBXAxis(ParsingError):
    """
    Raised when the global settings of an FBX file name an axis that does not exist.
    """

    axis_index: int = field(kw_only=True)
    """
    The index of the axis.
    """

    sign: int = field(kw_only=True)
    """
    The direction of the axis.
    """

    def error_message(self) -> str:
        return f"FBX axis index {self.axis_index} with sign {self.sign} names no coordinate axis."

    def suggest_correction(self) -> str:
        return "Use an axis index of 0, 1 or 2 and a sign of 1 or -1."


@dataclass(kw_only=True)
class UnexpectedArrayShape(ParsingError):
    """
    Raised when an array does not have the shape its use requires.
    """

    array_name: str = field(kw_only=True)
    """
    The name of the array.
    """

    expected_shape: str = field(kw_only=True)
    """
    The shape the array must have, with letters standing for any size.
    """

    actual_shape: list[int] = field(kw_only=True)
    """
    The shape the array has.
    """

    def error_message(self) -> str:
        return f"{self.array_name} has shape {tuple(self.actual_shape)}, but must have shape {self.expected_shape}."

    def suggest_correction(self) -> str:
        return f"Pass {self.array_name} with shape {self.expected_shape}."


@dataclass(kw_only=True)
class ScrewJointUnsupportedByMujocoError(UsageError):
    """
    Raised when a connection that rotates and translates at once is exported to MuJoCo,
    which has hinge and slide joints but no helical joint.
    """

    connection_name: PrefixedName
    """
    The name of the helical connection that was exported.
    """

    def error_message(self) -> str:
        return (
            f"MuJoCo has no joint for the helical connection '{self.connection_name}'."
        )

    def suggest_correction(self) -> str:
        return (
            "export only connections whose screw axis behaves like a revolute or "
            "prismatic connection."
        )


@dataclass(kw_only=True)
class DisabledPairsWithoutMatchingReasons(UsageError):
    """
    Raised when a self-collision matrix is saved with reasons that are not for exactly
    the pairs it disables.
    """

    pairs_without_reason: list[CollisionCheck]
    """
    The pairs the matrix disables that have no reason.
    """

    reasons_of_enabled_pairs: list[CollisionCheck]
    """
    The pairs that have a reason, but that the matrix does not disable.
    """

    def error_message(self) -> str:
        return (
            f"Disabled pairs without a reason: "
            f"{self._link_names(collision_checks=self.pairs_without_reason)}; "
            f"reasons for pairs that are not disabled: "
            f"{self._link_names(collision_checks=self.reasons_of_enabled_pairs)}."
        )

    def suggest_correction(self) -> str:
        return "Give a reason for every pair the matrix disables, and for no other."

    @staticmethod
    def _link_names(*, collision_checks: list[CollisionCheck]) -> list[list[str]]:
        """
        :param collision_checks: Pairs of links.
        :return: The names of the links of each pair, each sorted.
        """
        return [
            sorted(body.name.name for body in collision_check.bodies())
            for collision_check in collision_checks
        ]


@dataclass(kw_only=True)
class ActuatedJointWithoutSingleDegreeOfFreedomError(ParsingError):
    """
    Raised when an actuator of an MJCF file drives a joint that does not have exactly
    one degree of freedom, such as a free joint.
    """

    actuator_name: str
    """
    The name of the actuator.
    """

    joint_name: str
    """
    The name of the joint it drives.
    """

    degree_of_freedom_count: int
    """
    How many degrees of freedom the joint has.
    """

    def error_message(self) -> str:
        """
        Overrides :meth:`ParsingError.error_message`: names the actuator and its joint.
        """
        return (
            f"The actuator '{self.actuator_name}' drives the joint '{self.joint_name}', "
            f"which has {self.degree_of_freedom_count} degrees of freedom."
        )

    def suggest_correction(self) -> str:
        """
        Overrides :meth:`ParsingError.suggest_correction`: names the joints an actuator
        can drive.
        """
        return "Let the actuator drive a hinge or slide joint."


@dataclass(kw_only=True)
class NonPositiveMassError(UsageError):
    """
    Raised when the inertia of a body without a positive mass is converted for a
    simulator.
    """

    mass: float
    """
    The mass that was given.
    """

    def error_message(self) -> str:
        return f"A mass of {self.mass} kg was given, but a mass has to be positive."

    def suggest_correction(self) -> str:
        return "Give the body a mass above zero."
