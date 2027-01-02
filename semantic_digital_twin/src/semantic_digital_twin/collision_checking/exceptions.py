"""
Exceptions raised only within collision checking.
"""

from __future__ import annotations

from dataclasses import dataclass

from semantic_digital_twin.exceptions import CollisionCheckingError
from semantic_digital_twin.world_description.world_entity import (
    KinematicStructureEntity,
)


# %% collision groups
@dataclass(kw_only=True)
class NoCollisionGroupError(CollisionCheckingError):
    """
    Raised when a kinematic structure entity belongs to no collision group.
    """

    entity: KinematicStructureEntity
    """
    The entity whose collision group was asked for.
    """

    def error_message(self) -> str:
        return f"{self.entity.name} belongs to no collision group."

    def suggest_correction(self) -> str:
        return (
            "Only the roots of collision groups and the bodies with collision geometry "
            "below them belong to a group; update the groups after the world model "
            "changed."
        )
