"""
The concept class of physical wholes: annotations whose fields hold parts that are
mounted into the world's kinematic structure.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING

from krrood.formal_ontology.part_whole import HasParts
from krrood.patterns.mixin import Mixin
from semantic_digital_twin.semantic_annotations.mixins import (
    HasRootKinematicStructureEntity,
)
from semantic_digital_twin.semantic_annotations.part_whole.relationship_marker import (
    IsPhysicalPartWholeRelationship,
)
from semantic_digital_twin.world_description.world_modification import (
    synchronized_attribute_modification,
)

if TYPE_CHECKING:
    from krrood.class_diagrams.wrapped_field import WrappedField

# %% Physical part-whole relationship


@dataclass(eq=False, kw_only=True)
class HasPhysicalParts(
    HasRootKinematicStructureEntity, HasParts[IsPhysicalPartWholeRelationship], Mixin
):
    """
    Base for annotations that have physical *parts* (the part-whole relation).

    Each part mixin (such as
    :class:`~semantic_digital_twin.semantic_annotations.part_whole.furniture_parts.HasDoors`)
    declares a part-whole relationship field marked with
    :class:`IsPhysicalPartWholeRelationship`. A part added to it mounts itself
    (:meth:`HasRootKinematicStructureEntity._mount_strategy`).
    """

    @synchronized_attribute_modification
    def add(
        self, *, part: HasRootKinematicStructureEntity, field_name: str = ""
    ) -> None:
        """
        Unlike :meth:`HasParts.add`, records the change in the world.
        """
        super().add(part=part, field_name=field_name)

    def _attach_part(
        self, *, part: HasRootKinematicStructureEntity, wrapped_field: WrappedField
    ) -> None:
        """
        Unlike :meth:`HasParts._attach_part`, mounts ``part`` into the world's kinematic
        structure.
        """
        part._mount_strategy(
            main_has_root_body_annotation=self,
            relationship=IsPhysicalPartWholeRelationship.attached_to_wrapped_field(
                wrapped_field=wrapped_field
            ),
        )
