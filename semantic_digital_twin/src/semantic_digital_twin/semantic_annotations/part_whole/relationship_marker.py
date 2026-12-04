"""
The marker of the fields of a physical whole that hold its parts.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from krrood.formal_ontology.basic_category import PhysicalEndurant
from krrood.formal_ontology.part_whole import IsPartWholeRelationship
from krrood.formal_ontology.semantic_relationship import RelataCategories
from krrood.patterns.classproperty import classproperty

# %% Relationship marker


@dataclass(kw_only=True)
class IsPhysicalPartWholeRelationship(IsPartWholeRelationship):
    """
    Marks a field as holding a physical *part* of its owner, which is mounted into the
    world's kinematic structure; the instance describes how mounting a part into that
    field affects the whole.
    """

    @classproperty
    def admitted_relata(cls) -> list[RelataCategories]:
        """
        :return: A physical whole and a physical part, the only pair of
            :meth:`IsPartWholeRelationship.admitted_relata` that can be mounted into the
            world's kinematic structure.
        """
        return [
            RelataCategories(
                owner_category=PhysicalEndurant, related_category=PhysicalEndurant
            )
        ]

    removes_part_geometry_from_whole: bool = False
    """
    Whether mounting a part into this field removes the part's volume from the whole's
    collision and visual geometry.

    This is a property of the relation rather than of the part: the same
    :class:`~semantic_digital_twin.semantic_annotations.semantic_annotations.EntryWay`
    cuts the wall it is an aperture of, but not the door whose passage it marks.
    """
    mounts_part_on_parent_of_whole: bool = False
    """
    Whether a part mounted into this field hangs from the entity the whole hangs from
    instead of from the whole itself, so that it stays in place when the whole moves on
    its own joint, as the passage a door covers stays when the door swings open.
    """
