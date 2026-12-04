"""
Entities whose fields hold where they are relative to other entities, such as a cat on a
mat: the relative location of DUL :cite:p:`gangemi_dul_owl`.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from typing_extensions import Any, Generic, TypeVar

from krrood.formal_ontology.semantic_relationship import (
    HasSemanticRelationships,
    IsSemanticRelationship,
)
from krrood.patterns.mixin import Mixin
from krrood.patterns.subclass_safe_generic import SubClassSafeGeneric

# %% Relationship marker


@dataclass(kw_only=True)
class IsLocationRelationship(IsSemanticRelationship):
    """
    Marks a field as holding an entity its owner is located at, relative to it rather
    than in absolute space, such as the mat a cat is on or the city a person is in.
    """


# %% Located entities

TLocationRelationship = TypeVar(
    "TLocationRelationship",
    bound=IsLocationRelationship,
    default=IsLocationRelationship,
)


@dataclass(eq=False, kw_only=True)
class HasLocations(
    HasSemanticRelationships,
    Generic[TLocationRelationship],
    SubClassSafeGeneric,
    Mixin,
):
    """
    Owner class of the location relation: entities whose location fields hold the
    entities they are located at.
    """

    def add_location(self, *, location: Any, field_name: str = "") -> None:
        """
        Add ``location`` to the location field whose type accepts it.

        :param location: An entity this entity is located at.
        :param field_name: The name of the location field to add it to, which resolves
            the ambiguity when several fields accept ``type(location)``. When empty, the
            field is chosen by type alone.
        :raises UnknownSemanticRelationshipField: If ``field_name`` names no location
            field of this entity.
        :raises NoFieldAcceptsEntity: If no location field accepts ``type(location)``.
        :raises SeveralFieldsAcceptEntity: If several location fields accept
            ``type(location)``.
        """
        self._add_related_entity(
            entity=location,
            relationship_type=self.get_type_of_generic_parameter(
                parameter=TLocationRelationship
            ),
            field_name=field_name,
        )

    @property
    def locations(self) -> list[Any]:
        """
        :return: The entities this entity is located at, from all of its location fields.
        """
        return self.related_entities(
            relationship_type=self.get_type_of_generic_parameter(
                parameter=TLocationRelationship
            )
        )
