"""
Collections whose fields hold their members, such as a museum collection and its
paintings: the collections and membership relation of DUL :cite:p:`gangemi_dul_owl`.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from typing_extensions import Any, Generic, TypeVar

from krrood.formal_ontology.basic_category import NonAgentiveSocialObject, Particular
from krrood.formal_ontology.semantic_relationship import (
    HasSemanticRelationships,
    IsSemanticRelationship,
    RelataCategories,
)
from krrood.patterns.classproperty import classproperty
from krrood.patterns.mixin import Mixin
from krrood.patterns.subclass_safe_generic import SubClassSafeGeneric

# %% Collections


@dataclass(eq=False, kw_only=True)
class Collection(NonAgentiveSocialObject):
    """
    A container for entities that share one or more properties, such as the nurses of a
    hospital or a museum's collection of paintings.

    It is neither the class of its members nor the sum of them.
    """


# %% Relationship marker


@dataclass(kw_only=True)
class IsMembershipRelationship(IsSemanticRelationship):
    """
    Marks a field as holding members of its owner, a collection.

    A member is no part of the collection.
    """

    @classproperty
    def admitted_relata(cls) -> list[RelataCategories]:
        """
        :return: A collection and any entity as its member :cite:p:`gangemi_dul_owl`
            (*hasMember*).
        """
        return [
            RelataCategories(owner_category=Collection, related_category=Particular)
        ]


# %% Collections with members

TMembershipRelationship = TypeVar(
    "TMembershipRelationship",
    bound=IsMembershipRelationship,
    default=IsMembershipRelationship,
)


@dataclass(eq=False, kw_only=True)
class HasMembers(
    HasSemanticRelationships,
    Generic[TMembershipRelationship],
    SubClassSafeGeneric,
    Mixin,
):
    """
    Owner class of the membership relation: collections whose membership fields hold
    their members.
    """

    def add_member(self, *, member: Any, field_name: str = "") -> None:
        """
        Add ``member`` to the membership field whose type accepts it.

        :param member: The entity to add to this collection.
        :param field_name: The name of the membership field to add it to, which resolves
            the ambiguity when several fields accept ``type(member)``. When empty, the
            field is chosen by type alone.
        :raises UnknownSemanticRelationshipField: If ``field_name`` names no membership
            field of this collection.
        :raises NoFieldAcceptsEntity: If no membership field accepts ``type(member)``.
        :raises SeveralFieldsAcceptEntity: If several membership fields accept
            ``type(member)``.
        """
        self._add_related_entity(
            entity=member,
            relationship_type=self.get_type_of_generic_parameter(
                parameter=TMembershipRelationship
            ),
            field_name=field_name,
        )

    @property
    def members(self) -> list[Any]:
        """
        :return: The members of this collection, from all of its membership fields.
        """
        return self.related_entities(
            relationship_type=self.get_type_of_generic_parameter(
                parameter=TMembershipRelationship
            )
        )
