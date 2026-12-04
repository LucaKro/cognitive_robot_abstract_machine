"""
The constitution relationship of DOLCE :cite:p:`masolo2003wonderweb` (§3.3.3): entities
whose fields hold what constitutes them, such as a statue and the clay it is made of.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from typing_extensions import Any, Generic, TypeVar

from krrood.formal_ontology.basic_category import (
    ArbitrarySum,
    NonPhysicalEndurant,
    Perdurant,
    PhysicalEndurant,
)
from krrood.formal_ontology.semantic_relationship import (
    HasSemanticRelationships,
    IsSemanticRelationship,
    RelataCategories,
)
from krrood.patterns.classproperty import classproperty
from krrood.patterns.mixin import Mixin
from krrood.patterns.subclass_safe_generic import SubClassSafeGeneric

# %% Relationship marker


@dataclass(kw_only=True)
class IsConstitutionRelationship(IsSemanticRelationship):
    """
    Marks a field as holding what constitutes its owner: an entity that is co-located
    with it but has other persistence conditions, such as the clay of a statue, which
    survives a change of shape the statue does not.
    """

    @classproperty
    def admitted_relata(cls) -> list[RelataCategories]:
        """
        :return: An entity and its constituent of the same kind: both physical
            endurants, both non-physical endurants, both arbitrary sums or both
            perdurants :cite:p:`masolo2003wonderweb` (Ad20 to Ad23).
        """
        return [
            RelataCategories(owner_category=category, related_category=category)
            for category in (
                PhysicalEndurant,
                NonPhysicalEndurant,
                ArbitrarySum,
                Perdurant,
            )
        ]


# %% Constituted entities

TConstitutionRelationship = TypeVar(
    "TConstitutionRelationship",
    bound=IsConstitutionRelationship,
    default=IsConstitutionRelationship,
)


@dataclass(eq=False, kw_only=True)
class HasConstituents(
    HasSemanticRelationships,
    Generic[TConstitutionRelationship],
    SubClassSafeGeneric,
    Mixin,
):
    """
    Owner class of the constitution relationship: entities whose constitution
    relationship fields hold what constitutes them.
    """

    def add_constituent(self, *, constituent: Any, field_name: str = "") -> None:
        """
        Add ``constituent`` to the constitution relationship field whose type accepts
        it.

        :param constituent: What constitutes this entity.
        :param field_name: The name of the constitution relationship field to add it to,
            which resolves the ambiguity when several fields accept
            ``type(constituent)``. When empty, the field is chosen by type alone.
        :raises UnknownSemanticRelationshipField: If ``field_name`` names no
            constitution relationship field of this entity.
        :raises NoFieldAcceptsEntity: If no constitution relationship field accepts
            ``type(constituent)``.
        :raises SeveralFieldsAcceptEntity: If several constitution relationship fields
            accept ``type(constituent)``.
        """
        self._add_related_entity(
            entity=constituent,
            relationship_type=self.get_type_of_generic_parameter(
                parameter=TConstitutionRelationship
            ),
            field_name=field_name,
        )

    @property
    def constituents(self) -> list[Any]:
        """
        :return: What constitutes this entity, from all of its constitution relationship
            fields.
        """
        return self.related_entities(
            relationship_type=self.get_type_of_generic_parameter(
                parameter=TConstitutionRelationship
            )
        )
