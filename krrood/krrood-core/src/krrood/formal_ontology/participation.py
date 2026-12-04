"""
Perdurants whose fields hold the endurants that take part in them, such as a lecture and
its speaker: the participation relationship of DOLCE :cite:p:`masolo2003wonderweb`
(§3.3.4).
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from typing_extensions import Any, Generic, TypeVar

from krrood.formal_ontology.basic_category import (
    AgentivePhysicalObject,
    AgentiveSocialObject,
    Endurant,
    Perdurant,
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
class IsParticipationRelationship(IsSemanticRelationship):
    """
    Marks a field as holding an endurant that takes part in its owner, a perdurant.

    A
    participant is no part of the perdurant: only perdurants are parts of perdurants.
    """

    @classproperty
    def admitted_relata(cls) -> list[RelataCategories]:
        """
        :return: A perdurant and an endurant taking part in it
            :cite:p:`masolo2003wonderweb` (Ad33).
        """
        return [RelataCategories(owner_category=Perdurant, related_category=Endurant)]


# %% Perdurants with participants

TParticipationRelationship = TypeVar(
    "TParticipationRelationship",
    bound=IsParticipationRelationship,
    default=IsParticipationRelationship,
)


@dataclass(eq=False, kw_only=True)
class HasParticipants(
    HasSemanticRelationships,
    Generic[TParticipationRelationship],
    SubClassSafeGeneric,
    Mixin,
):
    """
    Owner class of the participation relationship: perdurants whose participation
    relationship fields hold the endurants taking part in them.
    """

    def add_participant(self, *, participant: Any, field_name: str = "") -> None:
        """
        Add ``participant`` to the participation relationship field whose type accepts
        it.

        :param participant: The endurant taking part in this perdurant.
        :param field_name: The name of the participation relationship field to add it
            to, which resolves the ambiguity when several fields accept
            ``type(participant)``. When empty, the field is chosen by type alone.
        :raises UnknownSemanticRelationshipField: If ``field_name`` names no
            participation relationship field of this perdurant.
        :raises NoFieldAcceptsEntity: If no participation relationship field accepts
            ``type(participant)``.
        :raises SeveralFieldsAcceptEntity: If several participation relationship fields
            accept ``type(participant)``.
        """
        self._add_related_entity(
            entity=participant,
            relationship_type=self.get_type_of_generic_parameter(
                parameter=TParticipationRelationship
            ),
            field_name=field_name,
        )

    @property
    def participants(self) -> list[Any]:
        """
        :return: The endurants taking part in this perdurant, from all of its
            participation relationship fields.
        """
        return self.related_entities(
            relationship_type=self.get_type_of_generic_parameter(
                parameter=TParticipationRelationship
            )
        )


# %% Agents


@dataclass(kw_only=True)
class IsAgentInvolvementRelationship(IsParticipationRelationship):
    """
    Marks a field as holding agents that take part in its owner, a perdurant, such as
    the cook of a cooking.

    An agent is an endurant to which intentions are ascribed.
    """

    @classproperty
    def admitted_relata(cls) -> list[RelataCategories]:
        """
        :return: A perdurant and an agentive physical or social object taking part in it
            :cite:p:`gangemi_dul_owl` (*involvesAgent*), within the pairs
            :class:`IsParticipationRelationship` admits.
        """
        return [
            RelataCategories(owner_category=Perdurant, related_category=agent)
            for agent in (AgentivePhysicalObject, AgentiveSocialObject)
        ]
