"""
Information objects, such as a text or a musical composition, what they are about, and
the entities that realize them, such as a printed copy or a performance: the information
objects of DUL :cite:p:`gangemi_dul_owl`.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from typing_extensions import Any, Generic, TypeVar

from krrood.formal_ontology.basic_category import (
    Endurant,
    NonAgentiveSocialObject,
    Particular,
    Perdurant,
    Quality,
    SocialObject,
)
from krrood.formal_ontology.semantic_relationship import (
    HasSemanticRelationships,
    IsSemanticRelationship,
    RelataCategories,
)
from krrood.patterns.classproperty import classproperty
from krrood.patterns.mixin import Mixin
from krrood.patterns.subclass_safe_generic import SubClassSafeGeneric

# %% Information objects


@dataclass(eq=False, kw_only=True)
class InformationObject(NonAgentiveSocialObject):
    """
    A piece of information, such as a text, a word, a picture or a musical composition,
    independent of how it is realized: the same text is realized by every printed copy
    of it.
    """


# %% Topics


@dataclass(kw_only=True)
class IsTopicRelationship(IsSemanticRelationship):
    """
    Marks a field as holding what its owner, an information object, is about, such as
    the person a biography is about.
    """

    @classproperty
    def admitted_relata(cls) -> list[RelataCategories]:
        """
        :return: An information object and any entity it is about, other information
            objects included :cite:p:`gangemi_dul_owl` (*isAbout*).
        """
        return [
            RelataCategories(
                owner_category=InformationObject, related_category=Particular
            )
        ]


TTopicRelationship = TypeVar(
    "TTopicRelationship", bound=IsTopicRelationship, default=IsTopicRelationship
)


@dataclass(eq=False, kw_only=True)
class HasTopics(
    HasSemanticRelationships,
    Generic[TTopicRelationship],
    SubClassSafeGeneric,
    Mixin,
):
    """
    Owner class of the topic relation: information objects whose topic fields hold what
    they are about.
    """

    @property
    def topics(self) -> list[Any]:
        """
        :return: What this information object is about, from all of its topic fields.
        """
        return self.related_entities(
            relationship_type=self.get_type_of_generic_parameter(
                parameter=TTopicRelationship
            )
        )


# %% Meaning


@dataclass(kw_only=True)
class IsMeaningRelationship(IsSemanticRelationship):
    """
    Marks a field as holding what its owner, an information object, expresses, such as
    the concept a word expresses in a dictionary.
    """

    @classproperty
    def admitted_relata(cls) -> list[RelataCategories]:
        """
        :return: An information object and a social object it expresses, such as a
            concept or a description :cite:p:`gangemi_dul_owl` (*expresses*).
        """
        return [
            RelataCategories(
                owner_category=InformationObject, related_category=SocialObject
            )
        ]


TMeaningRelationship = TypeVar(
    "TMeaningRelationship", bound=IsMeaningRelationship, default=IsMeaningRelationship
)


@dataclass(eq=False, kw_only=True)
class HasMeanings(
    HasSemanticRelationships,
    Generic[TMeaningRelationship],
    SubClassSafeGeneric,
    Mixin,
):
    """
    Owner class of the meaning relation: information objects whose meaning fields hold
    what they express.
    """

    @property
    def meanings(self) -> list[Any]:
        """
        :return: What this information object expresses, from all of its meaning fields.
        """
        return self.related_entities(
            relationship_type=self.get_type_of_generic_parameter(
                parameter=TMeaningRelationship
            )
        )


# %% Realization


@dataclass(kw_only=True)
class IsRealizationRelationship(IsSemanticRelationship):
    """
    Marks a field as holding an information object its owner realizes, as a printed copy
    realizes a text, a reading realizes a poem and the timbre of a sound realizes a
    tempo indication.
    """

    @classproperty
    def admitted_relata(cls) -> list[RelataCategories]:
        """
        :return: An endurant, a perdurant or a quality and the information object it
            realizes :cite:p:`gangemi_dul_owl` (*realizes*, *InformationRealization*).
        """
        return [
            RelataCategories(
                owner_category=realizer, related_category=InformationObject
            )
            for realizer in (Endurant, Perdurant, Quality)
        ]


TRealizationRelationship = TypeVar(
    "TRealizationRelationship",
    bound=IsRealizationRelationship,
    default=IsRealizationRelationship,
)


@dataclass(eq=False, kw_only=True)
class HasRealizedInformation(
    HasSemanticRelationships,
    Generic[TRealizationRelationship],
    SubClassSafeGeneric,
    Mixin,
):
    """
    Owner class of the realization relation: entities whose realization fields hold the
    information objects they realize.
    """

    @property
    def realized_information(self) -> list[Any]:
        """
        :return: The information objects this entity realizes, from all of its
            realization fields.
        """
        return self.related_entities(
            relationship_type=self.get_type_of_generic_parameter(
                parameter=TRealizationRelationship
            )
        )
