"""
Descriptions, the concepts they use and the situations that satisfy them, such as a
recipe, its role of an ingredient and a cooking that follows the recipe: the
Descriptions and Situations pattern of DUL :cite:p:`gangemi_dul_owl`.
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
    QualityRegion,
    Situation,
)
from krrood.formal_ontology.semantic_relationship import (
    HasSemanticRelationships,
    IsSemanticRelationship,
    RelataCategories,
)
from krrood.patterns.classproperty import classproperty
from krrood.patterns.mixin import Mixin
from krrood.patterns.subclass_safe_generic import SubClassSafeGeneric

# %% Descriptions and concepts


@dataclass(eq=False, kw_only=True)
class Description(NonAgentiveSocialObject):
    """
    A conceptualization that defines or uses concepts to give a view on a set of
    entities, such as a plan, a recipe or a diagnosis.
    """


@dataclass(eq=False, kw_only=True)
class Concept(NonAgentiveSocialObject):
    """
    A social object defined in a description, which classifies entities, such as the
    role of a student or the task of boiling water.
    """


@dataclass(eq=False, kw_only=True)
class Role(Concept):
    """
    A concept that classifies an endurant, such as the role of an ingredient in a
    recipe.
    """


@dataclass(eq=False, kw_only=True)
class EventType(Concept):
    """
    A concept that classifies a perdurant, saying how it is to be interpreted, executed
    or expected, such as the type of event a departure is.
    """


@dataclass(eq=False, kw_only=True)
class Task(EventType):
    """
    An event type that classifies actions to be executed, such as reaching a
    destination, which driving a car or taking a train can execute.
    """


@dataclass(eq=False, kw_only=True)
class Parameter(Concept):
    """
    A concept that classifies a region, as a constraint or a selection on observable
    values, such as being of age for the ages above 17 years.
    """


# %% Actions


@dataclass(eq=False, kw_only=True)
class Action(Perdurant):
    """
    A perdurant in which at least one agent takes part and which executes a task, such
    as boiling water by putting a pot on a fire.
    """


# %% Classification


@dataclass(kw_only=True)
class IsClassificationRelationship(IsSemanticRelationship):
    """
    Marks a field as holding concepts that classify its owner, such as the concepts a
    person is considered under.
    """

    @classproperty
    def admitted_relata(cls) -> list[RelataCategories]:
        """
        :return: Any entity and a concept classifying it :cite:p:`gangemi_dul_owl`
            (*isClassifiedBy*).
        """
        return [RelataCategories(owner_category=Particular, related_category=Concept)]


TClassificationRelationship = TypeVar(
    "TClassificationRelationship",
    bound=IsClassificationRelationship,
    default=IsClassificationRelationship,
)


@dataclass(eq=False, kw_only=True)
class HasConcepts(
    HasSemanticRelationships,
    Generic[TClassificationRelationship],
    SubClassSafeGeneric,
    Mixin,
):
    """
    Owner class of classification: entities whose classification fields hold the
    concepts classifying them.
    """

    def add_concept(self, *, concept: Any, field_name: str = "") -> None:
        """
        Add ``concept`` to the classification field whose type accepts it.

        :param concept: A concept that classifies this entity.
        :param field_name: The name of the classification field to add it to, which
            resolves the ambiguity when several fields accept ``type(concept)``. When
            empty, the field is chosen by type alone.
        :raises UnknownSemanticRelationshipField: If ``field_name`` names no
            classification field of this entity.
        :raises NoFieldAcceptsEntity: If no classification field accepts
            ``type(concept)``.
        :raises SeveralFieldsAcceptEntity: If several classification fields accept
            ``type(concept)``.
        """
        self._add_related_entity(
            entity=concept,
            relationship_type=self.get_type_of_generic_parameter(
                parameter=TClassificationRelationship
            ),
            field_name=field_name,
        )

    @property
    def concepts(self) -> list[Any]:
        """
        :return: The concepts classifying this entity, from all of its classification
            fields.
        """
        return self.related_entities(
            relationship_type=self.get_type_of_generic_parameter(
                parameter=TClassificationRelationship
            )
        )


@dataclass(kw_only=True)
class IsRoleRelationship(IsClassificationRelationship):
    """
    Marks a field as holding roles its owner, an endurant, plays, such as the role of a
    student a person plays.
    """

    @classproperty
    def admitted_relata(cls) -> list[RelataCategories]:
        """
        :return: An endurant and a role it plays :cite:p:`gangemi_dul_owl` (*hasRole*).
        """
        return [RelataCategories(owner_category=Endurant, related_category=Role)]


@dataclass(eq=False, kw_only=True)
class HasRoles(HasConcepts[IsRoleRelationship]):
    """
    Endurants whose concepts are all roles they play.
    """


@dataclass(kw_only=True)
class IsTaskExecutionRelationship(IsClassificationRelationship):
    """
    Marks a field as holding tasks its owner, an action, executes, such as the task of
    boiling an action of heating water executes.
    """

    @classproperty
    def admitted_relata(cls) -> list[RelataCategories]:
        """
        :return: An action and a task it executes :cite:p:`gangemi_dul_owl`
            (*executesTask*).
        """
        return [RelataCategories(owner_category=Action, related_category=Task)]


@dataclass(kw_only=True)
class IsParametrizationRelationship(IsClassificationRelationship):
    """
    Marks a field as holding parameters that classify its owner, a region, such as being
    of age for the ages above 17 years.
    """

    @classproperty
    def admitted_relata(cls) -> list[RelataCategories]:
        """
        :return: A region and a parameter classifying it :cite:p:`gangemi_dul_owl`
            (*isParametrizedBy*).
        """
        return [
            RelataCategories(owner_category=QualityRegion, related_category=Parameter)
        ]


# %% Tasks of roles


@dataclass(kw_only=True)
class IsRoleTaskRelationship(IsSemanticRelationship):
    """
    Marks a field as holding tasks that come with its owner, a role, such as giving
    exams for the role of a student.
    """

    @classproperty
    def admitted_relata(cls) -> list[RelataCategories]:
        """
        :return: A role and a task that comes with it :cite:p:`gangemi_dul_owl`
            (*hasTask*).
        """
        return [RelataCategories(owner_category=Role, related_category=Task)]


TRoleTaskRelationship = TypeVar(
    "TRoleTaskRelationship",
    bound=IsRoleTaskRelationship,
    default=IsRoleTaskRelationship,
)


@dataclass(eq=False, kw_only=True)
class HasTasks(
    HasSemanticRelationships,
    Generic[TRoleTaskRelationship],
    SubClassSafeGeneric,
    Mixin,
):
    """
    Owner class of the tasks of roles: roles whose task fields hold the tasks that come
    with them.
    """

    @property
    def tasks(self) -> list[Any]:
        """
        :return: The tasks that come with this role, from all of its task fields.
        """
        return self.related_entities(
            relationship_type=self.get_type_of_generic_parameter(
                parameter=TRoleTaskRelationship
            )
        )


# %% Concepts of a description


@dataclass(kw_only=True)
class IsConceptUseRelationship(IsSemanticRelationship):
    """
    Marks a field as holding concepts its owner, a description, uses, such as the role
    of a vehicle a traffic law uses.
    """

    @classproperty
    def admitted_relata(cls) -> list[RelataCategories]:
        """
        :return: A description and a concept it uses :cite:p:`gangemi_dul_owl`
            (*usesConcept*).
        """
        return [RelataCategories(owner_category=Description, related_category=Concept)]


TConceptUseRelationship = TypeVar(
    "TConceptUseRelationship",
    bound=IsConceptUseRelationship,
    default=IsConceptUseRelationship,
)


@dataclass(eq=False, kw_only=True)
class HasUsedConcepts(
    HasSemanticRelationships,
    Generic[TConceptUseRelationship],
    SubClassSafeGeneric,
    Mixin,
):
    """
    Owner class of concept use: descriptions whose concept use fields hold the concepts
    they use.
    """

    @property
    def used_concepts(self) -> list[Any]:
        """
        :return: The concepts this description uses, from all of its concept use fields,
            those it defines included.
        """
        return self.related_entities(
            relationship_type=self.get_type_of_generic_parameter(
                parameter=TConceptUseRelationship
            )
        )


@dataclass(kw_only=True)
class IsConceptDefinitionRelationship(IsConceptUseRelationship):
    """
    Marks a field as holding concepts its owner, a description, defines, such as the
    role of an ingredient a recipe defines.

    A description uses every concept it defines.
    """


# %% Situations


@dataclass(kw_only=True)
class IsSatisfactionRelationship(IsSemanticRelationship):
    """
    Marks a field as holding descriptions its owner, a situation, satisfies, such as the
    plan an execution of it satisfies.
    """

    @classproperty
    def admitted_relata(cls) -> list[RelataCategories]:
        """
        :return: A situation and a description it satisfies :cite:p:`gangemi_dul_owl`
            (*satisfies*).
        """
        return [
            RelataCategories(owner_category=Situation, related_category=Description)
        ]


TSatisfactionRelationship = TypeVar(
    "TSatisfactionRelationship",
    bound=IsSatisfactionRelationship,
    default=IsSatisfactionRelationship,
)


@dataclass(eq=False, kw_only=True)
class HasSatisfiedDescriptions(
    HasSemanticRelationships,
    Generic[TSatisfactionRelationship],
    SubClassSafeGeneric,
    Mixin,
):
    """
    Owner class of satisfaction: situations whose satisfaction fields hold the
    descriptions they satisfy.
    """

    @property
    def satisfied_descriptions(self) -> list[Any]:
        """
        :return: The descriptions this situation satisfies, from all of its satisfaction
            fields.
        """
        return self.related_entities(
            relationship_type=self.get_type_of_generic_parameter(
                parameter=TSatisfactionRelationship
            )
        )


@dataclass(kw_only=True)
class IsSettingRelationship(IsSemanticRelationship):
    """
    Marks a field as holding entities its owner, a situation, is the setting for, such
    as the coffee beans of a morning's coffee making.
    """

    @classproperty
    def admitted_relata(cls) -> list[RelataCategories]:
        """
        :return: A situation and any entity it is the setting for
            :cite:p:`gangemi_dul_owl` (*isSettingFor*).
        """
        return [RelataCategories(owner_category=Situation, related_category=Particular)]


TSettingRelationship = TypeVar(
    "TSettingRelationship", bound=IsSettingRelationship, default=IsSettingRelationship
)


@dataclass(eq=False, kw_only=True)
class HasEntitiesInSetting(
    HasSemanticRelationships,
    Generic[TSettingRelationship],
    SubClassSafeGeneric,
    Mixin,
):
    """
    Owner class of the setting relation: situations whose setting fields hold the
    entities they are the setting for.
    """

    @property
    def entities_in_setting(self) -> list[Any]:
        """
        :return: The entities this situation is the setting for, from all of its setting
            fields.
        """
        return self.related_entities(
            relationship_type=self.get_type_of_generic_parameter(
                parameter=TSettingRelationship
            )
        )
