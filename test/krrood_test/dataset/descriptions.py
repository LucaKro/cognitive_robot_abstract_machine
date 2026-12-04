"""
Recipes, cookings, eggs and dictionary entries, for the tests of descriptions, concepts
and situations in :mod:`krrood.formal_ontology`.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass, field

from krrood.formal_ontology.basic_category import (
    NonAgentivePhysicalObject,
    Process,
    Situation,
)
from krrood.formal_ontology.description import (
    Concept,
    Description,
    HasConcepts,
    HasEntitiesInSetting,
    HasRoles,
    HasSatisfiedDescriptions,
    HasUsedConcepts,
    IsClassificationRelationship,
    IsConceptDefinitionRelationship,
    IsConceptUseRelationship,
    IsRoleRelationship,
    IsSatisfactionRelationship,
    IsSettingRelationship,
    Role,
)
from krrood.formal_ontology.information import (
    HasMeanings,
    InformationObject,
    IsMeaningRelationship,
)

# %% Concepts and descriptions


@dataclass(eq=False, kw_only=True)
class IngredientRole(Role):
    """
    The role of an ingredient in a recipe.
    """


@dataclass(eq=False, kw_only=True)
class Freshness(Concept):
    """
    The concept of being fresh, which classifies food.
    """


@dataclass(eq=False, kw_only=True)
class Recipe(Description, HasUsedConcepts):
    """
    A recipe that defines the role of an ingredient and uses the concept of freshness.
    """

    ingredient: IngredientRole | None = field(
        default=None, metadata=IsConceptDefinitionRelationship().as_dict()
    )
    """
    The role of an ingredient the recipe defines.
    """

    freshness: Freshness | None = field(
        default=None, metadata=IsConceptUseRelationship().as_dict()
    )
    """
    The concept of freshness the recipe relies on.
    """


# %% Endurants


@dataclass(eq=False, kw_only=True)
class Egg(NonAgentivePhysicalObject, HasRoles):
    """
    An egg that plays the role of an ingredient.
    """

    roles: list[IngredientRole] = field(
        default_factory=list, metadata=IsRoleRelationship().as_dict()
    )
    """
    The roles the egg plays.
    """


@dataclass(eq=False, kw_only=True)
class Milk(NonAgentivePhysicalObject, HasConcepts):
    """
    Some milk, considered fresh.
    """

    freshness: Freshness | None = field(
        default=None, metadata=IsClassificationRelationship().as_dict()
    )
    """
    The concept of freshness the milk falls under.
    """


@dataclass(eq=False, kw_only=True)
class Stirring(Process, HasRoles):
    """
    A stirring that wrongly plays the role of an ingredient, although only endurants play
    roles.
    """

    roles: list[IngredientRole] = field(
        default_factory=list, metadata=IsRoleRelationship().as_dict()
    )
    """
    The roles the stirring plays.
    """


# %% Situations


@dataclass(eq=False, kw_only=True)
class Cooking(Situation, HasSatisfiedDescriptions, HasEntitiesInSetting):
    """
    A cooking that follows a recipe, with the eggs it uses in its setting.
    """

    recipe: Recipe | None = field(
        default=None, metadata=IsSatisfactionRelationship().as_dict()
    )
    """
    The recipe the cooking follows.
    """

    eggs: list[Egg] = field(
        default_factory=list, metadata=IsSettingRelationship().as_dict()
    )
    """
    The eggs used in the cooking.
    """


@dataclass(eq=False, kw_only=True)
class Pan(NonAgentivePhysicalObject, HasSatisfiedDescriptions):
    """
    A pan that wrongly holds a recipe as one it satisfies, although only situations
    satisfy descriptions.
    """

    recipe: Recipe | None = field(
        default=None, metadata=IsSatisfactionRelationship().as_dict()
    )
    """
    The recipe the pan was bought for.
    """


# %% Information objects


@dataclass(eq=False, kw_only=True)
class DictionaryEntry(InformationObject, HasMeanings):
    """
    The entry for "fresh" in a dictionary, which expresses the concept of freshness.
    """

    meaning: Freshness | None = field(
        default=None, metadata=IsMeaningRelationship().as_dict()
    )
    """
    The concept the entry expresses.
    """


@dataclass(eq=False, kw_only=True)
class EggLabel(InformationObject, HasMeanings):
    """
    The text on a label that wrongly holds an egg, a physical object, as its meaning.
    """

    meaning: Egg | None = field(
        default=None, metadata=IsMeaningRelationship().as_dict()
    )
    """
    The egg the label is on.
    """
