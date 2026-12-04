"""
Tests of descriptions, the concepts they use, the entities those concepts classify, and
the situations that satisfy descriptions.
"""

from __future__ import annotations

# %% Imports

import pytest

from krrood.formal_ontology.basic_category import Endurant, Situation
from krrood.formal_ontology.description import (
    IsRoleRelationship,
    IsSatisfactionRelationship,
)
from krrood.formal_ontology.exceptions import (
    DisjointBasicCategoriesCombined,
    RelataOutsideCategories,
)
from krrood.formal_ontology.information import IsMeaningRelationship

from ..dataset.descriptions import (
    Cooking,
    DictionaryEntry,
    Egg,
    EggLabel,
    Freshness,
    IngredientRole,
    Milk,
    Pan,
    Recipe,
    Stirring,
)

# %% Situations as a category


def test_a_situation_that_is_also_an_endurant_is_refused():
    """
    Situations are disjoint from endurants, perdurants, qualities and regions.
    """
    with pytest.raises(DisjointBasicCategoriesCombined) as raised:

        class SituatedObject(Situation, Endurant):
            """
            A class that nothing could be an instance of.
            """

    assert raised.value.disjoint_categories == [Endurant, Situation]


# %% Concepts of a description


def test_the_used_concepts_include_the_defined_ones():
    """
    A recipe uses the role it defines as well as the concept it only uses.
    """
    ingredient = IngredientRole()
    freshness = Freshness()

    recipe = Recipe(ingredient=ingredient, freshness=freshness)

    assert recipe.used_concepts == [ingredient, freshness]


# %% Classification


def test_a_concept_is_added_to_the_classification_field_that_accepts_it():
    """
    Milk can be considered fresh.
    """
    milk = Milk()
    freshness = Freshness()

    milk.add_concept(concept=freshness)

    assert milk.concepts == [freshness]


def test_the_roles_an_endurant_plays_are_its_concepts():
    """
    The role of an ingredient an egg plays classifies the egg.
    """
    ingredient = IngredientRole()

    assert Egg(roles=[ingredient]).concepts == [ingredient]


def test_an_endurant_playing_a_role_is_admitted():
    """
    Roles classify endurants.
    """
    IsRoleRelationship.check_each_marked_field_relates_admitted_categories(clazz=Egg)


def test_a_perdurant_playing_a_role_is_refused():
    """
    A role classifies only endurants.
    """
    with pytest.raises(RelataOutsideCategories):
        IsRoleRelationship.check_each_marked_field_relates_admitted_categories(
            clazz=Stirring
        )


# %% Satisfaction and setting


def test_a_situation_satisfies_a_description_and_includes_entities():
    """
    A cooking follows its recipe and has its eggs in its setting.
    """
    recipe = Recipe()
    egg = Egg()

    cooking = Cooking(recipe=recipe, eggs=[egg])

    assert (cooking.satisfied_descriptions, cooking.entities_in_setting) == (
        [recipe],
        [egg],
    )


def test_a_physical_object_satisfying_a_description_is_refused():
    """
    Only situations satisfy descriptions.
    """
    with pytest.raises(RelataOutsideCategories):
        IsSatisfactionRelationship.check_each_marked_field_relates_admitted_categories(
            clazz=Pan
        )


# %% Meaning


def test_the_meanings_of_an_information_object_are_what_it_expresses():
    """
    A dictionary entry expresses a concept.
    """
    freshness = Freshness()

    assert DictionaryEntry(meaning=freshness).meanings == [freshness]


def test_an_information_object_expressing_a_physical_object_is_refused():
    """
    What an information object expresses is a social object, such as a concept.
    """
    with pytest.raises(RelataOutsideCategories):
        IsMeaningRelationship.check_each_marked_field_relates_admitted_categories(
            clazz=EggLabel
        )
