"""
Tests of entities whose fields hold what specifically depends on them.
"""

from __future__ import annotations

# %% Imports

import pytest

from krrood.formal_ontology.dependence import IsSpecificDependenceRelationship
from krrood.formal_ontology.exceptions import RelataOutsideCategories

from ..dataset.qualities import Painter, Percept, Person, Weight

# %% Dependents


def test_the_specific_dependents_include_the_qualities():
    """
    The weight of a person and their percepts both depend on the person.
    """
    weight = Weight()
    percept = Percept()

    person = Person(weight=weight, percepts=[percept])

    assert person.specific_dependents == [weight, percept]


# %% Categories


def test_a_mental_object_depending_on_a_person_is_admitted():
    """
    A percept and the person it depends on are both endurants.
    """
    IsSpecificDependenceRelationship.check_each_marked_field_relates_admitted_categories(
        clazz=Person
    )


def test_a_region_depending_on_anything_is_refused():
    """
    Regions are not present in time, so nothing can be present only while they are.
    """
    with pytest.raises(RelataOutsideCategories):
        IsSpecificDependenceRelationship.check_each_marked_field_relates_admitted_categories(
            clazz=Painter
        )
