"""
Tests of entities whose fields hold what constitutes them.
"""

from __future__ import annotations

# %% Imports

import pytest

from krrood.formal_ontology.constitution import IsConstitutionRelationship
from krrood.formal_ontology.exceptions import (
    NoFieldAcceptsEntity,
    RelataOutsideCategories,
)

from ..dataset.basic_categories import (
    Bronze,
    Clay,
    Erosion,
    Pedestal,
    Statue,
    TwoMaterialStatue,
)

# %% Constituents


def test_a_constituent_is_added_to_the_field_that_accepts_it():
    """
    The clay goes into the clay field of the statue.
    """
    statue = Statue()
    clay = Clay()

    statue.add_constituent(constituent=clay)

    assert statue.clay is clay


def test_the_constituents_are_those_of_every_constitution_field():
    """
    A statue of clay and bronze is constituted by both.
    """
    clay = Clay()
    bronze = Bronze()

    statue = TwoMaterialStatue(clay=clay, bronze=bronze)

    assert statue.constituents == [clay, bronze]


def test_the_constituents_leave_out_the_parts():
    """
    The pedestal of a statue is one of its parts, not what constitutes it.
    """
    clay = Clay()

    statue = Statue(clay=clay, pedestal=Pedestal())

    assert statue.constituents == [clay]


def test_something_no_constitution_field_accepts_is_refused():
    """
    A pedestal is accepted by no constitution field of a statue.
    """
    with pytest.raises(NoFieldAcceptsEntity):
        Statue().add_constituent(constituent=Pedestal())


# %% Categories


def test_a_physical_object_constituted_by_an_amount_of_matter_is_admitted():
    """
    Constitution relates two physical endurants.
    """
    IsConstitutionRelationship.check_each_marked_field_relates_admitted_categories(
        clazz=Statue
    )


def test_a_perdurant_constituted_by_an_amount_of_matter_is_refused():
    """
    Constitution relates no perdurant to an endurant.
    """
    with pytest.raises(RelataOutsideCategories):
        IsConstitutionRelationship.check_each_marked_field_relates_admitted_categories(
            clazz=Erosion
        )
