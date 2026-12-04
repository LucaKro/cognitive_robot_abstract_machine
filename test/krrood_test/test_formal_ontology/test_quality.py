"""
Tests of bearers whose fields hold their qualities, and of qualities whose fields hold
their quale.
"""

from __future__ import annotations

# %% Imports

import pytest

from krrood.formal_ontology.exceptions import (
    NoFieldAcceptsEntity,
    RelataOutsideCategories,
)
from krrood.formal_ontology.quality import IsQualeRelationship, IsQualityRelationship

from ..dataset.qualities import (
    Colour,
    ColourRegion,
    Law,
    Percept,
    Person,
    Rose,
    Weight,
)

# %% Qualities


def test_a_quality_is_set_in_the_field_that_accepts_it():
    """
    A colour goes into the colour field of a rose.
    """
    rose = Rose()
    colour = Colour()

    rose.set_quality(quality=colour)

    assert rose.colour is colour


def test_the_qualities_are_those_of_every_quality_field():
    """
    A rose has its colour and its weight as qualities.
    """
    colour = Colour()
    weight = Weight()

    rose = Rose(colour=colour, weight=weight)

    assert rose.qualities == [colour, weight]


def test_something_no_quality_field_accepts_is_refused():
    """
    A percept is no quality of a rose.
    """
    with pytest.raises(NoFieldAcceptsEntity):
        Rose().set_quality(quality=Percept())


def test_the_qualities_leave_out_other_specific_dependents():
    """
    The percepts of a person depend on the person but are no qualities of them.
    """
    weight = Weight()

    person = Person(weight=weight, percepts=[Percept()])

    assert person.qualities == [weight]


# %% Categories of bearers and qualities


def test_a_physical_quality_of_a_physical_object_is_admitted():
    """
    Physical qualities inhere in physical endurants.
    """
    IsQualityRelationship.check_each_marked_field_relates_admitted_categories(
        clazz=Rose
    )


def test_a_physical_quality_of_a_social_object_is_refused():
    """
    A non-physical endurant has abstract qualities, never physical ones.
    """
    with pytest.raises(RelataOutsideCategories):
        IsQualityRelationship.check_each_marked_field_relates_admitted_categories(
            clazz=Law
        )


# %% Quale


def test_the_quales_of_a_quality_are_what_its_quale_fields_hold():
    """
    The colour of a rose is in the shade its quale field holds.
    """
    red = ColourRegion(name="red")

    assert Colour(shade=red).quales == [red]


def test_a_quality_whose_quale_field_holds_nothing_has_no_quales():
    """
    A colour whose shade is not known has no quale yet.
    """
    assert Colour().quales == []


def test_a_physical_quality_in_a_physical_region_is_admitted():
    """
    The quale of a physical quality is a physical region.
    """
    IsQualeRelationship.check_each_marked_field_relates_admitted_categories(
        clazz=Colour
    )
