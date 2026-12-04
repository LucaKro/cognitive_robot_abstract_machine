"""
Tests of the relations :mod:`krrood.formal_ontology` takes from DUL: membership,
components and relative location.
"""

from __future__ import annotations

# %% Imports

import pytest

from krrood.formal_ontology.exceptions import (
    NoFieldAcceptsEntity,
    RelataOutsideCategories,
)
from krrood.formal_ontology.membership import IsMembershipRelationship
from krrood.formal_ontology.part_whole import IsComponentRelationship

from ..dataset.dul_relations import (
    Car,
    CarWithWarrantyAsComponent,
    Cup,
    Engine,
    MuseumCollection,
    Painting,
    Shelf,
    Table,
    Wheel,
)

# %% Membership


def test_a_member_is_appended_to_the_field_that_accepts_it():
    """
    A painting joins the paintings already in a collection.
    """
    first = Painting(title="The Night Watch")
    collection = MuseumCollection(paintings=[first])
    second = Painting(title="The Milkmaid")

    collection.add_member(member=second)

    assert collection.members == [first, second]


def test_a_collection_with_members_is_admitted():
    """
    Membership relates a collection to any entity.
    """
    IsMembershipRelationship.check_each_marked_field_relates_admitted_categories(
        clazz=MuseumCollection
    )


def test_a_physical_object_with_members_is_refused():
    """
    Only a collection has members.
    """
    with pytest.raises(RelataOutsideCategories):
        IsMembershipRelationship.check_each_marked_field_relates_admitted_categories(
            clazz=Shelf
        )


# %% Components


def test_the_components_of_a_system_are_its_parts():
    """
    A component field is a part-whole field, so the engine and wheels are parts.
    """
    engine = Engine()
    wheel = Wheel()

    car = Car(engine=engine, wheels=[wheel])

    assert car.parts == [engine, wheel]


def test_a_component_is_added_to_the_component_field_that_accepts_it():
    """
    A wheel goes into the wheels of a car.
    """
    car = Car()
    wheel = Wheel()

    car.add(part=wheel)

    assert car.wheels == [wheel]


def test_a_physical_system_with_a_physical_component_is_admitted():
    """
    A system and its component are endurants of the same kind.
    """
    IsComponentRelationship.check_each_marked_field_relates_admitted_categories(
        clazz=Car
    )


def test_a_physical_system_with_a_social_object_as_component_is_refused():
    """
    The components of a physical system are physical.
    """
    with pytest.raises(RelataOutsideCategories):
        IsComponentRelationship.check_each_marked_field_relates_admitted_categories(
            clazz=CarWithWarrantyAsComponent
        )


# %% Location


def test_a_location_is_set_in_the_field_that_accepts_it():
    """
    The table a cup stands on is where the cup is located.
    """
    cup = Cup()
    table = Table()

    cup.add_location(location=table)

    assert cup.locations == [table]


def test_something_no_location_field_accepts_is_refused():
    """
    A painting is accepted by no location field of a cup.
    """
    with pytest.raises(NoFieldAcceptsEntity):
        Cup().add_location(location=Painting(title="The Milkmaid"))
