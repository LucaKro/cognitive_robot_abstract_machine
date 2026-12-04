"""
Tests of wholes whose fields hold their parts.
"""

from __future__ import annotations

# %% Imports

import pytest

from krrood.formal_ontology.exceptions import (
    NoFieldAcceptsEntity,
    RelataOutsideCategories,
)
from krrood.formal_ontology.part_whole import IsPartWholeRelationship

from ..dataset.basic_categories import (
    Performance,
    Statue,
    StatueWithOwnershipAsPart,
)

from ..dataset.part_whole import (
    Caption,
    Column,
    ColumnSequence,
    IsOrderedPartWholeRelationship,
    Table,
    TableThatAttachesItsColumns,
)

# %% Parts


def test_the_parts_of_a_whole_include_fields_marked_with_a_subclass_of_the_marker():
    """
    The columns are marked with a subclass of the part-whole marker and are parts all
    the same.
    """
    caption = Caption(text="Results")
    first = Column(header="Name")
    second = Column(header="Value")
    table = Table(caption=caption, columns=[first, second])

    assert table.parts == [caption, first, second]


# %% Adding parts


def test_a_part_is_added_to_the_field_that_accepts_it():
    """
    A column goes into the columns, after the ones already there.
    """
    first = Column(header="Name")
    table = Table(columns=[first])
    second = Column(header="Value")

    table.add(part=second)

    assert table.columns == [first, second]


def test_a_whole_attaches_a_part_it_is_given():
    """
    A whole that attaches its parts does so for every part it is given.
    """
    table = TableThatAttachesItsColumns()
    column = Column(header="Name")

    table.add(part=column)

    assert column.table is table


def test_something_that_is_no_part_of_the_whole_is_refused():
    """
    A string is accepted by no part-whole field of a table.
    """
    with pytest.raises(NoFieldAcceptsEntity):
        Table().add(part="Name")


# %% Narrower kinds


def test_a_whole_inherits_the_narrower_kind_its_domain_binds():
    """
    A column sequence inherits the ordered kind from its domain's owner class and adds
    its parts to the fields of that kind.
    """
    column = Column(header="Name")
    sequence = ColumnSequence()

    sequence.add(part=column)

    assert ColumnSequence.owned_relationship_types() == [IsOrderedPartWholeRelationship]
    assert sequence.parts == [column]


# %% Categories


@pytest.mark.parametrize(
    "whole_type",
    [Statue, Performance, Table],
    ids=lambda whole_type: whole_type.__name__,
)
def test_a_whole_and_parts_of_the_same_kind_are_admitted(whole_type: type):
    """
    A physical object with a physical part and a perdurant with perdurants as parts are
    admitted, and so is a table, which commits to no basic category.
    """
    IsPartWholeRelationship.check_each_marked_field_relates_admitted_categories(
        clazz=whole_type
    )


def test_a_physical_whole_with_a_social_object_as_part_is_refused():
    """
    The parts of a physical endurant are physical endurants.
    """
    with pytest.raises(RelataOutsideCategories):
        IsPartWholeRelationship.check_each_marked_field_relates_admitted_categories(
            clazz=StatueWithOwnershipAsPart
        )
