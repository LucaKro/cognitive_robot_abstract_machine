"""
Tests of the basic categories of DOLCE and their disjointness.
"""

from __future__ import annotations

# %% Imports

import pytest

from krrood.formal_ontology.basic_category import (
    AmountOfMatter,
    Endurant,
    Feature,
    MentalObject,
    Perdurant,
    PhysicalEndurant,
    PhysicalObject,
    PhysicalRegion,
    Process,
    Quality,
    SocialAgent,
    SocialObject,
    State,
    TemporalRegion,
    TimeInterval,
    SpaceRegion,
)
from krrood.formal_ontology.exceptions import DisjointBasicCategoriesCombined

from ..dataset.basic_categories import Bronze, Clay

# %% Disjoint categories


@pytest.mark.parametrize(
    "first, second, disjoint_categories",
    [
        (Endurant, Quality, [Endurant, Quality]),
        (Feature, Process, [Endurant, Perdurant]),
        (State, Process, [State, Process]),
        (SocialAgent, MentalObject, [MentalObject, SocialObject]),
        (TimeInterval, SpaceRegion, [TemporalRegion, PhysicalRegion]),
    ],
    ids=lambda value: value.__name__ if isinstance(value, type) else "",
)
def test_a_class_inheriting_two_disjoint_categories_is_refused(
    first: type, second: type, disjoint_categories: list[type]
):
    """
    Two categories are disjoint when they, or categories they fall under, are siblings.
    """
    with pytest.raises(DisjointBasicCategoriesCombined) as raised:

        class Impossible(first, second):
            """
            A class that nothing could be an instance of.
            """

    assert raised.value.disjoint_categories == disjoint_categories


def test_a_class_may_inherit_a_category_and_one_of_its_subcategories():
    """
    A physical object is an endurant, so inheriting both says nothing contradictory.
    """

    class Hammer(PhysicalObject, Endurant):
        """
        A hammer, stated to be a physical object and an endurant.
        """

    assert Hammer.__mro__.index(PhysicalObject) < Hammer.__mro__.index(Endurant)


def test_a_class_may_combine_two_classes_of_the_same_category():
    """
    Two amounts of matter combined are an amount of matter, such as an alloy.
    """

    class ClayBronzeMixture(Clay, Bronze):
        """
        A mixture of clay and bronze.
        """

    assert issubclass(ClayBronzeMixture, AmountOfMatter)
    assert issubclass(ClayBronzeMixture, PhysicalEndurant)
