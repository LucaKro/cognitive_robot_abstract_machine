"""
Tests of information objects, what they are about and what realizes them, and of
entities that precede others in a sequence.
"""

from __future__ import annotations

# %% Imports

import pytest

from krrood.formal_ontology.exceptions import RelataOutsideCategories
from krrood.formal_ontology.information import (
    IsRealizationRelationship,
    IsTopicRelationship,
)

from ..dataset.information import (
    Author,
    Biography,
    Portrait,
    PrintedCopy,
    PublicationYear,
    Reading,
    RecipeStep,
)

# %% Topics


def test_the_topics_of_an_information_object_are_what_its_topic_fields_hold():
    """
    A biography is about the person it describes.
    """
    author = Author(name="Mary Shelley")

    assert Biography(subject=author).topics == [author]


def test_an_information_object_about_a_person_is_admitted():
    """
    An information object can be about any entity.
    """
    IsTopicRelationship.check_each_marked_field_relates_admitted_categories(
        clazz=Biography
    )


def test_a_physical_object_with_topics_is_refused():
    """
    Only an information object is about something.
    """
    with pytest.raises(RelataOutsideCategories):
        IsTopicRelationship.check_each_marked_field_relates_admitted_categories(
            clazz=Portrait
        )


# %% Realization


def test_the_realized_information_is_what_the_realization_fields_hold():
    """
    A printed copy realizes the text printed in it.
    """
    biography = Biography()

    assert PrintedCopy(text=biography).realized_information == [biography]


@pytest.mark.parametrize(
    "realizer_type",
    [PrintedCopy, Reading],
    ids=lambda realizer_type: realizer_type.__name__,
)
def test_a_physical_object_and_an_event_can_realize_information(realizer_type: type):
    """
    A printed copy, an endurant, and a reading, a perdurant, both realize a text.
    """
    IsRealizationRelationship.check_each_marked_field_relates_admitted_categories(
        clazz=realizer_type
    )


def test_a_region_realizing_information_is_refused():
    """
    A region of time realizes nothing.
    """
    with pytest.raises(RelataOutsideCategories):
        IsRealizationRelationship.check_each_marked_field_relates_admitted_categories(
            clazz=PublicationYear
        )


# %% Precedence


def test_the_successors_are_the_steps_directly_after():
    """
    Chopping comes directly after washing; frying, after chopping, is no successor of
    washing.
    """
    frying = RecipeStep(instruction="Fry")
    chopping = RecipeStep(instruction="Chop", next_steps=[frying])

    washing = RecipeStep(instruction="Wash", next_steps=[chopping])

    assert washing.successors == [chopping]
