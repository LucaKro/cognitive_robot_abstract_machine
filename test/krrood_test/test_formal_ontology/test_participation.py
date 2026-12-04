"""
Tests of perdurants whose fields hold the endurants taking part in them.
"""

from __future__ import annotations

# %% Imports

import pytest

from krrood.formal_ontology.exceptions import (
    NoFieldAcceptsEntity,
    RelataOutsideCategories,
)
from krrood.formal_ontology.participation import IsParticipationRelationship

from ..dataset.basic_categories import (
    Festival,
    Movement,
    Musician,
    Performance,
)

# %% Participants


def test_a_participant_is_appended_to_the_field_that_accepts_it():
    """
    A musician joins the musicians already playing.
    """
    first = Musician(name="Clara")
    performance = Performance(musicians=[first])
    second = Musician(name="Johannes")

    performance.add_participant(participant=second)

    assert performance.musicians == [first, second]


def test_the_participants_leave_out_the_parts():
    """
    The movements of a performance are its parts, the musicians its participants.
    """
    musician = Musician(name="Clara")

    performance = Performance(musicians=[musician], movements=[Movement()])

    assert performance.participants == [musician]


def test_something_no_participation_field_accepts_is_refused():
    """
    A movement is accepted by no participation field of a performance.
    """
    with pytest.raises(NoFieldAcceptsEntity):
        Performance().add_participant(participant=Movement())


# %% Categories


def test_a_perdurant_with_endurants_as_participants_is_admitted():
    """
    Participation relates a perdurant to endurants.
    """
    IsParticipationRelationship.check_each_marked_field_relates_admitted_categories(
        clazz=Performance
    )


def test_a_perdurant_with_perdurants_as_participants_is_refused():
    """
    Perdurants are parts of perdurants, never participants in them.
    """
    with pytest.raises(RelataOutsideCategories):
        IsParticipationRelationship.check_each_marked_field_relates_admitted_categories(
            clazz=Festival
        )
