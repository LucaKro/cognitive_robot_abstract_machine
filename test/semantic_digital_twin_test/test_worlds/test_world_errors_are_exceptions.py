"""
Invalid operations of a world raise its own exceptions.
"""

from __future__ import annotations

import pytest

from krrood.exceptions import DataclassException
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.exceptions import (
    DoesNotBelongToAWorldError,
    NoKinematicPathError,
)
from semantic_digital_twin.world_description.degree_of_freedom import DegreeOfFreedom

from .test_world import world_with_branch


# %% invalid world operations raise a world exception, not an assertion


def test_merging_a_world_into_itself_raises_a_world_exception() -> None:
    world, _ = world_with_branch(branch_length=1)

    with pytest.raises(DataclassException):
        world.merge_world(other=world)


def test_chain_against_the_kinematic_direction_raises_a_world_exception() -> None:
    world, branch_root = world_with_branch(branch_length=1)

    with pytest.raises(DataclassException):
        world.compute_chain_of_connections(root=branch_root, tip=world.root)


def test_a_chain_without_a_path_names_the_entities_it_should_connect() -> None:
    world, branch_root = world_with_branch(branch_length=1)

    with pytest.raises(NoKinematicPathError) as raised:
        world.compute_chain_of_connections(root=branch_root, tip=world.root)

    assert raised.value.root is branch_root
    assert raised.value.tip is world.root


def test_a_degree_of_freedom_outside_a_world_creates_no_variables() -> None:
    degree_of_freedom = DegreeOfFreedom(name=PrefixedName(name="slide"))

    with pytest.raises(DoesNotBelongToAWorldError) as raised:
        degree_of_freedom.create_variables()

    assert raised.value.world_entity is degree_of_freedom
