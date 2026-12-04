"""
Tests of tasks, parameters and the agents involved in perdurants.
"""

from __future__ import annotations

# %% Imports

import pytest

from krrood.formal_ontology.description import (
    IsParametrizationRelationship,
    IsTaskExecutionRelationship,
)
from krrood.formal_ontology.exceptions import RelataOutsideCategories
from krrood.formal_ontology.participation import IsAgentInvolvementRelationship

from ..dataset.tasks import (
    AgeRange,
    Boiling,
    Cook,
    CookRole,
    HeatingWater,
    KettleExecutingATask,
    OfAge,
    Whistling,
)

# %% Tasks


def test_the_task_an_action_executes_classifies_it():
    """
    The task of boiling is among the concepts of an action that executes it.
    """
    boiling = Boiling()

    assert HeatingWater(task=boiling).concepts == [boiling]


def test_an_action_executing_a_task_is_admitted():
    """
    Actions execute tasks.
    """
    IsTaskExecutionRelationship.check_each_marked_field_relates_admitted_categories(
        clazz=HeatingWater
    )


def test_a_physical_object_executing_a_task_is_refused():
    """
    Only an action executes a task.
    """
    with pytest.raises(RelataOutsideCategories):
        IsTaskExecutionRelationship.check_each_marked_field_relates_admitted_categories(
            clazz=KettleExecutingATask
        )


def test_the_tasks_of_a_role_are_what_its_task_fields_hold():
    """
    The role of a cook comes with the task of boiling.
    """
    boiling = Boiling()

    assert CookRole(duties=[boiling]).tasks == [boiling]


# %% Agents


def test_an_involved_agent_is_a_participant():
    """
    The cook heating the water takes part in the heating.
    """
    cook = Cook()

    assert HeatingWater(cook=cook).participants == [cook]


def test_an_agentive_physical_object_involved_in_a_perdurant_is_admitted():
    """
    A person, to whom intentions are ascribed, is an agent.
    """
    IsAgentInvolvementRelationship.check_each_marked_field_relates_admitted_categories(
        clazz=HeatingWater
    )


def test_a_non_agentive_physical_object_involved_as_an_agent_is_refused():
    """
    A kettle takes part in its whistling, but not as an agent.
    """
    with pytest.raises(RelataOutsideCategories):
        IsAgentInvolvementRelationship.check_each_marked_field_relates_admitted_categories(
            clazz=Whistling
        )


# %% Parameters


def test_a_parameter_classifying_a_region_is_admitted():
    """
    Being of age classifies a range of ages.
    """
    IsParametrizationRelationship.check_each_marked_field_relates_admitted_categories(
        clazz=AgeRange
    )


def test_the_parameter_of_a_region_is_among_its_concepts():
    """
    The ages above 17 years fall under being of age.
    """
    of_age = OfAge()

    assert AgeRange(of_age=of_age).concepts == [of_age]
