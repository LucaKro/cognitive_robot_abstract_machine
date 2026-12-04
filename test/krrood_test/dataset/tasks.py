"""
Actions, tasks, roles, cooks and ages, for the tests of tasks, parameters and agent
involvement in :mod:`krrood.formal_ontology`.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass, field

from krrood.formal_ontology.basic_category import (
    Accomplishment,
    AgentivePhysicalObject,
    NonAgentivePhysicalObject,
    TemporalRegion,
)
from krrood.formal_ontology.description import (
    Action,
    HasConcepts,
    HasTasks,
    IsParametrizationRelationship,
    IsRoleTaskRelationship,
    IsTaskExecutionRelationship,
    Parameter,
    Role,
    Task,
)
from krrood.formal_ontology.participation import (
    HasParticipants,
    IsAgentInvolvementRelationship,
)

# %% Concepts


@dataclass(eq=False, kw_only=True)
class Boiling(Task):
    """
    The task of bringing water to the boil.
    """


@dataclass(eq=False, kw_only=True)
class OfAge(Parameter):
    """
    The parameter of being of age.
    """


@dataclass(eq=False, kw_only=True)
class CookRole(Role, HasTasks):
    """
    The role of a cook, which comes with the task of boiling.
    """

    duties: list[Boiling] = field(
        default_factory=list, metadata=IsRoleTaskRelationship().as_dict()
    )
    """
    The tasks that come with the role.
    """


# %% Endurants


@dataclass(eq=False, kw_only=True)
class Cook(AgentivePhysicalObject):
    """
    A person who cooks.
    """


@dataclass(eq=False, kw_only=True)
class Kettle(NonAgentivePhysicalObject):
    """
    A kettle, to which no intentions are ascribed.
    """


# %% Perdurants


@dataclass(eq=False, kw_only=True)
class HeatingWater(Action, Accomplishment, HasConcepts, HasParticipants):
    """
    An action of heating water that executes the task of boiling, with a cook involved.
    """

    task: Boiling | None = field(
        default=None, metadata=IsTaskExecutionRelationship().as_dict()
    )
    """
    The task the action executes.
    """

    cook: Cook | None = field(
        default=None, metadata=IsAgentInvolvementRelationship().as_dict()
    )
    """
    The cook heating the water.
    """


@dataclass(eq=False, kw_only=True)
class Whistling(Accomplishment, HasParticipants):
    """
    The whistling of a kettle, which wrongly holds the kettle as an agent involved in it.
    """

    kettle: Kettle | None = field(
        default=None, metadata=IsAgentInvolvementRelationship().as_dict()
    )
    """
    The kettle that whistles.
    """


@dataclass(eq=False, kw_only=True)
class KettleExecutingATask(NonAgentivePhysicalObject, HasConcepts):
    """
    A kettle that wrongly holds a task as one it executes, although only actions execute
    tasks.
    """

    task: Boiling | None = field(
        default=None, metadata=IsTaskExecutionRelationship().as_dict()
    )
    """
    The task of boiling.
    """


# %% Regions


@dataclass(eq=False, kw_only=True)
class AgeRange(TemporalRegion, HasConcepts):
    """
    The ages above 17 years, which being of age classifies.
    """

    of_age: OfAge | None = field(
        default=None, metadata=IsParametrizationRelationship().as_dict()
    )
    """
    The parameter of being of age.
    """
