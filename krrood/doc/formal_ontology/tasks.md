---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.19.3
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# Actions, tasks and parameters

DUL refines its concepts by what they classify {cite:p}`gangemi_dul_owl`. An *event type*
classifies events, a *task* is an event type for actions, and a *parameter* classifies
regions. DUL also singles out *agents* among the participants of an event. This page
covers these parts of {py:mod}`krrood.formal_ontology.description` and
{py:mod}`krrood.formal_ontology.participation`. Each passes the three tests of {doc}`dul`.

## Event types, tasks and actions

DUL's *EventType* is "a Concept that classifies an Event", and its *Task* is "an EventType
that classifies an Action to be executed". Its example: "reaching a destination is a task
that can be executed by performing certain actions, e.g. driving a car, buying a train
ticket". An *Action* is "an Event with at least one Agent that isParticipantIn it, and that
executes a Task that typically isDefinedIn a Plan, Workflow, Project, etc.".

DUL's *Event* is DOLCE's perdurant, so {py:class}`~krrood.formal_ontology.description.Action`
is a {py:class}`~krrood.formal_ontology.basic_category.Perdurant`.
{py:class}`~krrood.formal_ontology.description.EventType`,
{py:class}`~krrood.formal_ontology.description.Task` and
{py:class}`~krrood.formal_ontology.description.Parameter` are concepts.

An action can be an accomplishment, such as an ascent, or a process, such as stirring, so
it is not placed under either. A class can be an action and an accomplishment at once.

## Relations

| DUL | Marker | Relates | Narrower kind of |
|---|---|---|---|
| *executesTask* | {py:class}`~krrood.formal_ontology.description.IsTaskExecutionRelationship` | an action to the tasks it executes | classification |
| *isParametrizedBy* | {py:class}`~krrood.formal_ontology.description.IsParametrizationRelationship` | a region to the parameters classifying it | classification |
| *involvesAgent* | {py:class}`~krrood.formal_ontology.participation.IsAgentInvolvementRelationship` | a perdurant to the agents taking part in it | participation |
| *hasTask* | {py:class}`~krrood.formal_ontology.description.IsRoleTaskRelationship` | a role to the tasks that come with it | (none) |

DUL makes the first three subproperties of *isClassifiedBy* and *hasParticipant*, so they
are narrower kinds here. Their fields are owned by
{py:class}`~krrood.formal_ontology.description.HasConcepts` and
{py:class}`~krrood.formal_ontology.participation.HasParticipants`, and listed by their
`concepts` and `participants`. *hasTask* is a subproperty of *isRelatedToConcept*, which is
symmetric and not taken over (see {doc}`dul`). So its kind stands on its own, with
{py:class}`~krrood.formal_ontology.description.HasTasks` as its owner class.

DUL's *Agent* covers both physical agents, such as a person, and social agents, such as an
organization. DOLCE keeps those in disjoint categories, so there is no agent class: agent
involvement admits DOLCE's
{py:class}`~krrood.formal_ontology.basic_category.AgentivePhysicalObject` and
{py:class}`~krrood.formal_ontology.basic_category.AgentiveSocialObject`, the endurants to
which intentions are ascribed.

```{code-cell} ipython3
from __future__ import annotations

from dataclasses import dataclass, field

from krrood.formal_ontology.basic_category import (
    Accomplishment,
    AgentivePhysicalObject,
)
from krrood.formal_ontology.description import (
    Action,
    HasConcepts,
    IsTaskExecutionRelationship,
    Task,
)
from krrood.formal_ontology.participation import (
    HasParticipants,
    IsAgentInvolvementRelationship,
)


@dataclass(eq=False, kw_only=True)
class Boiling(Task):
    """The task of bringing water to the boil."""


@dataclass(eq=False, kw_only=True)
class Cook(AgentivePhysicalObject):
    """A person who cooks."""


@dataclass(eq=False, kw_only=True)
class HeatingWater(Action, Accomplishment, HasConcepts, HasParticipants):
    """An action of heating water that executes the task of boiling."""

    task: Boiling | None = field(
        default=None, metadata=IsTaskExecutionRelationship().as_dict()
    )
    cook: Cook | None = field(
        default=None, metadata=IsAgentInvolvementRelationship().as_dict()
    )


heating = HeatingWater(task=Boiling(), cook=Cook())
heating.concepts, heating.participants
```

A kettle can take part in its own whistling, but not as an agent. A whistling that holds
its kettle in an agent involvement field therefore fails
{py:meth}`~krrood.formal_ontology.semantic_relationship.IsSemanticRelationship.check_each_marked_field_relates_admitted_categories`.

## Parameters

DUL's *Parameter* is "a Concept that classifies a Region". A region is a set of observable
values, such as the height of a building, while a parameter is a constraint or selection on
them, such as "VeryHigh". DUL's example of *isParametrizedBy* is the parameter "MajorAge"
and the region ">17 year". The region holds its parameters, and the parameters are among
its concepts.
