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

# Information objects and sequences

DUL distinguishes a piece of information from the things that carry it
{cite:p}`gangemi_dul_owl`. The text of the Italian Constitution is one *information
object*; every paper copy of it *realizes* that text. This page covers
{py:mod}`krrood.formal_ontology.information` and
{py:mod}`krrood.formal_ontology.precedence`, which take from DUL its information objects,
what they are about, what realizes them, and precedence in a sequence. Each passes the
three tests of {doc}`dul`.

## Information objects

DUL's *InformationObject* is "a piece of information, such as a musical composition, a
text, a word, a picture, independently from how it is concretely realized". DUL makes it a
social object and states that it is no social agent, so
{py:class}`~krrood.formal_ontology.information.InformationObject` is a
{py:class}`~krrood.formal_ontology.basic_category.NonAgentiveSocialObject`.

DUL also has *InformationEntity*, which it calls "a catchall class, intended to bypass the
ambiguities" between a piece of information and its realization. krrood leaves it out,
because it would join entities that DOLCE keeps in disjoint categories.

## What an information object is about

DUL's *isAbout* relates an information object to any entity, information objects
included: the proper noun "Leonardo da Vinci" is about the person. A field marked with
{py:class}`~krrood.formal_ontology.information.IsTopicRelationship` holds what its owner,
an information object that inherits
{py:class}`~krrood.formal_ontology.information.HasTopics`, is about:

```{code-cell} ipython3
from __future__ import annotations

from dataclasses import dataclass, field

from krrood.formal_ontology.basic_category import (
    Accomplishment,
    AgentivePhysicalObject,
    NonAgentivePhysicalObject,
)
from krrood.formal_ontology.information import (
    HasRealizedInformation,
    HasTopics,
    InformationObject,
    IsRealizationRelationship,
    IsTopicRelationship,
)


@dataclass(eq=False, kw_only=True)
class Author(AgentivePhysicalObject):
    """A person who writes."""

    name: str


@dataclass(eq=False, kw_only=True)
class Biography(InformationObject, HasTopics):
    """The text of a biography."""

    subject: Author | None = field(
        default=None, metadata=IsTopicRelationship().as_dict()
    )


biography = Biography(subject=Author(name="Mary Shelley"))
biography.topics
```

Only an information object is about something, so a physical object with a topic field
fails
{py:meth}`~krrood.formal_ontology.semantic_relationship.IsSemanticRelationship.check_each_marked_field_relates_admitted_categories`.

## Realization

DUL's *InformationRealization* is "a concrete realization of an InformationObject". Its
examples are "the written document (object) containing the text of a law, a poetry reading
(event), the dark timbre (quality) of a sound". A realization can therefore be an
endurant, a perdurant or a quality, which DOLCE keeps disjoint. So realizing is no
category in krrood, but a relation: a field marked with
{py:class}`~krrood.formal_ontology.information.IsRealizationRelationship` holds an
information object its owner realizes, and the owner inherits
{py:class}`~krrood.formal_ontology.information.HasRealizedInformation`. The owner can be
an endurant, a perdurant or a quality, but not a region:

```{code-cell} ipython3
@dataclass(eq=False, kw_only=True)
class PrintedCopy(NonAgentivePhysicalObject, HasRealizedInformation):
    """A printed copy of a biography."""

    text: Biography | None = field(
        default=None, metadata=IsRealizationRelationship().as_dict()
    )


@dataclass(eq=False, kw_only=True)
class Reading(Accomplishment, HasRealizedInformation):
    """A public reading of a biography."""

    text: Biography | None = field(
        default=None, metadata=IsRealizationRelationship().as_dict()
    )


PrintedCopy(text=biography).realized_information, Reading(
    text=biography
).realized_information
```

DUL's *expresses* relates an information object to its meaning, which DUL generalizes to a
social object such as a concept. Concepts belong to DUL's Descriptions and Situations,
which krrood does not model yet, so krrood leaves *expresses* out for now.

## Precedence

DUL's *precedes* expresses "a 'sequence' schema" between entities of any kind: "year 1999
precedes 2000", "deciding what coffee to use" precedes "preparing coffee", and "in the
Milan to Rome autoroute, Bologna precedes Florence". It is transitive. Its subproperty
*directlyPrecedes* is "the intransitive precedes relation": Monday directly precedes
Tuesday, and what counts as direct "depends on the designer conceptualization".

A field holds what its owner directly precedes, just as a part-whole field holds direct
parts. A field marked with
{py:class}`~krrood.formal_ontology.precedence.IsPrecedenceRelationship` holds the entities
its owner directly precedes, and the owner inherits
{py:class}`~krrood.formal_ontology.precedence.HasSuccessors`:

```{code-cell} ipython3
from __future__ import annotations

from krrood.formal_ontology.precedence import HasSuccessors, IsPrecedenceRelationship


@dataclass(eq=False, kw_only=True)
class RecipeStep(Accomplishment, HasSuccessors):
    """A step of a recipe."""

    instruction: str
    next_steps: list[RecipeStep] = field(
        default_factory=list, metadata=IsPrecedenceRelationship().as_dict()
    )


frying = RecipeStep(instruction="Fry")
chopping = RecipeStep(instruction="Chop", next_steps=[frying])
washing = RecipeStep(instruction="Wash", next_steps=[chopping])
washing.successors
```

Frying comes after washing, but not directly, so it is no successor of washing. As with
parthood, nothing computes the transitive closure.

In DOLCE, when a perdurant happens is its temporal location, a quality whose quale is a
region of time {cite:p}`masolo2003wonderweb` (§3.2.2), and relations in time between
perdurants go through those regions. DUL's precedence is broader, since it also orders
cities along a motorway or the steps of a plan. It therefore adds to DOLCE without
contradicting it.
