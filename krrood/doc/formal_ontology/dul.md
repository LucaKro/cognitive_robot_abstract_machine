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

# DUL: collections, components and locations

DUL, *DOLCE+DnS Ultralite*, is a lightweight OWL ontology that Aldo Gangemi derived from
DOLCE {cite:p}`gangemi_dul_owl`. Its own description lists how it departs from DOLCE: its
names are "more intuitive", temporal and spatial relations are simplified, and qualities
and regions "can be used as attributes of any entity". SOMA, the ontology of everyday
activities for robots, is based on it {cite:p}`bessler2021soma`.

{py:mod}`krrood.formal_ontology` takes from DUL only what passes three tests:

1. DOLCE has no relation for it already (see {doc}`dolce` and {doc}`qualities`).
2. It doesn't contradict DOLCE.
3. As a kind of semantic relationship, it keeps Liskov substitution: a field of a narrower
   kind can stand wherever one of its broader kind is expected.

Three relations pass: membership in a collection, being a component, and relative
location.

## Collections and membership

DUL's *Collection* is "any container for entities that share one or more common
properties", such as "the nurses" or "the Louvre Aegyptian collection". A collection is
neither the class of its members nor "an aggregate of its member entities". A painting in a
museum collection is no part of the collection, so DUL's *hasMember* is not a kind of
parthood.

DUL places collections among social objects. DOLCE divides social objects into agentive
and non-agentive ones, and DUL puts collective agents, such as groups, under social agents
instead. So {py:class}`~krrood.formal_ontology.membership.Collection` is a
{py:class}`~krrood.formal_ontology.basic_category.NonAgentiveSocialObject`.

A field marked with
{py:class}`~krrood.formal_ontology.membership.IsMembershipRelationship` holds members of
its owner, a collection that inherits
{py:class}`~krrood.formal_ontology.membership.HasMembers`. Any entity can be a member:

```{code-cell} ipython3
from __future__ import annotations

from dataclasses import dataclass, field

from krrood.formal_ontology.basic_category import NonAgentivePhysicalObject
from krrood.formal_ontology.membership import (
    Collection,
    HasMembers,
    IsMembershipRelationship,
)


@dataclass(eq=False, kw_only=True)
class Painting(NonAgentivePhysicalObject):
    """A painting."""

    title: str


@dataclass(eq=False, kw_only=True)
class MuseumCollection(Collection, HasMembers):
    """The paintings of a museum."""

    paintings: list[Painting] = field(
        default_factory=list, metadata=IsMembershipRelationship().as_dict()
    )


collection = MuseumCollection()
collection.add_member(member=Painting(title="The Night Watch"))
collection.members
```

Only a collection has members, so a physical object with a membership field fails
{py:meth}`~krrood.formal_ontology.semantic_relationship.IsSemanticRelationship.check_each_marked_field_relates_admitted_categories`.

## Components

DUL's *hasComponent* is "the hasProperPart relation without transitivity, holding between
an Object (the system) and another (the component), and assuming a Design that structures
the Object". The engine of a car is a component; a piston of the engine is a part of the
car, but no component of the car's design.

A component is a part, so
{py:class}`~krrood.formal_ontology.part_whole.IsComponentRelationship` is a narrower kind
of {py:class}`~krrood.formal_ontology.part_whole.IsPartWholeRelationship`. It relates two
endurants of the same kind (physical, non-physical or arbitrary sums), within what
parthood admits. A whole whose parts are all components inherits
{py:class}`~krrood.formal_ontology.part_whole.HasComponents`, which binds the narrower kind
for {py:meth}`~krrood.formal_ontology.part_whole.HasParts.add` and
{py:attr}`~krrood.formal_ontology.part_whole.HasParts.parts`:

```{code-cell} ipython3
from krrood.formal_ontology.part_whole import HasComponents, IsComponentRelationship


@dataclass(eq=False, kw_only=True)
class Engine(NonAgentivePhysicalObject):
    """The engine of a car."""


@dataclass(eq=False, kw_only=True)
class Car(NonAgentivePhysicalObject, HasComponents):
    """A car with an engine as a component."""

    engine: Engine | None = field(
        default=None, metadata=IsComponentRelationship().as_dict()
    )


car = Car()
car.add(part=Engine())
car.parts
```

DUL's design, the description that gives each component its place, belongs to its
*Descriptions and Situations* part, which krrood does not model. A component field records
that its entity has such a place, not the design itself.

## Relative location

DUL's *hasLocation* is "a generic, relative spatial location, holding between any
entities", such as "the cat is on the mat" or "Omar is in Samarcanda". For absolute
locations DUL points to its space regions.

This complements DOLCE, which doesn't contradict it. In DOLCE, where a physical endurant is
in absolute terms is a quality, its spatial location, whose quale is a region of space
{cite:p}`masolo2003wonderweb` (§3.2.2). Being *on* a mat or *close to* an artery is not
covered by that quality.

A field marked with {py:class}`~krrood.formal_ontology.location.IsLocationRelationship`
holds an entity its owner is located at, and a class with such fields inherits
{py:class}`~krrood.formal_ontology.location.HasLocations`:

```{code-cell} ipython3
from krrood.formal_ontology.location import HasLocations, IsLocationRelationship


@dataclass(eq=False, kw_only=True)
class Table(NonAgentivePhysicalObject):
    """A table."""


@dataclass(eq=False, kw_only=True)
class Cup(NonAgentivePhysicalObject, HasLocations):
    """A cup, located at the table it stands on."""

    table: Table | None = field(default=None, metadata=IsLocationRelationship().as_dict())


cup = Cup()
cup.add_location(location=Table())
cup.locations
```

## What krrood does not take from DUL, and why

| DUL | Reason |
|---|---|
| *hasPart*, *hasProperPart*, *hasParticipant*, *hasQuality*, *hasRegion* | DOLCE's parthood, participation, quality inherence and quale already cover them |
| *hasConstituent* | Not DOLCE's constitution: DUL defines it by a "layering of the world", such as tissue and cells, which krrood does not model |
| *overlaps*, *hasCommonBoundary*, *nearTo*, *farFrom*, *coparticipatesWith* | Symmetric: a field on one side would state what holds for both, and nothing keeps the other side consistent |
| *precedes*, *follows* | Not adopted yet: an ordering between entities of any kind |
| Descriptions and Situations (*Description*, *Situation*, *Concept*, *Role*, *classifies*, *satisfies*) | Not adopted yet: a pattern for reifying descriptions and the situations they describe |
| Information objects (*InformationObject*, *isAbout*, *expresses*, *realizes*) | Not adopted yet |
