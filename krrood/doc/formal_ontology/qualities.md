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

# Qualities, quales and dependence

In DOLCE, what can be perceived or measured about an entity is a particular of its own: a
*quality* {cite:p}`masolo2003wonderweb` (§3.2.2). The colour of *this* rose is a quality
that inheres in the rose alone. The particular shade of red it has is its *quale*, a
position in the colour space. A quality can change its quale and stay the same quality:
the colour of the rose turns brown in a week. This page covers
{py:mod}`krrood.formal_ontology.quality` and {py:mod}`krrood.formal_ontology.dependence`.

## Qualities and quality spaces

D18 separates a quality from its value to explain sentences like these (Table 2):

- "This rose is red": the rose's colour quality is in the red region of the colour space.
- "The colour of this rose turned to brown": the same quality changed its quale.
- "Red is opposite to green": this is about regions of the space, not about qualities.

No two particulars share a quality. When two roses have exactly the same colour, they have
two colour qualities with the same quale. Each quality type comes with a *quality space*,
whose structure depends on the type: lengths usually lie in a metric linear space, colours
in a two-dimensional topological one.

Qualities are temporal, physical or abstract, depending on what they inhere in
(Ad39 to Ad41):

| Quality | Inheres in | Quale is a | Example (D18, Table 1) |
|---|---|---|---|
| {py:class}`~krrood.formal_ontology.basic_category.TemporalQuality` | a perdurant | {py:class}`~krrood.formal_ontology.basic_category.TemporalRegion` | the duration of World War I |
| {py:class}`~krrood.formal_ontology.basic_category.PhysicalQuality` | a physical endurant | {py:class}`~krrood.formal_ontology.basic_category.PhysicalRegion` | the weight of a pen |
| {py:class}`~krrood.formal_ontology.basic_category.AbstractQuality` | a non-physical endurant | {py:class}`~krrood.formal_ontology.basic_category.AbstractRegion` | the value of an asset |

A quality can also inhere in another quality of the same kind. D18 models the hue of a
colour this way: a colour has several dimensions, and each dimension is a quality that
inheres in the colour and, through it, indirectly in the rose (§3.2.2). Locations are
qualities as well: the spatial location of a physical endurant is a quality whose quale
is a region of space.

## Quality inherence

A field marked with
{py:class}`~krrood.formal_ontology.quality.IsQualityRelationship` holds a quality of its
owner, and a class with such fields inherits
{py:class}`~krrood.formal_ontology.quality.HasQualities`:

```{code-cell} ipython3
from __future__ import annotations

from dataclasses import dataclass, field

from krrood.formal_ontology.basic_category import (
    NonAgentivePhysicalObject,
    PhysicalQuality,
    PhysicalRegion,
)
from krrood.formal_ontology.quality import (
    HasQuale,
    HasQualities,
    IsQualeRelationship,
    IsQualityRelationship,
)


@dataclass(eq=False, kw_only=True)
class Shade(PhysicalRegion):
    """A region of the colour space."""

    name: str


@dataclass(eq=False, kw_only=True)
class Colour(PhysicalQuality, HasQuale):
    """The colour of a physical object."""

    shade: Shade | None = field(default=None, metadata=IsQualeRelationship().as_dict())


@dataclass(eq=False, kw_only=True)
class Rose(NonAgentivePhysicalObject, HasQualities):
    """A rose with a colour."""

    colour: Colour | None = field(
        default=None, metadata=IsQualityRelationship().as_dict()
    )


rose = Rose()
rose.set_quality(quality=Colour(shade=Shade(name="red")))
rose.qualities
```

The admitted relata follow the table above. A rose with a colour passes
{py:meth}`~krrood.formal_ontology.semantic_relationship.IsSemanticRelationship.check_each_marked_field_relates_admitted_categories`,
while a law with a colour would not, since a social object has abstract qualities only.

## The quale

A field marked with {py:class}`~krrood.formal_ontology.quality.IsQualeRelationship`
holds a quale of its owner, a quality that inherits
{py:class}`~krrood.formal_ontology.quality.HasQuale`. Changing the field changes the
quale, not the quality:

```{code-cell} ipython3
colour = rose.colour
colour.shade = Shade(name="brown")
rose.colour is colour, colour.quales
```

DOLCE has two quale relations (§3.3.5, §4.3.6). The temporal quality of a perdurant has
one quale, independent of time (Ad54). A physical or abstract quality has its quale
*during* a time, and DOLCE states no uniqueness for it. A field holds the quale now, and
{py:attr}`~krrood.formal_ontology.quality.HasQuale.quales` lists the quales of every quale
field.

A quale need not be a class of the module: in the semantic digital twin, the value of a
ripeness is an interval of its ripeness scale. A type that inherits no category commits to
none, so the check passes.

## Specific dependence

A quality "can't be present unless the entity it inheres in is also present"
(§3.2.2). DOLCE calls this *specific constant dependence*: x specifically depends on y
when, at any time x is present, y is present too (§3.3.2, Dd69). D18's example is a person
who might specifically depend on their brain.

A field marked with
{py:class}`~krrood.formal_ontology.dependence.IsSpecificDependenceRelationship` holds what
specifically depends on its owner, and a class with such fields inherits
{py:class}`~krrood.formal_ontology.dependence.HasSpecificDependents`. Quality inherence is
a narrower kind, so a bearer's qualities are among its specific dependents:

```{code-cell} ipython3
from krrood.formal_ontology.basic_category import AgentivePhysicalObject, MentalObject
from krrood.formal_ontology.dependence import IsSpecificDependenceRelationship


@dataclass(eq=False, kw_only=True)
class Weight(PhysicalQuality):
    """The weight of a physical object."""


@dataclass(eq=False, kw_only=True)
class Percept(MentalObject):
    """Something a person perceives."""


@dataclass(eq=False, kw_only=True)
class Person(AgentivePhysicalObject, HasQualities):
    """A person with a weight and percepts."""

    weight: Weight | None = field(
        default=None, metadata=IsQualityRelationship().as_dict()
    )
    percepts: list[Percept] = field(
        default_factory=list, metadata=IsSpecificDependenceRelationship().as_dict()
    )


person = Person(weight=Weight(), percepts=[Percept()])
person.qualities, person.specific_dependents
```

Dependence relates endurants, perdurants and qualities in any combination. Regions are
excluded, because they are not present in time, so the definition "does not make sense for
these entities" (note to Dd77).

DOLCE also defines *generic* constant dependence, where something depends on there being
*some* entity of a kind, as a person depends on having a heart (Dd71). It holds between
properties, not between two particulars, so it is no relation a field could stand for. The
features of D18, such as holes, depend generically on their hosts (Ad70). D18 considers
specific dependence for them, but finds cases like a whirlpool critical (footnote 25), and
states only the generic one.

## Compared with DUL

DUL relaxes qualities: its *hasQuality* relates any entity to a quality, and its
*hasRegion* relates any entity to a region {cite:p}`gangemi_dul_owl`. krrood keeps DOLCE's
restrictions. Everything krrood admits, DUL admits too, so a model built with krrood stays
a valid DUL model.
