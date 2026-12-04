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

# DOLCE: basic categories and relations

DOLCE, the *Descriptive Ontology for Linguistic and Cognitive Engineering*, is the
foundational ontology that {py:mod}`krrood.formal_ontology` follows
{cite:p}`masolo2003wonderweb`. It sorts every particular, meaning every entity that has no
instances, into a small set of *basic categories*. It then fixes a handful of *primitive
relations* between them, each with axioms saying which categories it can relate.

This page covers the categories in {py:mod}`krrood.formal_ontology.basic_category`, and
the relations of DOLCE that krrood models as kinds of semantic relationship: parthood,
constitution and participation.

## Categories

DOLCE splits particulars into four disjoint top categories (D18, §3.2):

- **Endurants** are wholly present whenever they are present, and can change while staying
  the same: a piece of paper that turns yellow is still that paper.
- **Perdurants** happen in time and have temporal parts, of which only some are present at
  any time: of your reading of this page, the first paragraph is already over.
  Endurants take part in perdurants.
- **Qualities** are what can be perceived or measured about one particular entity, such as
  the colour of *this* rose. A quality inheres in exactly one entity, and its value, the
  *quale*, is a position in a quality space.
- **Abstract entities** have no spatial or temporal qualities. The only ones DOLCE
  works out are *quality regions*, the regions of quality spaces in which qualities have
  their values.

Below these, endurants are physical (amounts of matter, features and physical objects),
non-physical (mental and social objects), or arbitrary sums. Perdurants are *events*, which
are not cumulative, or *statives*, which are. Qualities and regions are temporal, physical
or abstract. The table lists every category in the module, with D18's abbreviation and an
example from D18's Table 1.

| Category | D18 | Example |
|---|---|---|
| {py:class}`~krrood.formal_ontology.basic_category.Particular` | PT | anything at all |
| {py:class}`~krrood.formal_ontology.basic_category.Endurant` | ED | |
| {py:class}`~krrood.formal_ontology.basic_category.PhysicalEndurant` | PED | |
| {py:class}`~krrood.formal_ontology.basic_category.AmountOfMatter` | M | some gold, some air |
| {py:class}`~krrood.formal_ontology.basic_category.Feature` | F | a hole, a boundary |
| {py:class}`~krrood.formal_ontology.basic_category.PhysicalObject` | POB | |
| {py:class}`~krrood.formal_ontology.basic_category.AgentivePhysicalObject` | APO | a human person |
| {py:class}`~krrood.formal_ontology.basic_category.NonAgentivePhysicalObject` | NAPO | a hammer, a house |
| {py:class}`~krrood.formal_ontology.basic_category.NonPhysicalEndurant` | NPED | |
| {py:class}`~krrood.formal_ontology.basic_category.NonPhysicalObject` | NPOB | |
| {py:class}`~krrood.formal_ontology.basic_category.MentalObject` | MOB | a percept |
| {py:class}`~krrood.formal_ontology.basic_category.SocialObject` | SOB | |
| {py:class}`~krrood.formal_ontology.basic_category.AgentiveSocialObject` | ASO | |
| {py:class}`~krrood.formal_ontology.basic_category.SocialAgent` | SAG | a legal person |
| {py:class}`~krrood.formal_ontology.basic_category.Society` | SC | a company, a bank |
| {py:class}`~krrood.formal_ontology.basic_category.NonAgentiveSocialObject` | NASO | a law, a currency |
| {py:class}`~krrood.formal_ontology.basic_category.ArbitrarySum` | AS | my left foot and my car |
| {py:class}`~krrood.formal_ontology.basic_category.Perdurant` | PD | |
| {py:class}`~krrood.formal_ontology.basic_category.Event` | EV | |
| {py:class}`~krrood.formal_ontology.basic_category.Achievement` | ACH | a departure |
| {py:class}`~krrood.formal_ontology.basic_category.Accomplishment` | ACC | a conference, an ascent |
| {py:class}`~krrood.formal_ontology.basic_category.Stative` | STV | |
| {py:class}`~krrood.formal_ontology.basic_category.State` | ST | being open, being sitting |
| {py:class}`~krrood.formal_ontology.basic_category.Process` | PRO | running, writing |
| {py:class}`~krrood.formal_ontology.basic_category.Quality` | Q | |
| {py:class}`~krrood.formal_ontology.basic_category.TemporalQuality` | TQ | the duration of World War I |
| {py:class}`~krrood.formal_ontology.basic_category.TemporalLocation` | TL | |
| {py:class}`~krrood.formal_ontology.basic_category.PhysicalQuality` | PQ | the weight of a pen |
| {py:class}`~krrood.formal_ontology.basic_category.SpatialLocation` | SL | |
| {py:class}`~krrood.formal_ontology.basic_category.AbstractQuality` | AQ | the value of an asset |
| {py:class}`~krrood.formal_ontology.basic_category.AbstractEntity` | AB | |
| {py:class}`~krrood.formal_ontology.basic_category.QualityRegion` | R | |
| {py:class}`~krrood.formal_ontology.basic_category.TemporalRegion` | TR | the time axis, 22 June 2002, one second |
| {py:class}`~krrood.formal_ontology.basic_category.TimeInterval` | T | |
| {py:class}`~krrood.formal_ontology.basic_category.PhysicalRegion` | PR | 80 kg |
| {py:class}`~krrood.formal_ontology.basic_category.SpaceRegion` | S | |
| {py:class}`~krrood.formal_ontology.basic_category.AbstractRegion` | AR | the value of 1 Euro |
| {py:class}`~krrood.formal_ontology.basic_category.Situation` | (DOLCE-Lite-Plus) | the execution of a plan |

D18 lists facts and sets beside regions as abstract entities, but calls them "only
indicative", so the module leaves them out. Situations come from DOLCE-Lite-Plus, which adds
them as a fifth category disjoint from the other four (D18, Appendix C);
{doc}`descriptions` covers them.

A domain class says what kind of entity its instances are by inheriting the most specific
category that fits:

```{code-cell} ipython3
from __future__ import annotations

from dataclasses import dataclass, field

from krrood.formal_ontology.basic_category import (
    Accomplishment,
    AgentivePhysicalObject,
    AmountOfMatter,
    NonAgentivePhysicalObject,
    Process,
    Quality,
)


@dataclass(eq=False, kw_only=True)
class Clay(AmountOfMatter):
    """Some clay."""


@dataclass(eq=False, kw_only=True)
class Musician(AgentivePhysicalObject):
    """A person who plays music."""

    name: str
```

### Disjointness

Every category in the module is disjoint from its siblings. D18 asserts this for the
top categories, for the kinds of endurant, physical endurant, physical object, quality and
region. For events and statives, and for states and processes, it follows from how D18
defines them, by cumulativity and by whether every temporal part is of the same type
(D18, §3.4.3, axioms Ad75 to Ad78). Mental and social objects are told apart by whether
they depend on a community of agents, and agentive from non-agentive social objects by
whether intentions are ascribed to them (§3.4.2). Societies and social agents are
disjoint because societies are generically constituted by social agents (Ad32), which
D18 defines only between disjoint categories (Dd98). A class that inherits two siblings, or a subcategory of
each, could have no instances, so it is refused as soon as it is defined:

```{code-cell} ipython3
:tags: [raises-exception]

class SingingClay(Clay, Musician):
    """Clay that is also a musician."""
```

A class can inherit a category together with one of its own subcategories, and two classes
of the same category combine freely.

## Relations

DOLCE's primitive relations hold "as soon as their relata are given" and span every domain
(D18, §3.3). This page covers three of them as kinds of semantic relationship, each with a
marker for its fields and an owner class (see {doc}`intro`).

| D18 | Read as | Marker | Owner class |
|---|---|---|---|
| P(x, y) and P(x, y, t) | x is part of y (during t) | {py:class}`~krrood.formal_ontology.part_whole.IsPartWholeRelationship` | {py:class}`~krrood.formal_ontology.part_whole.HasParts` |
| K(x, y, t) | x constitutes y during t | {py:class}`~krrood.formal_ontology.constitution.IsConstitutionRelationship` | {py:class}`~krrood.formal_ontology.constitution.HasConstituents` |
| PC(x, y, t) | x participates in y during t | {py:class}`~krrood.formal_ontology.participation.IsParticipationRelationship` | {py:class}`~krrood.formal_ontology.participation.HasParticipants` |

DOLCE's other primitives, quality inherence and quale, come with qualities; {doc}`qualities`
covers them, together with specific dependence.

A field holds what is related to its owner *now*. That is DOLCE's time-indexed relation at
the present time, so the index *t* has no counterpart. For parthood, DOLCE has an
atemporal relation for perdurants and abstract entities, and a time-indexed one for
endurants (D18, §3.3.1). An atemporal part is a part at every time, so for a field the
two behave alike, and one marker covers both.

### Constitution

Constitution relates two entities that are in the same place but have different
persistence conditions. D18's example is a statue, Goliath, made of a lump of clay,
Lumpl: Lumpl existed before Goliath was made, survives a change of shape that Goliath
does not, and Goliath survives replacing a hand, which an amount of clay does not (§3.3.3).
So the statue is constituted by the clay but is not the clay. D18 relates physical
objects to amounts of matter this way: every non-agentive physical object is constituted
by some amount of matter (Ad30).

Constitution is not parthood: the clay of a statue is no part of it, so the two
relations are siblings. An owner class of each can be combined:

```{code-cell} ipython3
from krrood.formal_ontology.constitution import (
    HasConstituents,
    IsConstitutionRelationship,
)
from krrood.formal_ontology.part_whole import HasParts, IsPartWholeRelationship


@dataclass(eq=False, kw_only=True)
class Pedestal(NonAgentivePhysicalObject):
    """The pedestal a statue stands on."""


@dataclass(eq=False, kw_only=True)
class Statue(NonAgentivePhysicalObject, HasConstituents, HasParts):
    """A statue, constituted by clay, with a pedestal as a part."""

    clay: Clay | None = field(
        default=None, metadata=IsConstitutionRelationship().as_dict()
    )
    pedestal: Pedestal | None = field(
        default=None, metadata=IsPartWholeRelationship().as_dict()
    )


goliath = Statue(pedestal=Pedestal())
goliath.add_constituent(constituent=Clay())
goliath.constituents, goliath.parts
```

### Participation

Participation relates an endurant to a perdurant it takes part in, such as a person in a
discussion. A participant is no part of the perdurant: "only occurrences can be parts of
other occurrences" (D18, §3.3.4).

```{code-cell} ipython3
from krrood.formal_ontology.participation import (
    HasParticipants,
    IsParticipationRelationship,
)


@dataclass(eq=False, kw_only=True)
class Performance(Accomplishment, HasParticipants):
    """A performance of a piece of music."""

    musicians: list[Musician] = field(
        default_factory=list, metadata=IsParticipationRelationship().as_dict()
    )


performance = Performance()
performance.add_participant(participant=Musician(name="Clara"))
performance.participants
```

### What a relation can relate

Each primitive relation of DOLCE comes with *argument restrictions*, axioms saying which
categories its two arguments may belong to (D18, §4.3). Each kind of semantic relationship
lists them as {py:attr}`~krrood.formal_ontology.semantic_relationship.IsSemanticRelationship.admitted_relata`,
pairs of the owner's category and the related entity's category:

| Kind | Admitted pairs (owner, related) | D18 |
|---|---|---|
| part-whole | both physical endurants, both non-physical endurants, both arbitrary sums, both perdurants, or both abstract entities | Ad1 to Ad3, Ad10 to Ad12 |
| constitution | both physical endurants, both non-physical endurants, both arbitrary sums, or both perdurants | Ad20 to Ad23 |
| participation | a perdurant and an endurant | Ad33 |

{py:meth}`~krrood.formal_ontology.semantic_relationship.IsSemanticRelationship.check_each_marked_field_relates_admitted_categories`
checks the fields of a class against them. A class or a field type that inherits no
category commits to none and passes, so the check only binds what a domain has
classified. A process constituted by clay is refused, because constitution relates no
perdurant to an endurant:

```{code-cell} ipython3
:tags: [raises-exception]

@dataclass(eq=False, kw_only=True)
class Erosion(Process, HasConstituents):
    """An erosion, wrongly said to be constituted by clay."""

    clay: Clay | None = field(
        default=None, metadata=IsConstitutionRelationship().as_dict()
    )


IsConstitutionRelationship.check_each_marked_field_relates_admitted_categories(
    clazz=Erosion
)
```

A narrower kind of relationship admits only pairs its broader kind admits, so a field of
the narrower kind can stand wherever one of the broader kind is expected.

## DOLCE and DUL

DUL, *DOLCE+DnS Ultralite*, is a lightweight OWL ontology derived from DOLCE
{cite:p}`gangemi_dul_owl`. SOMA, the ontology of everyday activities for robots, builds on
it {cite:p}`bessler2021soma`. DUL gives several categories more intuitive names, and in
two cases the same word means different things:

| krrood (DOLCE) | DUL |
|---|---|
| `Endurant` | *Object* |
| `Perdurant` | *Event* |
| `Event` (non-cumulative perdurants only) | no counterpart; DUL's *Event* is any perdurant |
| `QualityRegion` | *Region* |
| `IsConstitutionRelationship` (DOLCE's K) | no counterpart; DUL's *hasConstituent* relates layers, such as tissue and cells |

krrood follows DOLCE's names because DOLCE is the axiomatised theory, and because DUL's
*Event* would clash with DOLCE's.
