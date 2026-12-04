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

# Semantic annotations in DOLCE

krrood's formal ontology sorts entities into the basic categories of DOLCE
{cite:p}`masolo2003wonderweb`. A relation such as parthood or quality inherence admits
only some pairs of categories (see krrood's *Formal Ontology* pages). This page says where
the semantic digital twin's annotations sit among those categories, and what that implies
for their parts and qualities.

## Every annotation is a physical endurant

An annotation stands for something in the world: a cup, a drawer, a room, the flesh of an
apple. Each of these is wholly present whenever it is present and has a place in space.
In DOLCE terms it is an *endurant* with a direct spatial location, a *physical endurant*
(D18, §3.4.1). So
{py:class}`~semantic_digital_twin.world_description.world_entity.SemanticAnnotation`
inherits {py:class}`~krrood.formal_ontology.basic_category.PhysicalEndurant`:

```{code-cell} ipython3
from krrood.formal_ontology.basic_category import Feature, PhysicalEndurant
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Apple,
    EntryWay,
    Milk,
)

issubclass(Apple, PhysicalEndurant), issubclass(Milk, PhysicalEndurant)
```

This agrees with the qualities annotations already have. The ripeness or the mass density
of an annotation is a physical quality, and in DOLCE a physical quality inheres only in a
physical endurant (Ad40).

DOLCE divides physical endurants further into *physical objects*, which have unity and can
change some parts while staying the same, *amounts of matter*, referred to by mass
nouns such as "gold" or "meat", which change their identity when they change some of their
parts, and *features* (§3.4.1). The annotations are not divided
this finely as a whole, because they span all three: an apple is a physical object, but
the milk in a glass is an amount of matter, and the flesh of an apple can be read either
way.

## Openings are features

DOLCE's *features* are "parasitic entities" such as holes, boundaries and surfaces, which
depend on a physical object, their host. D18 lists "an opening" among its examples
(Table 1). An {py:class}`~semantic_digital_twin.semantic_annotations.semantic_annotations.Aperture`,
and so an entry way, is therefore a
{py:class}`~krrood.formal_ontology.basic_category.Feature`:

```{code-cell} ipython3
issubclass(EntryWay, Feature)
```

D18 adds that some features, such as a bump or an edge, are parts of their host, while
places such as "a hole in a piece of cheese" are not (§3.4.1). The semantic digital twin
still holds an entry way in a physical part-whole field of its wall. In DOLCE it would
rather be a feature the wall hosts.

## Physical parts

A physical part is mounted into the world's kinematic structure, so a whole and its
physical part are both physical endurants.
{py:class}`~semantic_digital_twin.semantic_annotations.part_whole.relationship_marker.IsPhysicalPartWholeRelationship`
admits only that pair, one of the pairs krrood's part-whole relationship admits (D18,
Ad11). A field that would hold an information object, such as assembly instructions, as a
physical part fails the relata check that runs over every annotation.
