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

# Descriptions and situations

The *DnS* in *DOLCE+DnS Ultralite* stands for *Descriptions and Situations*, the part of
DUL that models conceptualizations and the contexts they apply to {cite:p}`gangemi_dul_owl`.
A recipe is a *description*. It defines the *role* of an ingredient, and a particular
cooking that follows the recipe is a *situation* that *satisfies* it. This page covers
{py:mod}`krrood.formal_ontology.description`. Each relation on it passes the three tests of
{doc}`dul`.

## Descriptions, concepts and roles

DUL's *Description* is "a SocialObject that represents a conceptualization", which
"define[s] or use[s] concepts" and "can be 'satisfied' by situations". Its examples are a
plan and a diagnosis. A *Concept* is "a SocialObject" that "isDefinedIn some Description"
and *classifies* entities. A *Role* is "a Concept that classifies an Object", where DUL's
*Object* is DOLCE's endurant.

DUL states that descriptions and concepts are no social agents. So
{py:class}`~krrood.formal_ontology.description.Description` and
{py:class}`~krrood.formal_ontology.description.Concept` are
{py:class}`~krrood.formal_ontology.basic_category.NonAgentiveSocialObject`s, and
{py:class}`~krrood.formal_ontology.description.Role` is a concept.

## Situations

DUL's *Situation* is "a view, consistent with ('satisfying') a Description, on a set of
entities", such as the execution of a plan. DOLCE-Lite-Plus, the larger library DUL was
simplified from, introduces it in D18 {cite:p}`masolo2003wonderweb` (Appendix C): "This
results to be a new category in DOLCE". D18 also states that situations are disjoint from
endurants, perdurants, qualities and regions. So
{py:class}`~krrood.formal_ontology.basic_category.Situation` is a basic category beside the
others, and a class that is both a situation and an endurant is refused when it is
defined.

## Relations

| DUL | Marker | Owner class | Relates |
|---|---|---|---|
| *isClassifiedBy* | {py:class}`~krrood.formal_ontology.description.IsClassificationRelationship` | {py:class}`~krrood.formal_ontology.description.HasConcepts` | any entity to the concepts classifying it |
| *hasRole* | {py:class}`~krrood.formal_ontology.description.IsRoleRelationship` | {py:class}`~krrood.formal_ontology.description.HasRoles` | an endurant to the roles it plays |
| *usesConcept* | {py:class}`~krrood.formal_ontology.description.IsConceptUseRelationship` | {py:class}`~krrood.formal_ontology.description.HasUsedConcepts` | a description to the concepts it uses |
| *defines* | {py:class}`~krrood.formal_ontology.description.IsConceptDefinitionRelationship` | {py:class}`~krrood.formal_ontology.description.HasUsedConcepts` | a description to the concepts it defines |
| *satisfies* | {py:class}`~krrood.formal_ontology.description.IsSatisfactionRelationship` | {py:class}`~krrood.formal_ontology.description.HasSatisfiedDescriptions` | a situation to the descriptions it satisfies |
| *isSettingFor* | {py:class}`~krrood.formal_ontology.description.IsSettingRelationship` | {py:class}`~krrood.formal_ontology.description.HasEntitiesInSetting` | a situation to any entity it is the setting for |
| *expresses* | {py:class}`~krrood.formal_ontology.information.IsMeaningRelationship` | {py:class}`~krrood.formal_ontology.information.HasMeanings` | an information object to the social object it expresses |

Two are narrower kinds, as in DUL. *hasRole* is a subproperty of *isClassifiedBy*, so a
role field is a classification field. *defines* is a subproperty of *usesConcept*, so a
description uses every concept it defines.

DUL names both directions of each relation, such as *classifies* for *isClassifiedBy*. A
field holds the direction in the table, and the inverse, such as everything a role
classifies, is a query.

```{code-cell} ipython3
from __future__ import annotations

from dataclasses import dataclass, field

from krrood.formal_ontology.basic_category import NonAgentivePhysicalObject, Situation
from krrood.formal_ontology.description import (
    Description,
    HasEntitiesInSetting,
    HasRoles,
    HasSatisfiedDescriptions,
    HasUsedConcepts,
    IsConceptDefinitionRelationship,
    IsRoleRelationship,
    IsSatisfactionRelationship,
    IsSettingRelationship,
    Role,
)


@dataclass(eq=False, kw_only=True)
class IngredientRole(Role):
    """The role of an ingredient in a recipe."""


@dataclass(eq=False, kw_only=True)
class Recipe(Description, HasUsedConcepts):
    """A recipe, which defines the role of an ingredient."""

    ingredient: IngredientRole | None = field(
        default=None, metadata=IsConceptDefinitionRelationship().as_dict()
    )


@dataclass(eq=False, kw_only=True)
class Egg(NonAgentivePhysicalObject, HasRoles):
    """An egg, which can play the role of an ingredient."""

    roles: list[IngredientRole] = field(
        default_factory=list, metadata=IsRoleRelationship().as_dict()
    )


@dataclass(eq=False, kw_only=True)
class Cooking(Situation, HasSatisfiedDescriptions, HasEntitiesInSetting):
    """A cooking that follows a recipe."""

    recipe: Recipe | None = field(
        default=None, metadata=IsSatisfactionRelationship().as_dict()
    )
    eggs: list[Egg] = field(
        default_factory=list, metadata=IsSettingRelationship().as_dict()
    )


ingredient = IngredientRole()
recipe = Recipe(ingredient=ingredient)
egg = Egg(roles=[ingredient])
cooking = Cooking(recipe=recipe, eggs=[egg])
recipe.used_concepts, egg.concepts, cooking.satisfied_descriptions, cooking.entities_in_setting
```

The relata checks follow DUL's domains and ranges. Only an endurant plays a role, only a
situation satisfies a description, and an information object expresses a social object,
such as a concept, not a physical thing.

DUL refines concepts further, into *EventType*, *Task* and *Parameter*. They classify
events, actions and regions, and krrood does not model them yet.
