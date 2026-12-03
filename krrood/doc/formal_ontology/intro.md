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

# Formal Ontology

`krrood.formal_ontology` holds concepts that are the same in every domain: the kinds of
relationship an object can have to the entities it holds. A domain package builds its own
classes on top of them. For example, the semantic digital twin builds its physical
furniture, fruit and rooms on them.

## Where the term comes from

Husserl introduced formal ontology as the theory of wholes and parts in the Third
Logical Investigation {cite:p}`husserl2001logical,smith1998basic`, and later set it against the
*material* (regional) ontologies {cite:p}`husserl1931ideas` (§§ 9, 10, 13). A material
ontology describes one region of reality, such as physical nature, and its concepts come
from generalising over that region: a cabinet, a door, an apple. Formal ontology describes
what holds for objects of *any* region, and its concepts come from formalising, abstracting
away all content: object, part, whole, property, relation, dependence. "Formal" here means *domain-neutral*, not *formalised in logic*.

Applied ontology took this split over directly {cite:p}`guarino1998formal,smith1998basic`.
Upper ontologies such as DOLCE {cite:p}`masolo2003wonderweb` and BFO
{cite:p}`otte2022bfo` are formal ontologies, and domain ontologies specialise them.
SOMA, the ontology of everyday activities used for robots in this group, does the same on
top of DOLCE {cite:p}`bessler2021soma`. `krrood.formal_ontology` plays that role for
Python dataclasses: it says what a relationship between an object and the entities in its
fields *is*, and leaves what the entities are to the domain.

## Semantic relationships

An object is related to the entities held in its fields. A *semantic relationship* says
what kind of relation a field stands for: that it holds the parts of its owner, or its
qualities. Each kind of relationship is a subclass of
{py:class}`~krrood.formal_ontology.semantic_relationship.IsSemanticRelationship`, attached
to a field as metadata.

Each kind also has an *owner class*, which every class with a field of that kind must
subclass: it is what such a class *is*, and it carries the methods of the kind. A class
with a part-whole field subclasses `HasParts`, a whole with its parts; a class with a
quality field subclasses `HasQualities`, a bearer of qualities. An owner class inherits
{py:class}`~krrood.formal_ontology.semantic_relationship.HasSemanticRelationships` and
declares a type parameter for its kind, with the kind itself as default, so inheriting
it binds nothing explicitly.

The example below builds a part-whole relationship from scratch, to show how a kind is
made.

```{code-cell} ipython3
from __future__ import annotations

from dataclasses import dataclass, field

from typing_extensions import Any, Generic, TypeVar

from krrood.formal_ontology.semantic_relationship import (
    HasSemanticRelationships,
    IsSemanticRelationship,
)
from krrood.patterns.subclass_safe_generic import SubClassSafeGeneric


@dataclass(kw_only=True)
class IsPartWholeRelationship(IsSemanticRelationship):
    """Marks a field as holding a part of its owner."""


TPartWholeRelationship = TypeVar(
    "TPartWholeRelationship",
    bound=IsPartWholeRelationship,
    default=IsPartWholeRelationship,
)


@dataclass(eq=False, kw_only=True)
class HasParts(
    HasSemanticRelationships, Generic[TPartWholeRelationship], SubClassSafeGeneric
):
    """A whole with its parts."""

    def add(self, *, part: Any, field_name: str = "") -> None:
        relationship_type = self.get_type_of_generic_parameter(
            parameter=TPartWholeRelationship
        )
        wrapped_field = self._choose_field_for_entity(
            entity=part, relationship_type=relationship_type, field_name=field_name
        )
        self._store_in_field(entity=part, wrapped_field=wrapped_field)

    @property
    def parts(self) -> list[Any]:
        return self.related_entities(
            relationship_type=self.get_type_of_generic_parameter(
                parameter=TPartWholeRelationship
            )
        )


@dataclass(kw_only=True)
class Section:
    heading: str


@dataclass(kw_only=True)
class Appendix(Section):
    pass


@dataclass(eq=False, kw_only=True)
class Report(HasParts):
    title: str
    sections: list[Section] = field(
        default_factory=list, metadata=IsPartWholeRelationship().as_dict()
    )
    appendix: Appendix | None = field(
        default=None, metadata=IsPartWholeRelationship().as_dict()
    )


report = Report(title="Results", sections=[Section(heading="Method")])
report.add(part=Section(heading="Findings"))
report.parts
```

Only the marked fields count, and list fields contribute their elements one by one. The
`title` is a plain attribute, not a part.

`add` shows how an owner class adds an entity: it picks the field of its kind of
relationship whose type accepts the entity, then stores it there, appending to a list
field and replacing the value of a single one. An entity that no field accepts, or that
several fields accept, is refused unless the caller names the field.

```{code-cell} ipython3
from krrood.formal_ontology.exceptions import SeveralFieldsAcceptEntity

try:
    report.add(part=Appendix(heading="Data"))
except SeveralFieldsAcceptEntity as error:
    print(type(error).__name__)

report.add(part=Appendix(heading="Data"), field_name="appendix")
report.appendix
```

An appendix is also a section, so both fields accept one, and the caller has to choose.

### Why a class both marks its fields and subclasses an owner class

Marking a field as part-whole and subclassing `HasParts` state the same thing twice.
In OWL, "a whole with parts" would be a *defined* class, which a reasoner infers from
the relations an individual has; here it is *asserted* by inheriting, because a class to
type against and to query for is worth more than the redundancy. To keep the two from
disagreeing,
{py:meth}`~krrood.formal_ontology.semantic_relationship.IsSemanticRelationship.check_each_marked_field_has_an_owner_class`
refuses a class with a field whose kind none of its owner classes binds, nor a broader
kind of it. A package runs it over all its classes in a test, since a class that inherits
no owner class has nothing that could check it when it is defined.

```{code-cell} ipython3
from krrood.formal_ontology.exceptions import RelationshipFieldWithoutOwner


@dataclass(kw_only=True)
class Memo:
    sections: list[Section] = field(
        default_factory=list, metadata=IsPartWholeRelationship().as_dict()
    )


IsSemanticRelationship.check_each_marked_field_has_an_owner_class(clazz=Report)
try:
    IsSemanticRelationship.check_each_marked_field_has_an_owner_class(clazz=Memo)
except RelationshipFieldWithoutOwner as error:
    print(type(error).__name__)

Report.owned_relationship_types()
```

### A new kind, or a new type of related entity

The kinds directly below
{py:class}`~krrood.formal_ontology.semantic_relationship.IsSemanticRelationship` are
formal relations, which hold in every domain, such as parthood and quality inherence in
DOLCE {cite:p}`masolo2003wonderweb`. A domain relation is no kind of its own: authorship,
for example, would specialise a formal relation such as participation in the writing of
a document, once krrood has it.

A domain specialises a kind of relationship by subclassing its marker, and binds the
narrower kind once, in a subclass of the owner class that its own classes inherit. That
is worth doing when the relationship *behaves* differently: a physical part is mounted
into the world when it is added, so the semantic digital twin has a physical part-whole
relationship. When only *what* is related differs, the field's type already says so,
and no new kind is needed: a mass density is a physical quality, but a bearer relates
to it as to any other quality.

## Compared with ontology languages

Each kind of semantic relationship plays the role an *object property* plays in OWL
{cite:p}`w3c2012owl2`. Two of the kinds match relations of DOLCE
{cite:p}`masolo2003wonderweb`: the part-whole relationship its *parthood*, and the
quality relationship its *quality inherence*. Two differences matter in practice:

- **No assumption about absence.** A field that holds nothing does not say whether the
  object is related to nothing or the relation is not known yet, as when a handle has not
  been perceived. The reader decides: a query that treats an empty field as "has none"
  reasons under a closed world, while OWL always assumes an open one.
- **Inference per kind.** What follows from a relationship depends on its kind, and does
  not carry over to another kind: whether the parts of a cabinet's drawer count as parts
  of the cabinet is a question for the part-whole relationship alone, while the mass
  density of the drawer is no quality of the cabinet either way. Whatever a kind infers,
  it does for itself; the semantic relationship as such infers nothing.
