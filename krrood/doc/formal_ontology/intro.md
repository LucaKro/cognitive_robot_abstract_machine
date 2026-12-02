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
Logical Investigation {cite:p}`husserl2001logical,smith1998basic,varzi2026mereology`, and later set it against the
*material* (regional) ontologies {cite:p}`husserl1931ideas` (§§ 9, 10, 13). A material
ontology describes one region of reality, such as physical nature, and its concepts come
from generalising over that region: a cabinet, a door, an apple. Formal ontology describes
what holds for objects of *any* region, and its concepts come from formalising, abstracting
away all content: object, part, whole, property, relation, dependence. "Formal" here means *domain-neutral*, not *formalised in logic*.

Applied ontology took this split over directly {cite:p}`guarino1998formal,smith1998basic`.
Upper ontologies such as DOLCE {cite:p}`masolo2003wonderweb` and BFO
{cite:p}`arp2015building,otte2022bfo` are formal ontologies, and domain ontologies specialise them.
SOMA, the ontology of everyday activities used for robots in this group, does the same on
top of DOLCE {cite:p}`bessler2021soma`. `krrood.formal_ontology` plays that role for
Python dataclasses: it says what a relationship between an object and the entities in its
fields *is*, and leaves what the entities are to the domain.

## Semantic relationships

An object is related to the entities held in its fields. A *semantic relationship* says
what kind of relation a field stands for: that it holds the parts of its owner, or its
qualities, or its authors. Each kind of relationship is a subclass of
{py:class}`~krrood.formal_ontology.semantic_relationship.IsSemanticRelationship`, attached
to a field as metadata.

Each kind also has an *owner class*, the class every class with fields of that kind
inherits: it is what such a class *is*, and it carries the methods of the kind. For the
part-whole relationship that is a whole with its parts, for authorship a document with
its authors. An owner class inherits
{py:class}`~krrood.formal_ontology.semantic_relationship.HasSemanticRelationships` and
declares a type parameter for its kind, with the kind itself as default, so inheriting
it binds nothing explicitly.

```{code-cell} ipython3
from __future__ import annotations

from dataclasses import dataclass, field

from typing_extensions import Generic, TypeVar

from krrood.formal_ontology.semantic_relationship import (
    HasSemanticRelationships,
    IsSemanticRelationship,
)
from krrood.patterns.subclass_safe_generic import SubClassSafeGeneric


@dataclass(kw_only=True)
class IsAuthorshipRelationship(IsSemanticRelationship):
    """Marks a field as holding an author of a document."""


TAuthorshipRelationship = TypeVar(
    "TAuthorshipRelationship",
    bound=IsAuthorshipRelationship,
    default=IsAuthorshipRelationship,
)


@dataclass(eq=False, kw_only=True)
class HasAuthors(
    HasSemanticRelationships, Generic[TAuthorshipRelationship], SubClassSafeGeneric
):
    """A document with authors."""

    def add_author(self, *, author: Author, field_name: str = "") -> None:
        relationship_type = self.get_type_of_generic_parameter(
            parameter=TAuthorshipRelationship
        )
        wrapped_field = self._choose_field_for_entity(
            entity=author, relationship_type=relationship_type, field_name=field_name
        )
        self._store_in_field(entity=author, wrapped_field=wrapped_field)

    @property
    def all_authors(self) -> list[Author]:
        return self.related_entities(
            relationship_type=self.get_type_of_generic_parameter(
                parameter=TAuthorshipRelationship
            )
        )


@dataclass(kw_only=True)
class Author:
    full_name: str


@dataclass(kw_only=True)
class Editor(Author):
    pass


@dataclass(eq=False, kw_only=True)
class Report(HasAuthors):
    title: str
    authors: list[Author] = field(
        default_factory=list, metadata=IsAuthorshipRelationship().as_dict()
    )
    editor: Editor | None = field(
        default=None, metadata=IsAuthorshipRelationship().as_dict()
    )


report = Report(title="Results", authors=[Author(full_name="Ada")])
report.add_author(author=Author(full_name="Grace"))
report.all_authors
```

Only the marked fields count, and list fields contribute their elements one by one. The
`title` is a plain attribute, not a related entity.

`add_author` shows how an owner class adds an entity: it picks the field of its kind of
relationship whose type accepts the entity, then stores it there, appending to a list
field and replacing the value of a single one. An entity that no field accepts, or that
several fields accept, is refused unless the caller names the field.

```{code-cell} ipython3
from krrood.formal_ontology.exceptions import SeveralFieldsAcceptEntity

try:
    report.add_author(author=Editor(full_name="Alan"))
except SeveralFieldsAcceptEntity as error:
    print(type(error).__name__)

report.add_author(author=Editor(full_name="Alan"), field_name="editor")
report.editor
```

An editor is also an author, so both fields accept one, and the caller has to choose.

### Marking a field and inheriting its owner class

Marking a field and inheriting the owner class of its kind state the same thing twice.
In OWL, "a document with authors" would be a *defined* class, which a reasoner infers
from the relations an individual has; here it is *asserted* by inheriting, because a
class to type against and to query for is worth more than the redundancy. To keep the two
from disagreeing,
{py:meth}`~krrood.formal_ontology.semantic_relationship.IsSemanticRelationship.check_that_marked_fields_are_owned`
refuses a class with a field whose kind none of its owner classes binds, nor a broader
kind of it. A package runs it over all its classes in a test, since a class that inherits
no owner class has nothing that could check it when it is defined.

```{code-cell} ipython3
from krrood.formal_ontology.exceptions import RelationshipFieldWithoutOwner


@dataclass(kw_only=True)
class Memo:
    author: Author | None = field(
        default=None, metadata=IsAuthorshipRelationship().as_dict()
    )


IsSemanticRelationship.check_that_marked_fields_are_owned(clazz=Report)
try:
    IsSemanticRelationship.check_that_marked_fields_are_owned(clazz=Memo)
except RelationshipFieldWithoutOwner as error:
    print(type(error).__name__)

Report.owned_relationship_types()
```

### A new kind, or a new type of related entity

A domain specialises a kind of relationship by subclassing its marker, and binds the
narrower kind once, in a subclass of the owner class that its own classes inherit. That
is worth doing when the relationship *behaves* differently: a physical part is mounted
into the world when it is added, so the semantic digital twin has a physical part-whole
relationship. When only *what* is related differs, the field's type already says so,
and no new kind is needed: a mass density is a physical quality, but a bearer relates
to it as to any other quality.

## Compared with ontology languages

A kind of semantic relationship corresponds to an *object property* of OWL
{cite:p}`w3c2012owl2`, or to a relation of DOLCE such as *part* or *quality*
{cite:p}`masolo2003wonderweb`. The differences come from building on Python classes
instead of description logic:

- **Declared on the owner's class.** A field's type restricts what it may hold, as an
  `owl:allValuesFrom` restriction on the owner's class restricts the range of a property
  there. A single-valued field allows at most one entity, a list field any number.
- **No assumption about absence.** A field that holds nothing does not say whether the
  object is related to nothing or the relation is not known yet, as when a handle has not
  been perceived. The reader decides: a query that treats an empty field as "has none"
  reasons under a closed world, while OWL always assumes an open one.
- **Stored in one direction.** A relationship is stored only on its owner, so it cannot
  drift apart from an inverse such as OWL's `owl:inverseOf`. The inverse is a query: the
  drawer whose handle is this handle.
- **Inference per kind.** Composition and transitivity make sense for some kinds and not
  others: parts of parts are parts, within one kind of part-whole relation, but the
  author of an author is no author. Whatever a kind infers, it does for itself; the
  semantic relationship as such infers nothing.
- **Kinds form a hierarchy.** A field marked with a subclass of a kind of relationship
  is found when asking for the kind itself, as statements of an OWL sub-property
  (`rdfs:subPropertyOf`) are statements of its super-property too.
