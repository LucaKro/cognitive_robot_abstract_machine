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

Husserl distinguished *formal* ontology from *material* (regional) ontologies
{cite:p}`husserl2001logical`. A material ontology describes one region of reality, such as
nature or culture, and its concepts come from generalising over that region: a cabinet, a
door, an apple. Formal ontology describes what holds for objects of *any* region, and its
concepts come from abstracting away all content: object, part, whole, property, relation,
dependence. "Formal" here means *domain-neutral*, not *formalised in logic*.

Applied ontology took this split over directly {cite:p}`guarino1998formal,smith1998basic`.
Upper ontologies such as DOLCE {cite:p}`masolo2003wonderweb` and BFO
{cite:p}`arp2015building` are formal ontologies, and domain ontologies specialise them.
SOMA, the ontology of everyday activities used for robots in this group, does the same on
top of DOLCE {cite:p}`bessler2021soma`. `krrood.formal_ontology` plays that role for
Python dataclasses: it says what a relationship between an object and the entities in its
fields *is*, and leaves what the entities are to the domain.

## Semantic relationships

An object is related to the entities held in its fields. A *semantic relationship* says
what kind of relation a field stands for: that it holds the parts of its owner, or its
qualities, or its authors. Each kind of relationship is a subclass of
{py:class}`~krrood.formal_ontology.semantic_relationship.IsSemanticRelationship`, attached
to a field as metadata. A class that has such fields inherits
{py:class}`~krrood.formal_ontology.semantic_relationship.HasSemanticRelationships`.

```{code-cell} ipython3
from __future__ import annotations

from dataclasses import dataclass, field

from krrood.formal_ontology.semantic_relationship import (
    HasSemanticRelationships,
    IsSemanticRelationship,
)


@dataclass(kw_only=True)
class IsAuthorshipRelationship(IsSemanticRelationship):
    """Marks a field as holding an author of a document."""


@dataclass(kw_only=True)
class Author:
    full_name: str


@dataclass(kw_only=True)
class Editor(Author):
    pass


@dataclass(eq=False, kw_only=True)
class Report(HasSemanticRelationships):
    title: str
    authors: list[Author] = field(
        default_factory=list, metadata=IsAuthorshipRelationship().as_dict()
    )
    editor: Editor | None = field(
        default=None, metadata=IsAuthorshipRelationship().as_dict()
    )

    def add_author(self, *, author: Author, field_name: str = "") -> None:
        wrapped_field = self._choose_field_for_entity(
            entity=author,
            relationship_type=IsAuthorshipRelationship,
            field_name=field_name,
        )
        self._store_in_field(entity=author, wrapped_field=wrapped_field)


report = Report(title="Results", authors=[Author(full_name="Ada")])
report.add_author(author=Author(full_name="Grace"))
report.related_entities(relationship_type=IsAuthorshipRelationship)
```

Only the marked fields count, and list fields contribute their elements one by one. The
`title` is a plain attribute, not a related entity.

`add_author` shows how a domain class adds an entity: it picks the field of the kind of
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

## Compared with ontology languages

A kind of semantic relationship corresponds to an *object property* of OWL
{cite:p}`w3c2012owl2`, or to a relation of DOLCE such as *part* or *quality*
{cite:p}`masolo2003wonderweb`. The differences come from building on Python classes
instead of description logic:

- **Declared on the owner's class.** A field's type restricts what it may hold, as an
  `owl:allValuesFrom` restriction on the owner's class restricts the range of a property
  there. A single-valued field allows at most one entity, a list field any number.
- **Closed world.** A field that holds nothing means the object is related to nothing by
  it. OWL assumes an open world, where a missing statement leaves the relation unknown.
- **One direction.** A relationship is stored only on its owner. Nothing keeps an inverse
  relation, such as OWL's `owl:inverseOf`, up to date.
- **No inference.** Kinds of relationship are not composed or closed under properties
  such as transitivity. What a field holds is all there is.
- **Kinds form a hierarchy.** A field marked with a subclass of a kind of relationship
  is found when asking for the kind itself, as statements of an OWL sub-property
  (`rdfs:subPropertyOf`) are statements of its super-property too.

## The part-whole relationship

The part-whole relationship is the kind of semantic relationship between a whole and its
parts. A field marked with
{py:class}`~krrood.formal_ontology.part_whole.IsPartWholeRelationship` holds parts of its
owner, and a class with such fields inherits
{py:class}`~krrood.formal_ontology.part_whole.HasParts`, which adds a part to the field
that accepts it and lists all parts. A domain specialises the relationship by subclassing
the marker; the fields it marks are part-whole fields all the same.

```{code-cell} ipython3
from krrood.formal_ontology.part_whole import HasParts, IsPartWholeRelationship


@dataclass(kw_only=True)
class IsOrderedPartWholeRelationship(IsPartWholeRelationship):
    """Marks a field as holding parts whose order matters."""


@dataclass(kw_only=True)
class Caption:
    text: str


@dataclass(kw_only=True)
class Column:
    header: str


@dataclass(eq=False, kw_only=True)
class Table(HasParts):
    caption: Caption | None = field(
        default=None, metadata=IsPartWholeRelationship().as_dict()
    )
    columns: list[Column] = field(
        default_factory=list, metadata=IsOrderedPartWholeRelationship().as_dict()
    )


table = Table()
table.add(part=Caption(text="Results"))
table.add(part=Column(header="Name"))
table.add(part=Column(header="Value"))
table.parts
```

A whole whose parts need more than being held in a field, such as a physical part that
has to be attached to its whole, overrides
{py:meth}`~krrood.formal_ontology.part_whole.HasParts._attach_part`, which
{py:meth}`~krrood.formal_ontology.part_whole.HasParts.add` calls before storing the part.
The semantic digital twin's `HasPhysicalParts` mounts a part into the world's kinematic
structure there.

### Compared with mereology

Mereology, the formal theory of parts and wholes, treats parthood as a partial order:
reflexive, antisymmetric and transitive {cite:p}`simons1987parts,cotnoir2021mereology`.
*Proper* parthood leaves out a thing being part of itself. Theories then differ in what
they add, such as *extensionality* (wholes with the same parts are the same) and
*unrestricted composition* (any things together make up a whole). `HasParts` is much
weaker on purpose:

- **Direct parts.** A whole's fields hold its direct proper parts: a whole is not listed
  among its own parts, and the parts of its parts are not listed either. Nothing computes
  the transitive closure.
- **Not enforced.** Nothing stops a whole from holding itself, or two wholes from holding
  each other. The asymmetry of proper parthood is left to the domain.
- **No extensionality.** Two wholes with the same parts are not the same whole. What
  identifies a whole is up to its class: in the semantic digital twin, a rooted
  annotation is identified by its type and root, so it stays the same while its parts
  change, as Simons argues ordinary objects do {cite:p}`simons1987parts`.
- **No unrestricted composition.** Parts make up a whole only when an object of a class
  with part-whole fields is created for them.
- **Parthood now.** A field holds what is a part at present. Ontologies of objects that
  persist through change, such as DOLCE {cite:p}`masolo2003wonderweb` and BFO
  {cite:p}`arp2015building`, index parthood to times instead; nothing here keeps a
  history of parts.

### Compared with kinds of part-whole relation

Ordinary "part of" covers several relations that behave differently. Winston, Chaffin
and Herrmann distinguish six {cite:p}`winston1987taxonomy`: component–integral object
(handle–cup), member–collection (tree–forest), portion–mass (slice–pie), stuff–object
(gin–martini), feature–activity (paying–shopping) and place–area (Everglades–Florida).
Mixing them breaks transitivity: a nose is part of a person and a person is a member of a
faculty, but the nose is no part of the faculty. Keet and Artale separate the transitive
mereological relations from the meronymic ones, such as membership, that are not
{cite:p}`keet2008representing`.

`IsPartWholeRelationship` does not say which of these a field stands for; a domain can
tell them apart by subclassing it. Because parthood is never closed under transitivity
here, mixing kinds cannot lead to wrong conclusions such as the nose being part of the
faculty. The semantic digital twin's `IsPhysicalPartWholeRelationship` is a domain kind
rather than one of Winston's: it says that a part is mounted into the world. Most of its
uses are component–integral object relations, such as the handle of a drawer. Entry
ways are not: an entry way of a wall, or the passage a door covers, is an aperture, which
Casati and Varzi treat as an immaterial particular hosted by an object rather than a part
of it {cite:p}`casati1994holes`.
