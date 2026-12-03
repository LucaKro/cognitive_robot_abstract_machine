"""
A document whose fields relate it to its components and to its qualities by two kinds of
semantic relationship, for the tests of
:mod:`krrood.formal_ontology.semantic_relationship`.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass, field

from typing_extensions import Any, Generic, TypeVar

from krrood.patterns.subclass_safe_generic import SubClassSafeGeneric
from krrood.formal_ontology.semantic_relationship import (
    HasSemanticRelationships,
    IsSemanticRelationship,
)

# %% Kinds of relationship


@dataclass(kw_only=True)
class IsComponentRelationship(IsSemanticRelationship):
    """
    Marks a field as holding a component of a document.
    """


@dataclass(kw_only=True)
class IsEditorialComponentRelationship(IsComponentRelationship):
    """
    Marks a field as holding a component of a document that its editors added.
    """


@dataclass(kw_only=True)
class IsQualityRelationship(IsSemanticRelationship):
    """
    Marks a field as holding a quality of a document.
    """


# %% Related entities


@dataclass(kw_only=True)
class Title:
    """
    The title of a document.
    """

    text: str
    """
    What the title says.
    """


@dataclass(kw_only=True)
class Section:
    """
    A section of a document.
    """

    heading: str
    """
    The heading the section starts with.
    """


@dataclass(kw_only=True)
class Appendix(Section):
    """
    A section at the end of a document, which is also accepted where sections are.
    """


@dataclass(kw_only=True)
class Language:
    """
    The language a document is written in, a quality of the document.
    """

    name: str
    """
    The name of the language.
    """


# %% Owner classes

TComponentRelationship = TypeVar(
    "TComponentRelationship",
    bound=IsComponentRelationship,
    default=IsComponentRelationship,
)
TQualityRelationship = TypeVar(
    "TQualityRelationship",
    bound=IsQualityRelationship,
    default=IsQualityRelationship,
)


@dataclass(eq=False, kw_only=True)
class HasComponents(
    HasSemanticRelationships, Generic[TComponentRelationship], SubClassSafeGeneric
):
    """
    Owner class of the component relationship: a document with components.
    """

    def add_component(self, *, component: Any, field_name: str = "") -> None:
        """
        Add ``component`` to the component field that accepts it.

        :param component: The component to add.
        :param field_name: The name of the component field to add it to.
        """
        relationship_type = self.get_type_of_generic_parameter(
            parameter=TComponentRelationship
        )
        wrapped_field = self._choose_field_for_entity(
            entity=component,
            relationship_type=relationship_type,
            field_name=field_name,
        )
        self._store_in_field(entity=component, wrapped_field=wrapped_field)


@dataclass(eq=False, kw_only=True)
class HasQualities(
    HasSemanticRelationships, Generic[TQualityRelationship], SubClassSafeGeneric
):
    """
    Owner class of the quality relationship: a bearer of qualities.
    """


# %% Documents


@dataclass(eq=False, kw_only=True)
class Report(HasComponents, HasQualities):
    """
    A document with components and qualities.
    """

    title: Title | None = field(
        default=None, metadata=IsComponentRelationship().as_dict()
    )
    """
    The title of the report.
    """

    sections: list[Section] = field(
        default_factory=list, metadata=IsComponentRelationship().as_dict()
    )
    """
    The sections of the report.
    """

    appendices: list[Appendix] = field(
        default_factory=list, metadata=IsComponentRelationship().as_dict()
    )
    """
    The appendices of the report.
    """

    language: Language | None = field(
        default=None, metadata=IsQualityRelationship().as_dict()
    )
    """
    The language the report is written in.
    """


@dataclass(eq=False, kw_only=True)
class EditedVolume(HasComponents[IsEditorialComponentRelationship]):
    """
    A document whose components are all added by its editors, but whose title field is
    marked with the broader component relationship.
    """

    title: Title | None = field(
        default=None, metadata=IsComponentRelationship().as_dict()
    )
    """
    The title of the volume.
    """


@dataclass(eq=False, kw_only=True)
class Memo:
    """
    A document with a quality field, but without the owner class of qualities.
    """

    language: Language | None = field(
        default=None, metadata=IsQualityRelationship().as_dict()
    )
    """
    The language the memo is written in.
    """
