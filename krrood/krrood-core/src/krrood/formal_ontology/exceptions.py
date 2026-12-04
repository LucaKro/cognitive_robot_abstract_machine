"""
The exceptions the concepts of formal ontology raise.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING, Any

from krrood.exceptions import DataclassException

if TYPE_CHECKING:
    from krrood.formal_ontology.basic_category import Particular
    from krrood.formal_ontology.semantic_relationship import (
        HasSemanticRelationships,
        IsSemanticRelationship,
        RelataCategories,
    )


# %% Semantic relationships


@dataclass(kw_only=True)
class UnknownSemanticRelationshipField(DataclassException):
    """
    Raised when a field name is given that is not a field of the class for the kind of
    semantic relationship asked about.
    """

    subject_type: type[HasSemanticRelationships]
    """
    The class whose field was asked for.
    """

    field_name: str
    """
    The field name that is not a field of the kind of relationship.
    """

    relationship_type: type[IsSemanticRelationship]
    """
    The kind of semantic relationship the field was asked for.
    """

    available_fields: list[str]
    """
    The names of the class's fields of that kind of relationship.
    """

    def error_message(self) -> str:
        return (
            f"{self.subject_type.__name__} has no field '{self.field_name}' marked "
            f"{self.relationship_type.__name__}."
        )

    def suggest_correction(self) -> str:
        return (
            f"The fields marked {self.relationship_type.__name__} are: "
            f"{', '.join(self.available_fields) or '(none)'}."
        )


@dataclass(kw_only=True)
class NoFieldAcceptsEntity(DataclassException):
    """
    Raised when an entity is to be related to an object, but no field of the object for
    that kind of semantic relationship accepts its type.
    """

    subject: HasSemanticRelationships
    """
    The object the entity was to be related to.
    """

    entity: Any
    """
    The entity no field accepts.
    """

    relationship_type: type[IsSemanticRelationship]
    """
    The kind of semantic relationship the entity was to be related by.
    """

    def error_message(self) -> str:
        return (
            f"{type(self.entity).__name__} cannot be related to "
            f"{type(self.subject).__name__}: none of its fields marked "
            f"{self.relationship_type.__name__} accepts it."
        )

    def suggest_correction(self) -> str:
        return (
            f"Check the mixins of {type(self.subject).__name__} for its fields marked "
            f"{self.relationship_type.__name__}, and add a mixin for "
            f"{type(self.entity).__name__} where it belongs."
        )


@dataclass(kw_only=True)
class SeveralFieldsAcceptEntity(DataclassException):
    """
    Raised when an entity is to be related to an object, but several fields of the
    object for that kind of semantic relationship accept its type.
    """

    subject: HasSemanticRelationships
    """
    The object the entity was to be related to.
    """

    entity: Any
    """
    The entity several fields accept.
    """

    relationship_type: type[IsSemanticRelationship]
    """
    The kind of semantic relationship the entity was to be related by.
    """

    field_names: list[str]
    """
    The names of the fields that accept the entity.
    """

    def error_message(self) -> str:
        return (
            f"{type(self.entity).__name__} cannot be related to "
            f"{type(self.subject).__name__} unambiguously: its fields "
            f"{', '.join(self.field_names)}, marked {self.relationship_type.__name__}, "
            f"all accept it."
        )

    def suggest_correction(self) -> str:
        return f"Pass field_name to choose one of {', '.join(self.field_names)}."


@dataclass(kw_only=True)
class RelationshipFieldWithoutOwner(DataclassException):
    """
    Raised when a field is marked with a kind of semantic relationship, but its class
    does not inherit an owner class of that kind, so the methods of the kind do not see
    the field.
    """

    clazz: type
    """
    The class declaring or inheriting the field.
    """

    field_name: str
    """
    The name of the marked field.
    """

    relationship_type: type[IsSemanticRelationship]
    """
    The kind of relationship the field is marked with.
    """

    owned_relationship_types: list[type[IsSemanticRelationship]]
    """
    The kinds of relationship the owner classes of the class bind.
    """

    def error_message(self) -> str:
        return (
            f"{self.clazz.__name__}.{self.field_name} is marked "
            f"{self.relationship_type.__name__}, but no owner class of "
            f"{self.clazz.__name__} binds that kind of relationship or a broader one."
        )

    def suggest_correction(self) -> str:
        owned = ", ".join(
            relationship_type.__name__
            for relationship_type in self.owned_relationship_types
        )
        return (
            f"Inherit the owner class of {self.relationship_type.__name__}, or mark the "
            f"field with a kind the class owns ({owned or 'none'})."
        )


@dataclass(kw_only=True)
class RelataOutsideCategories(DataclassException):
    """
    Raised when a field is marked with a kind of semantic relationship, but its class or
    the type of the field belongs to a basic category the kind does not relate.
    """

    clazz: type
    """
    The class declaring or inheriting the field.
    """

    field_name: str
    """
    The name of the marked field.
    """

    relationship_type: type[IsSemanticRelationship]
    """
    The kind of relationship the field is marked with.
    """

    related_type: type
    """
    The type of the entities the field holds.
    """

    admitted_relata: list[RelataCategories]
    """
    The pairs of basic categories the kind of relationship relates.
    """

    def error_message(self) -> str:
        return (
            f"{self.clazz.__name__}.{self.field_name} is marked "
            f"{self.relationship_type.__name__}, which does not relate a "
            f"{self.clazz.__name__} to a {self.related_type.__name__}."
        )

    def suggest_correction(self) -> str:
        admitted = "; ".join(
            f"{relata.owner_category.__name__} to {relata.related_category.__name__}"
            for relata in self.admitted_relata
        )
        return (
            f"Mark the field with a kind of relationship that fits, or change the basic "
            f"category of {self.clazz.__name__} or {self.related_type.__name__}. "
            f"{self.relationship_type.__name__} relates: {admitted}."
        )


# %% Basic categories


@dataclass(kw_only=True)
class DisjointBasicCategoriesCombined(DataclassException):
    """
    Raised when a class inherits two basic categories that are disjoint, so no entity
    could be an instance of it.
    """

    clazz: type[Particular]
    """
    The class that inherits the disjoint categories.
    """

    disjoint_categories: list[type[Particular]]
    """
    The sibling basic categories the class inherits, each itself or through a
    subcategory.
    """

    def error_message(self) -> str:
        names = ", ".join(category.__name__ for category in self.disjoint_categories)
        return (
            f"{self.clazz.__name__} inherits the disjoint basic categories {names}, so "
            f"nothing can be an instance of it."
        )

    def suggest_correction(self) -> str:
        return (
            f"Let {self.clazz.__name__} inherit only one of these categories; an entity "
            f"related to another kind, such as a statue constituted by clay, is a "
            f"separate object held in a field."
        )
