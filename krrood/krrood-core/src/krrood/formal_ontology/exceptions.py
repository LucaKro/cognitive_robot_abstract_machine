"""
The exceptions the concepts of formal ontology raise.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING, Any

from krrood.exceptions import DataclassException

if TYPE_CHECKING:
    from krrood.formal_ontology.semantic_relationship import (
        HasSemanticRelationships,
        IsSemanticRelationship,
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
