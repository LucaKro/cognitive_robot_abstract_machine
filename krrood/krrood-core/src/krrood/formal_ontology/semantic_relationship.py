"""
The semantic relationships of an object to the entities held in its fields, such as the
parts of a whole or the qualities of a thing.

Each kind of relationship marks its fields with its own subclass of
:class:`IsSemanticRelationship`, and a class with such fields inherits the owner class
of that kind, which binds the kind as a type parameter.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING, Any, TypeVar

from krrood.class_diagrams.class_diagram import WrappedClass
from krrood.formal_ontology.basic_category import Particular
from krrood.formal_ontology.exceptions import (
    NoFieldAcceptsEntity,
    RelataOutsideCategories,
    RelationshipFieldWithoutOwner,
    SeveralFieldsAcceptEntity,
    UnknownSemanticRelationshipField,
)
from krrood.patterns.classproperty import classproperty
from krrood.patterns.field_metadata import FieldMetadata
from krrood.patterns.mixin import Mixin
from krrood.patterns.subclass_safe_generic import SubClassSafeGeneric

if TYPE_CHECKING:
    from krrood.class_diagrams.wrapped_field import WrappedField

# %% Relata


@dataclass(kw_only=True)
class RelataCategories:
    """
    A pair of basic categories that a kind of semantic relationship relates: the
    category of the class holding a field and that of the entities the field holds.
    """

    owner_category: type[Particular]
    """
    The basic category of the class holding the field.
    """

    related_category: type[Particular]
    """
    The basic category of the entities the field holds.
    """

    def admits(self, *, owner_type: type, related_type: Any) -> bool:
        """
        :param owner_type: The class holding a field.
        :param related_type: The type of the entities the field holds.
        :return: Whether each of the two belongs to its category of this pair, or
            belongs to no basic category at all and so commits to none.
        """
        return all(
            not (isinstance(actual, type) and issubclass(actual, Particular))
            or issubclass(actual, category)
            for actual, category in (
                (owner_type, self.owner_category),
                (related_type, self.related_category),
            )
        )


# %% Relationship metadata


@dataclass(kw_only=True)
class IsSemanticRelationship(FieldMetadata):
    """
    Marks a field as holding entities its owner is related to by one kind of semantic
    relationship, a relation in the sense of an OWL object property
    :cite:p:`w3c2012owl2`.

    Each kind of relationship is a subclass.
    """

    @classproperty
    def admitted_relata(cls) -> list[RelataCategories]:
        """
        :return: The pairs of basic categories this kind of relationship relates; an
            owner and a related entity in any one pair are admitted. A narrower kind
            admits only pairs its broader kind admits.
        """
        return [
            RelataCategories(owner_category=Particular, related_category=Particular)
        ]

    @classmethod
    def check_each_marked_field_relates_admitted_categories(
        cls, *, clazz: type
    ) -> None:
        """
        :param clazz: The class whose fields are checked.
        :raises RelataOutsideCategories: If a field of ``clazz`` is marked with a kind
            of relationship, of this kind or a narrower one, that admits no pair of
            basic categories ``clazz`` and the type of the field belong to.
        """
        for wrapped_field in WrappedClass(clazz=clazz).fields_with_metadata(
            metadata_type=cls
        ):
            relationship_type = type(
                cls.attached_to_wrapped_field(wrapped_field=wrapped_field)
            )
            related_type = wrapped_field.type_endpoint
            if not any(
                relata.admits(owner_type=clazz, related_type=related_type)
                for relata in relationship_type.admitted_relata
            ):
                raise RelataOutsideCategories(
                    clazz=clazz,
                    field_name=wrapped_field.field.name,
                    relationship_type=relationship_type,
                    related_type=related_type,
                    admitted_relata=relationship_type.admitted_relata,
                )

    @classmethod
    def check_each_marked_field_has_an_owner_class(cls, *, clazz: type) -> None:
        """
        :param clazz: The class whose fields are checked.
        :raises RelationshipFieldWithoutOwner: If a field of ``clazz`` is marked with a
            kind of relationship, of this kind or a narrower one, that no owner class
            of ``clazz`` binds, nor a broader kind of it.
        """
        owned_relationship_types = (
            clazz.owned_relationship_types()
            if issubclass(clazz, HasSemanticRelationships)
            else []
        )
        for wrapped_field in WrappedClass(clazz=clazz).fields_with_metadata(
            metadata_type=cls
        ):
            relationship_type = type(
                cls.attached_to_wrapped_field(wrapped_field=wrapped_field)
            )
            if not any(
                issubclass(relationship_type, owned_relationship_type)
                for owned_relationship_type in owned_relationship_types
            ):
                raise RelationshipFieldWithoutOwner(
                    clazz=clazz,
                    field_name=wrapped_field.field.name,
                    relationship_type=relationship_type,
                    owned_relationship_types=owned_relationship_types,
                )


# %% Relationships


@dataclass(eq=False, kw_only=True)
class HasSemanticRelationships(SubClassSafeGeneric, Mixin):
    """
    Base of the owner classes of the kinds of semantic relationship, each declaring a
    type parameter bound to :class:`IsSemanticRelationship` for its kind.

    An object can have several kinds at once, such as the parts and the qualities of a
    fruit, so each method takes the kind it is about.
    """

    @classmethod
    def owned_relationship_types(cls) -> list[type[IsSemanticRelationship]]:
        """
        :return: The kinds of relationship the owner classes of this class bind, one per
            owner class.
        """
        return [
            cls.get_type_of_generic_parameter(parameter=parameter)
            for base in cls.__mro__
            for parameter in vars(base).get("__parameters__", ())
            if isinstance(parameter, TypeVar)
            and isinstance(parameter.__bound__, type)
            and issubclass(parameter.__bound__, IsSemanticRelationship)
        ]

    @classmethod
    def semantic_relationship_fields(
        cls, *, relationship_type: type[IsSemanticRelationship]
    ) -> list[WrappedField]:
        """
        :param relationship_type: The kind of relationship.
        :return: The fields of this class marked with ``relationship_type``.
        """
        return WrappedClass(clazz=cls).fields_with_metadata(
            metadata_type=relationship_type
        )

    def related_entities(
        self, *, relationship_type: type[IsSemanticRelationship]
    ) -> list[Any]:
        """
        :param relationship_type: The kind of relationship.
        :return: The entities held in the fields of ``relationship_type``, the elements
            of list fields one by one, leaving out fields that hold nothing.
        """
        entities = []
        for wrapped_field in self.semantic_relationship_fields(
            relationship_type=relationship_type
        ):
            value = getattr(self, wrapped_field.field.name)
            if wrapped_field.is_many_to_many_relationship:
                entities.extend(value)
            elif value is not None:
                entities.append(value)
        return entities

    def _choose_field_for_entity(
        self,
        *,
        entity: Any,
        relationship_type: type[IsSemanticRelationship],
        field_name: str = "",
    ) -> WrappedField:
        """
        :param entity: The entity to relate this object to.
        :param relationship_type: The kind of relationship.
        :param field_name: The name of the field to consider; when empty, every field of
            ``relationship_type`` is considered.
        :return: The one considered field whose type accepts ``entity``.
        :raises UnknownSemanticRelationshipField: If ``field_name`` names no field of
            ``relationship_type``.
        :raises NoFieldAcceptsEntity: If no considered field accepts ``entity``.
        :raises SeveralFieldsAcceptEntity: If several considered fields accept it.
        """
        candidate_fields = self.semantic_relationship_fields(
            relationship_type=relationship_type
        )
        if field_name:
            named_fields = [
                wrapped_field
                for wrapped_field in candidate_fields
                if wrapped_field.field.name == field_name
            ]
            if not named_fields:
                raise UnknownSemanticRelationshipField(
                    subject_type=type(self),
                    field_name=field_name,
                    relationship_type=relationship_type,
                    available_fields=[
                        wrapped_field.field.name for wrapped_field in candidate_fields
                    ],
                )
            candidate_fields = named_fields
        matches = [
            wrapped_field
            for wrapped_field in candidate_fields
            if isinstance(entity, wrapped_field.type_endpoint)
        ]
        if not matches:
            raise NoFieldAcceptsEntity(
                subject=self, entity=entity, relationship_type=relationship_type
            )
        if len(matches) > 1:
            raise SeveralFieldsAcceptEntity(
                subject=self,
                entity=entity,
                relationship_type=relationship_type,
                field_names=[match.field.name for match in matches],
            )
        [match] = matches
        return match

    def _add_related_entity(
        self,
        *,
        entity: Any,
        relationship_type: type[IsSemanticRelationship],
        field_name: str = "",
    ) -> None:
        """
        Store ``entity`` in the one field of ``relationship_type`` that accepts it, as
        :meth:`_choose_field_for_entity` chooses it.

        :raises UnknownSemanticRelationshipField: See :meth:`_choose_field_for_entity`.
        :raises NoFieldAcceptsEntity: See :meth:`_choose_field_for_entity`.
        :raises SeveralFieldsAcceptEntity: See :meth:`_choose_field_for_entity`.
        """
        self._store_in_field(
            entity=entity,
            wrapped_field=self._choose_field_for_entity(
                entity=entity,
                relationship_type=relationship_type,
                field_name=field_name,
            ),
        )

    def _store_in_field(self, *, entity: Any, wrapped_field: WrappedField) -> None:
        """
        Put ``entity`` into ``wrapped_field``: appended when the field holds a list,
        replacing its value otherwise.
        """
        if wrapped_field.is_many_to_many_relationship:
            getattr(self, wrapped_field.field.name).append(entity)
        else:
            setattr(self, wrapped_field.field.name, entity)
