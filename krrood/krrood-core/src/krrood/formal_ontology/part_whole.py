"""
The part-whole relationship of mereology :cite:p:`simons1987parts`: wholes whose fields
hold their parts, such as the title and sections of a report or the cells of a table
column.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING, Any, Generic, TypeVar

from krrood.formal_ontology.basic_category import (
    AbstractEntity,
    ArbitrarySum,
    NonPhysicalEndurant,
    Perdurant,
    PhysicalEndurant,
)
from krrood.formal_ontology.semantic_relationship import (
    HasSemanticRelationships,
    IsSemanticRelationship,
    RelataCategories,
)
from krrood.patterns.classproperty import classproperty
from krrood.patterns.mixin import Mixin
from krrood.patterns.subclass_safe_generic import SubClassSafeGeneric

if TYPE_CHECKING:
    from krrood.class_diagrams.wrapped_field import WrappedField

# %% Relationship marker


@dataclass(kw_only=True)
class IsPartWholeRelationship(IsSemanticRelationship):
    """
    Marks a field as holding a *part* of its owner (the part-whole relation).

    Subclasses tell kinds of part-whole relation apart :cite:p:`winston1987taxonomy`, or
    describe how a part relates to its whole in a domain; a field marked with one of
    them is a part-whole relationship field as well.
    """

    @classproperty
    def admitted_relata(cls) -> list[RelataCategories]:
        """
        :return: A whole and its part of the same kind: both physical endurants, both
            non-physical endurants, both arbitrary sums, both perdurants or both
            abstract entities :cite:p:`masolo2003wonderweb` (Ad1 to Ad3, Ad10 to Ad12).
        """
        return [
            RelataCategories(owner_category=category, related_category=category)
            for category in (
                PhysicalEndurant,
                NonPhysicalEndurant,
                ArbitrarySum,
                Perdurant,
                AbstractEntity,
            )
        ]


# %% Wholes

TPartWholeRelationship = TypeVar(
    "TPartWholeRelationship",
    bound=IsPartWholeRelationship,
    default=IsPartWholeRelationship,
)


@dataclass(eq=False, kw_only=True)
class HasParts(
    HasSemanticRelationships,
    Generic[TPartWholeRelationship],
    SubClassSafeGeneric,
    Mixin,
):
    """
    Owner class of the part-whole relationship: wholes, whose part-whole relationship
    fields hold their parts.

    A domain that narrows the kind binds it once, in a subclass its own wholes inherit.
    """

    def add(self, *, part: Any, field_name: str = "") -> None:
        """
        Add ``part`` to the part-whole relationship field whose type accepts it.

        :param part: The part to add.
        :param field_name: The name of the part-whole relationship field to add the part
            to, which resolves the ambiguity when several fields accept ``type(part)``.
            When empty, the field is chosen by type alone.
        :raises UnknownSemanticRelationshipField: If ``field_name`` names no part-whole
            relationship field of this whole.
        :raises NoFieldAcceptsEntity: If no part-whole relationship field accepts
            ``type(part)``.
        :raises SeveralFieldsAcceptEntity: If several part-whole relationship fields
            accept ``type(part)``.
        """
        wrapped_field = self._choose_field_for_entity(
            entity=part,
            relationship_type=self.get_type_of_generic_parameter(
                parameter=TPartWholeRelationship
            ),
            field_name=field_name,
        )
        self._attach_part(part=part, wrapped_field=wrapped_field)
        self._store_in_field(entity=part, wrapped_field=wrapped_field)

    def _attach_part(self, *, part: Any, wrapped_field: WrappedField) -> None:
        """
        Join ``part`` to this whole before it is stored in ``wrapped_field``; a whole
        whose parts need nothing beyond being held in a field does nothing here.

        :param part: The part being added.
        :param wrapped_field: The part-whole relationship field it is added to.
        """

    @property
    def parts(self) -> list[Any]:
        """
        :return: The parts of this whole, from all of its part-whole relationship fields.
        """
        return self.related_entities(
            relationship_type=self.get_type_of_generic_parameter(
                parameter=TPartWholeRelationship
            )
        )


# %% Components


@dataclass(kw_only=True)
class IsComponentRelationship(IsPartWholeRelationship):
    """
    Marks a field as holding a component of its owner: a proper part with a place in the
    design of a system, such as the engine of a car.

    Unlike parthood in general, a component of a component need not be a component of
    the whole.
    """

    @classproperty
    def admitted_relata(cls) -> list[RelataCategories]:
        """
        :return: A system and its component, both endurants of the same kind
            :cite:p:`gangemi_dul_owl` (*hasComponent*), within the pairs
            :class:`IsPartWholeRelationship` admits.
        """
        return [
            RelataCategories(owner_category=category, related_category=category)
            for category in (PhysicalEndurant, NonPhysicalEndurant, ArbitrarySum)
        ]


@dataclass(eq=False, kw_only=True)
class HasComponents(HasParts[IsComponentRelationship]):
    """
    Wholes whose parts are all components: systems, whose design gives each part its
    place.
    """
