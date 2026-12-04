"""
The quality inherence and quale relations of DOLCE :cite:p:`masolo2003wonderweb`
(§3.2.2, §3.3.5): bearers whose fields hold their qualities, such as the colour of a
rose, and qualities whose fields hold their value in a quality space, such as a shade of
red.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from typing_extensions import Any, Generic, TypeVar

from krrood.formal_ontology.basic_category import (
    AbstractQuality,
    AbstractRegion,
    NonPhysicalEndurant,
    Perdurant,
    PhysicalEndurant,
    PhysicalQuality,
    PhysicalRegion,
    TemporalQuality,
    TemporalRegion,
)
from krrood.formal_ontology.dependence import (
    HasSpecificDependents,
    IsSpecificDependenceRelationship,
)
from krrood.formal_ontology.semantic_relationship import (
    HasSemanticRelationships,
    IsSemanticRelationship,
    RelataCategories,
)
from krrood.patterns.classproperty import classproperty
from krrood.patterns.mixin import Mixin
from krrood.patterns.subclass_safe_generic import SubClassSafeGeneric

# %% Quality inherence


@dataclass(kw_only=True)
class IsQualityRelationship(IsSpecificDependenceRelationship):
    """
    Marks a field as holding a quality of its owner: an aspect of it that can be
    perceived or measured, which inheres in it alone and cannot be present without it.
    """

    @classproperty
    def admitted_relata(cls) -> list[RelataCategories]:
        """
        :return: A temporal quality of a perdurant, a physical quality of a physical
            endurant, an abstract quality of a non-physical endurant, or a quality of a
            quality of the same kind :cite:p:`masolo2003wonderweb` (Ad38 to Ad41).
        """
        return [
            RelataCategories(owner_category=bearer, related_category=quality)
            for quality, bearers in (
                (TemporalQuality, (Perdurant, TemporalQuality)),
                (PhysicalQuality, (PhysicalEndurant, PhysicalQuality)),
                (AbstractQuality, (NonPhysicalEndurant, AbstractQuality)),
            )
            for bearer in bearers
        ]


TQualityRelationship = TypeVar(
    "TQualityRelationship",
    bound=IsQualityRelationship,
    default=IsQualityRelationship,
)


@dataclass(eq=False, kw_only=True)
class HasQualities(
    HasSpecificDependents,
    Generic[TQualityRelationship],
    SubClassSafeGeneric,
    Mixin,
):
    """
    Owner class of quality inherence: bearers whose quality fields hold their qualities.

    A bearer's qualities are among its specific dependents.
    """

    def set_quality(self, *, quality: Any, field_name: str = "") -> None:
        """
        Set ``quality`` as a quality of this bearer, in the quality field whose type
        accepts it. A single-valued field has its quality replaced; a list field gets it
        appended.

        :param quality: The quality to set.
        :param field_name: The name of the quality field to set it in, which resolves
            the ambiguity when several fields accept ``type(quality)``. When empty, the
            field is chosen by type alone.
        :raises UnknownSemanticRelationshipField: If ``field_name`` names no quality
            field of this bearer.
        :raises NoFieldAcceptsEntity: If no quality field accepts ``type(quality)``.
        :raises SeveralFieldsAcceptEntity: If several quality fields accept
            ``type(quality)``.
        """
        self._add_related_entity(
            entity=quality,
            relationship_type=self.get_type_of_generic_parameter(
                parameter=TQualityRelationship
            ),
            field_name=field_name,
        )

    @property
    def qualities(self) -> list[Any]:
        """
        :return: The qualities of this bearer, from all of its quality fields.
        """
        return self.related_entities(
            relationship_type=self.get_type_of_generic_parameter(
                parameter=TQualityRelationship
            )
        )


# %% Quale


@dataclass(kw_only=True)
class IsQualeRelationship(IsSemanticRelationship):
    """
    Marks a field of a quality that holds its quale: a region of its quality space the
    quality is in, such as the shade of red of the colour of a rose.

    The quale can change while the quality stays the same.
    """

    @classproperty
    def admitted_relata(cls) -> list[RelataCategories]:
        """
        :return: A temporal quality and a temporal region, a physical quality and a
            physical region, or an abstract quality and an abstract region
            :cite:p:`masolo2003wonderweb` (Ad52, Ad58 to Ad60).
        """
        return [
            RelataCategories(owner_category=quality, related_category=region)
            for quality, region in (
                (TemporalQuality, TemporalRegion),
                (PhysicalQuality, PhysicalRegion),
                (AbstractQuality, AbstractRegion),
            )
        ]


TQualeRelationship = TypeVar(
    "TQualeRelationship",
    bound=IsQualeRelationship,
    default=IsQualeRelationship,
)


@dataclass(eq=False, kw_only=True)
class HasQuale(
    HasSemanticRelationships,
    Generic[TQualeRelationship],
    SubClassSafeGeneric,
    Mixin,
):
    """
    Owner class of the quale relation: qualities whose quale fields hold the regions of
    their quality space they are in.
    """

    @property
    def quales(self) -> list[Any]:
        """
        :return: The quales of this quality, from all of its quale fields.
        """
        return self.related_entities(
            relationship_type=self.get_type_of_generic_parameter(
                parameter=TQualeRelationship
            )
        )
