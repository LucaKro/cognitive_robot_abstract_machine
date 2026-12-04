"""
The concept class of annotations that have physical qualities.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from krrood.formal_ontology.quality import HasQualities
from krrood.patterns.mixin import Mixin
from semantic_digital_twin.semantic_annotations.qualities.quality import Quality
from semantic_digital_twin.world_description.world_entity import SemanticAnnotation
from semantic_digital_twin.world_description.world_modification import (
    synchronized_attribute_modification,
)

# %% Physical quality relationship


@dataclass(eq=False, kw_only=True)
class HasPhysicalQualities(SemanticAnnotation, HasQualities, Mixin):
    """
    Base for annotations that have physical qualities, such as the ripeness of a fruit.

    Each quality mixin (such as
    :class:`~semantic_digital_twin.semantic_annotations.qualities.mixins.HasRipeness`)
    declares a field holding a :class:`Quality`, marked with
    :class:`~krrood.formal_ontology.quality.IsQualityRelationship`.
    """

    @synchronized_attribute_modification
    def set_quality(self, *, quality: Quality, field_name: str = "") -> None:
        """
        Unlike :meth:`HasQualities.set_quality`, records the change in the world.
        """
        super().set_quality(quality=quality, field_name=field_name)
