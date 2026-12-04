"""
Tests of how the semantic annotations are classified under the basic categories of
DOLCE, and what that admits for their physical parts.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass, field

import pytest

from krrood.formal_ontology.basic_category import (
    Feature,
    NonAgentivePhysicalObject,
    PhysicalEndurant,
)
from krrood.formal_ontology.exceptions import RelataOutsideCategories
from krrood.formal_ontology.information import InformationObject
from krrood.formal_ontology.part_whole import HasParts, IsPartWholeRelationship
from krrood.utils import recursive_subclasses
from semantic_digital_twin.semantic_annotations.part_whole.relationship_marker import (
    IsPhysicalPartWholeRelationship,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Aperture,
    EntryWay,
)
from semantic_digital_twin.world_description.world_entity import SemanticAnnotation

# %% Categories of annotations


@pytest.mark.parametrize(
    "annotation_type",
    recursive_subclasses(SemanticAnnotation),
    ids=lambda annotation_type: annotation_type.__qualname__,
)
def test_every_annotation_is_a_physical_endurant(annotation_type: type):
    """
    What an annotation stands for has a place in the world.
    """
    assert issubclass(annotation_type, PhysicalEndurant)


@pytest.mark.parametrize(
    "aperture_type",
    [Aperture, EntryWay],
    ids=lambda aperture_type: aperture_type.__name__,
)
def test_an_opening_is_a_feature_of_its_host(aperture_type: type):
    """
    An opening, like a hole, is a feature in DOLCE, not a physical object.
    """
    assert issubclass(aperture_type, Feature)


# %% Physical parts


def test_physical_parthood_admits_only_relata_parthood_admits():
    """
    A physical part-whole field can stand wherever a part-whole field is expected.
    """
    for relata in IsPhysicalPartWholeRelationship.admitted_relata:
        assert any(
            issubclass(relata.owner_category, broader.owner_category)
            and issubclass(relata.related_category, broader.related_category)
            for broader in IsPartWholeRelationship.admitted_relata
        )


@dataclass(kw_only=True)
class AssemblyInstructions(InformationObject):
    """
    The instructions for assembling a piece of furniture, an information object.
    """


@dataclass(eq=False, kw_only=True)
class FurnitureWithInstructionsAsPart(
    NonAgentivePhysicalObject, HasParts[IsPhysicalPartWholeRelationship]
):
    """
    A piece of furniture that wrongly holds its assembly instructions as a physical part.
    It is no semantic annotation, so the checks over every annotation leave it out.
    """

    instructions: AssemblyInstructions | None = field(
        default=None, metadata=IsPhysicalPartWholeRelationship().as_dict()
    )
    """
    The assembly instructions of the furniture.
    """


def test_an_information_object_as_physical_part_is_refused():
    """
    Only a physical endurant can be mounted as a physical part.
    """
    with pytest.raises(RelataOutsideCategories):
        IsPhysicalPartWholeRelationship.check_each_marked_field_relates_admitted_categories(
            clazz=FurnitureWithInstructionsAsPart
        )
