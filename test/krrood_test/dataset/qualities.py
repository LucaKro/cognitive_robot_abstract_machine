"""
Roses, their colours, people and their percepts, for the tests of qualities, quales and
specific dependence in :mod:`krrood.formal_ontology`.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass, field

from krrood.formal_ontology.basic_category import (
    AgentivePhysicalObject,
    MentalObject,
    NonAgentivePhysicalObject,
    NonAgentiveSocialObject,
    PhysicalQuality,
    PhysicalRegion,
    QualityRegion,
)
from krrood.formal_ontology.dependence import (
    HasSpecificDependents,
    IsSpecificDependenceRelationship,
)
from krrood.formal_ontology.quality import (
    HasQuale,
    HasQualities,
    IsQualeRelationship,
    IsQualityRelationship,
)

# %% Regions


@dataclass(eq=False, kw_only=True)
class ColourRegion(PhysicalRegion):
    """
    A region of the colour space, such as a shade of red.
    """

    name: str
    """
    The name of the shade.
    """


# %% Qualities


@dataclass(eq=False, kw_only=True)
class Colour(PhysicalQuality, HasQuale):
    """
    The colour of a physical object.
    """

    shade: ColourRegion | None = field(
        default=None, metadata=IsQualeRelationship().as_dict()
    )
    """
    The shade the colour is in.
    """


@dataclass(eq=False, kw_only=True)
class Weight(PhysicalQuality, HasQuale):
    """
    The weight of a physical object.
    """

    kilograms: float | None = field(
        default=None, metadata=IsQualeRelationship().as_dict()
    )
    """
    The weight in kilograms.
    """


# %% Bearers


@dataclass(eq=False, kw_only=True)
class Rose(NonAgentivePhysicalObject, HasQualities):
    """
    A rose with a colour and a weight.
    """

    colour: Colour | None = field(
        default=None, metadata=IsQualityRelationship().as_dict()
    )
    """
    The colour of the rose.
    """

    weight: Weight | None = field(
        default=None, metadata=IsQualityRelationship().as_dict()
    )
    """
    The weight of the rose.
    """


@dataclass(eq=False, kw_only=True)
class Percept(MentalObject):
    """
    What a person perceives, which exists only while the person does.
    """


@dataclass(eq=False, kw_only=True)
class Person(AgentivePhysicalObject, HasQualities):
    """
    A person with a weight and percepts.
    """

    weight: Weight | None = field(
        default=None, metadata=IsQualityRelationship().as_dict()
    )
    """
    The weight of the person.
    """

    percepts: list[Percept] = field(
        default_factory=list, metadata=IsSpecificDependenceRelationship().as_dict()
    )
    """
    What the person perceives.
    """


@dataclass(eq=False, kw_only=True)
class Law(NonAgentiveSocialObject, HasQualities):
    """
    A law that wrongly holds a colour, a physical quality, as one of its qualities.
    """

    colour: Colour | None = field(
        default=None, metadata=IsQualityRelationship().as_dict()
    )
    """
    The colour of the law.
    """


@dataclass(eq=False, kw_only=True)
class Painter(AgentivePhysicalObject, HasSpecificDependents):
    """
    A painter who wrongly holds a region of the colour space as depending on them.
    """

    favourite_shade: QualityRegion | None = field(
        default=None, metadata=IsSpecificDependenceRelationship().as_dict()
    )
    """
    The shade the painter likes best.
    """
