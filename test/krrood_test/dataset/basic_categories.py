"""
Statues, clay, performances and musicians classified under the basic categories of DOLCE,
for the tests of :mod:`krrood.formal_ontology`.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass, field

from krrood.formal_ontology.basic_category import (
    Accomplishment,
    AgentivePhysicalObject,
    AmountOfMatter,
    NonAgentivePhysicalObject,
    NonAgentiveSocialObject,
    Process,
)
from krrood.formal_ontology.constitution import (
    HasConstituents,
    IsConstitutionRelationship,
)
from krrood.formal_ontology.part_whole import HasParts, IsPartWholeRelationship
from krrood.formal_ontology.participation import (
    HasParticipants,
    IsParticipationRelationship,
)

# %% Endurants


@dataclass(eq=False, kw_only=True)
class Clay(AmountOfMatter):
    """
    Some clay, which survives being reshaped.
    """


@dataclass(eq=False, kw_only=True)
class Bronze(AmountOfMatter):
    """
    Some bronze.
    """


@dataclass(eq=False, kw_only=True)
class Pedestal(NonAgentivePhysicalObject):
    """
    The pedestal a statue stands on.
    """


@dataclass(eq=False, kw_only=True)
class Statue(NonAgentivePhysicalObject, HasConstituents, HasParts):
    """
    A statue constituted by clay, with a pedestal as a part.
    """

    clay: Clay | None = field(
        default=None, metadata=IsConstitutionRelationship().as_dict()
    )
    """
    The clay the statue is made of.
    """

    pedestal: Pedestal | None = field(
        default=None, metadata=IsPartWholeRelationship().as_dict()
    )
    """
    The pedestal of the statue.
    """


@dataclass(eq=False, kw_only=True)
class TwoMaterialStatue(NonAgentivePhysicalObject, HasConstituents):
    """
    A statue made of clay and bronze, each in its own constitution field.
    """

    clay: Clay | None = field(
        default=None, metadata=IsConstitutionRelationship().as_dict()
    )
    """
    The clay part of the statue's matter.
    """

    bronze: Bronze | None = field(
        default=None, metadata=IsConstitutionRelationship().as_dict()
    )
    """
    The bronze part of the statue's matter.
    """


@dataclass(eq=False, kw_only=True)
class Ownership(NonAgentiveSocialObject):
    """
    The legal ownership of a statue, a social object.
    """


@dataclass(eq=False, kw_only=True)
class StatueWithOwnershipAsPart(NonAgentivePhysicalObject, HasParts):
    """
    A statue that wrongly holds its ownership, a social object, as a physical part.
    """

    ownership: Ownership | None = field(
        default=None, metadata=IsPartWholeRelationship().as_dict()
    )
    """
    The ownership of the statue.
    """


@dataclass(eq=False, kw_only=True)
class Musician(AgentivePhysicalObject):
    """
    A person who plays in a performance.
    """

    name: str
    """
    The name of the musician.
    """


# %% Perdurants


@dataclass(eq=False, kw_only=True)
class Movement(Accomplishment):
    """
    One movement of a performance.
    """


@dataclass(eq=False, kw_only=True)
class Performance(Accomplishment, HasParticipants, HasParts):
    """
    A performance of a symphony, with its musicians as participants and its movements
    as parts.
    """

    musicians: list[Musician] = field(
        default_factory=list, metadata=IsParticipationRelationship().as_dict()
    )
    """
    The musicians playing in the performance.
    """

    movements: list[Movement] = field(
        default_factory=list, metadata=IsPartWholeRelationship().as_dict()
    )
    """
    The movements of the performance, in order.
    """


@dataclass(eq=False, kw_only=True)
class Festival(Accomplishment, HasParticipants):
    """
    A festival that wrongly holds its performances, perdurants, as participants.
    """

    performances: list[Performance] = field(
        default_factory=list, metadata=IsParticipationRelationship().as_dict()
    )
    """
    The performances of the festival.
    """


@dataclass(eq=False, kw_only=True)
class Erosion(Process, HasConstituents):
    """
    An erosion that wrongly holds clay, an amount of matter, as what constitutes it.
    """

    clay: Clay | None = field(
        default=None, metadata=IsConstitutionRelationship().as_dict()
    )
    """
    The clay being eroded.
    """
