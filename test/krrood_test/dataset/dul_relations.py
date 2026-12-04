"""
Museum collections, cars, shelves and cups, for the tests of the relations
:mod:`krrood.formal_ontology` takes from DUL.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass, field

from krrood.formal_ontology.basic_category import (
    NonAgentivePhysicalObject,
    NonAgentiveSocialObject,
)
from krrood.formal_ontology.location import HasLocations, IsLocationRelationship
from krrood.formal_ontology.membership import (
    Collection,
    HasMembers,
    IsMembershipRelationship,
)
from krrood.formal_ontology.part_whole import HasComponents, IsComponentRelationship

# %% Physical objects


@dataclass(eq=False, kw_only=True)
class Painting(NonAgentivePhysicalObject):
    """
    A painting.
    """

    title: str
    """
    The title of the painting.
    """


@dataclass(eq=False, kw_only=True)
class Engine(NonAgentivePhysicalObject):
    """
    The engine of a car.
    """


@dataclass(eq=False, kw_only=True)
class Wheel(NonAgentivePhysicalObject):
    """
    A wheel of a car.
    """


@dataclass(eq=False, kw_only=True)
class Car(NonAgentivePhysicalObject, HasComponents):
    """
    A car whose engine and wheels are components of its design.
    """

    engine: Engine | None = field(
        default=None, metadata=IsComponentRelationship().as_dict()
    )
    """
    The engine of the car.
    """

    wheels: list[Wheel] = field(
        default_factory=list, metadata=IsComponentRelationship().as_dict()
    )
    """
    The wheels of the car.
    """


@dataclass(eq=False, kw_only=True)
class Warranty(NonAgentiveSocialObject):
    """
    The warranty of a car, a social object.
    """


@dataclass(eq=False, kw_only=True)
class CarWithWarrantyAsComponent(NonAgentivePhysicalObject, HasComponents):
    """
    A car that wrongly holds its warranty, a social object, as a component.
    """

    warranty: Warranty | None = field(
        default=None, metadata=IsComponentRelationship().as_dict()
    )
    """
    The warranty of the car.
    """


@dataclass(eq=False, kw_only=True)
class Table(NonAgentivePhysicalObject):
    """
    A table things stand on.
    """


@dataclass(eq=False, kw_only=True)
class Cup(NonAgentivePhysicalObject, HasLocations):
    """
    A cup located at the table it stands on.
    """

    table: Table | None = field(
        default=None, metadata=IsLocationRelationship().as_dict()
    )
    """
    The table the cup stands on.
    """


@dataclass(eq=False, kw_only=True)
class Shelf(NonAgentivePhysicalObject, HasMembers):
    """
    A shelf that wrongly holds the paintings on it as its members, as if it were a
    collection.
    """

    paintings: list[Painting] = field(
        default_factory=list, metadata=IsMembershipRelationship().as_dict()
    )
    """
    The paintings on the shelf.
    """


# %% Collections


@dataclass(eq=False, kw_only=True)
class MuseumCollection(Collection, HasMembers):
    """
    The collection of paintings of a museum.
    """

    paintings: list[Painting] = field(
        default_factory=list, metadata=IsMembershipRelationship().as_dict()
    )
    """
    The paintings in the collection.
    """
