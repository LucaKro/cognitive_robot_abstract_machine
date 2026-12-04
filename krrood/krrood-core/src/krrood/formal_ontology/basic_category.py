"""
The basic categories of particulars of DOLCE :cite:p:`masolo2003wonderweb` (§3.2, Figure
2), and the situations DOLCE-Lite-Plus adds to them (Appendix C), for the classes of a
domain to inherit.

A class says what kind of entity its instances are by inheriting the most specific
category that fits, such as :class:`AmountOfMatter` for some gold.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from krrood.formal_ontology.exceptions import DisjointBasicCategoriesCombined
from krrood.utils import recursive_subclasses

# %% Particulars


@dataclass(eq=False, kw_only=True)
class Particular:
    """
    An entity that cannot have instances, the domain of discourse of DOLCE.

    The basic categories are the subclasses this module defines. Sibling basic
    categories are disjoint, so a class that inherits two of them is refused when it is
    defined.
    """

    def __init_subclass__(cls, **kwargs: object) -> None:
        """
        :raises DisjointBasicCategoriesCombined: If the new class inherits two sibling
            basic categories, or a subcategory of each of two siblings.
        """
        super().__init_subclass__(**kwargs)
        basic_categories = [
            category
            for category in recursive_subclasses(Particular)
            if category.__module__ == Particular.__module__
        ]
        for category in [Particular, *basic_categories]:
            inherited_subcategories = [
                subcategory
                for subcategory in category.__subclasses__()
                if subcategory in basic_categories
                and subcategory is not cls
                and subcategory in cls.__mro__
            ]
            if len(inherited_subcategories) > 1:
                raise DisjointBasicCategoriesCombined(
                    clazz=cls, disjoint_categories=inherited_subcategories
                )


# %% Endurants


@dataclass(eq=False, kw_only=True)
class Endurant(Particular):
    """
    An entity that is wholly present at any time it is present, and can change while
    staying the same, such as a piece of paper turning yellow.

    DUL calls it *Object*.
    """


@dataclass(eq=False, kw_only=True)
class PhysicalEndurant(Endurant):
    """
    An endurant with a direct spatial location.
    """


@dataclass(eq=False, kw_only=True)
class AmountOfMatter(PhysicalEndurant):
    """
    A physical endurant with no unity, referred to by a mass noun, such as some gold or
    some air.

    It changes its identity when it changes any part.
    """


@dataclass(eq=False, kw_only=True)
class Feature(PhysicalEndurant):
    """
    A physical endurant that depends on a physical object, its host, such as a hole, an
    edge or a boundary.

    Some features are parts of their host and some, like a hole, are not.
    """


@dataclass(eq=False, kw_only=True)
class PhysicalObject(PhysicalEndurant):
    """
    A physical endurant with unity, which can change some of its parts while staying the
    same, such as a hammer or a house.
    """


@dataclass(eq=False, kw_only=True)
class AgentivePhysicalObject(PhysicalObject):
    """
    A physical object to which intentions, beliefs and desires are ascribed, such as a
    human person.
    """


@dataclass(eq=False, kw_only=True)
class NonAgentivePhysicalObject(PhysicalObject):
    """
    A physical object to which no intentions are ascribed, such as a hammer, a house or
    a human body.
    """


@dataclass(eq=False, kw_only=True)
class NonPhysicalEndurant(Endurant):
    """
    An endurant without a direct spatial location, which depends on a physical endurant.
    """


@dataclass(eq=False, kw_only=True)
class NonPhysicalObject(NonPhysicalEndurant):
    """
    A non-physical endurant with unity, mental or social.
    """


@dataclass(eq=False, kw_only=True)
class MentalObject(NonPhysicalObject):
    """
    A non-physical object that depends on an agentive physical object, such as a
    percept.
    """


@dataclass(eq=False, kw_only=True)
class SocialObject(NonPhysicalObject):
    """
    A non-physical object that depends on a community of agents, such as a law or a
    currency.
    """


@dataclass(eq=False, kw_only=True)
class AgentiveSocialObject(SocialObject):
    """
    A social object to which intentions are ascribed.
    """


@dataclass(eq=False, kw_only=True)
class SocialAgent(AgentiveSocialObject):
    """
    An agentive social object that depends on agentive physical objects, such as a legal
    person or a party to a contract.
    """


@dataclass(eq=False, kw_only=True)
class Society(AgentiveSocialObject):
    """
    An agentive social object constituted by social agents, such as a company or a bank.
    """


@dataclass(eq=False, kw_only=True)
class NonAgentiveSocialObject(SocialObject):
    """
    A social object to which no intentions are ascribed, such as a law, an economic
    system or a currency.
    """


@dataclass(eq=False, kw_only=True)
class ArbitrarySum(Endurant):
    """
    An endurant that is the mere sum of other endurants without unity, such as my left
    foot and my car taken together.
    """


# %% Perdurants


@dataclass(eq=False, kw_only=True)
class Perdurant(Particular):
    """
    An entity that happens in time and has temporal parts, of which only some are
    present at any time, such as a reading or a race.

    DUL calls it *Event*.
    """


@dataclass(eq=False, kw_only=True)
class Event(Perdurant):
    """
    A perdurant that is not cumulative: the sum of two of them is not one of the same
    type, such as two ascents.
    """


@dataclass(eq=False, kw_only=True)
class Achievement(Event):
    """
    An atomic event, such as reaching a summit or a departure.
    """


@dataclass(eq=False, kw_only=True)
class Accomplishment(Event):
    """
    An event with proper parts, such as a conference or an ascent.
    """


@dataclass(eq=False, kw_only=True)
class Stative(Perdurant):
    """
    A cumulative perdurant: the sum of two of them is one of the same type, such as two
    sittings.
    """


@dataclass(eq=False, kw_only=True)
class State(Stative):
    """
    A stative perdurant whose temporal parts are all of its type, such as being open.
    """


@dataclass(eq=False, kw_only=True)
class Process(Stative):
    """
    A stative perdurant that has temporal parts not of its type, such as running, whose
    very short parts are no runnings.
    """


# %% Qualities


@dataclass(eq=False, kw_only=True)
class Quality(Particular):
    """
    An entity that inheres in exactly one other entity and can be perceived or measured,
    such as the colour of a rose.

    Its value is its position in a quality space.
    """


@dataclass(eq=False, kw_only=True)
class TemporalQuality(Quality):
    """
    A quality that inheres in a perdurant, such as its duration.
    """


@dataclass(eq=False, kw_only=True)
class TemporalLocation(TemporalQuality):
    """
    The temporal quality locating a perdurant in time, whose value is a temporal region.
    """


@dataclass(eq=False, kw_only=True)
class PhysicalQuality(Quality):
    """
    A quality that inheres in a physical endurant, such as the weight of a pen or the
    colour of an apple.
    """


@dataclass(eq=False, kw_only=True)
class SpatialLocation(PhysicalQuality):
    """
    The physical quality locating a physical endurant in space, whose value is a space
    region.
    """


@dataclass(eq=False, kw_only=True)
class AbstractQuality(Quality):
    """
    A quality that inheres in a non-physical endurant, such as the value of an asset.
    """


# %% Abstract entities


@dataclass(eq=False, kw_only=True)
class AbstractEntity(Particular):
    """
    An entity that has neither spatial nor temporal qualities and is no quality.
    """


@dataclass(eq=False, kw_only=True)
class QualityRegion(AbstractEntity):
    """
    A region of a quality space, in which the values of qualities lie, such as the red
    region of the colour space.

    DUL calls it *Region*.
    """


@dataclass(eq=False, kw_only=True)
class TemporalRegion(QualityRegion):
    """
    A region of the space of temporal qualities, such as the time axis or one second.
    """


@dataclass(eq=False, kw_only=True)
class TimeInterval(TemporalRegion):
    """
    A temporal region that is an interval of time, such as 22 June 2002.
    """


@dataclass(eq=False, kw_only=True)
class PhysicalRegion(QualityRegion):
    """
    A region of the space of physical qualities, such as physical space, an area of the
    colour spectrum or 80 kg.
    """


@dataclass(eq=False, kw_only=True)
class SpaceRegion(PhysicalRegion):
    """
    A region of physical space, the value of a spatial location.
    """


@dataclass(eq=False, kw_only=True)
class AbstractRegion(QualityRegion):
    """
    A region of the space of abstract qualities, such as the conventional value of 1
    Euro.
    """


# %% Situations


@dataclass(eq=False, kw_only=True)
class Situation(Particular):
    """
    A view on a set of entities that satisfies a description, such as the execution of a
    plan.

    DOLCE-Lite-Plus adds it as a category disjoint from the others.
    """
