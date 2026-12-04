"""
Biographies, printed copies, readings and recipe steps, for the tests of information
objects and precedence in :mod:`krrood.formal_ontology`.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass, field

from krrood.formal_ontology.basic_category import (
    Accomplishment,
    AgentivePhysicalObject,
    NonAgentivePhysicalObject,
    TimeInterval,
)
from krrood.formal_ontology.information import (
    HasRealizedInformation,
    HasTopics,
    InformationObject,
    IsRealizationRelationship,
    IsTopicRelationship,
)
from krrood.formal_ontology.precedence import HasSuccessors, IsPrecedenceRelationship

# %% Information objects


@dataclass(eq=False, kw_only=True)
class Author(AgentivePhysicalObject):
    """
    A person who writes.
    """

    name: str
    """
    The name of the author.
    """


@dataclass(eq=False, kw_only=True)
class Biography(InformationObject, HasTopics):
    """
    The text of a biography, about one person.
    """

    subject: Author | None = field(
        default=None, metadata=IsTopicRelationship().as_dict()
    )
    """
    The person the biography is about.
    """


@dataclass(eq=False, kw_only=True)
class Portrait(NonAgentivePhysicalObject, HasTopics):
    """
    A painted portrait, a physical object, that wrongly holds the person it shows as
    what it is about, as if it were an information object.
    """

    sitter: Author | None = field(
        default=None, metadata=IsTopicRelationship().as_dict()
    )
    """
    The person the portrait shows.
    """


# %% Realizations


@dataclass(eq=False, kw_only=True)
class PrintedCopy(NonAgentivePhysicalObject, HasRealizedInformation):
    """
    A printed copy of a biography.
    """

    text: Biography | None = field(
        default=None, metadata=IsRealizationRelationship().as_dict()
    )
    """
    The text the copy realizes.
    """


@dataclass(eq=False, kw_only=True)
class Reading(Accomplishment, HasRealizedInformation):
    """
    A public reading of a biography.
    """

    text: Biography | None = field(
        default=None, metadata=IsRealizationRelationship().as_dict()
    )
    """
    The text read out.
    """


@dataclass(eq=False, kw_only=True)
class PublicationYear(TimeInterval, HasRealizedInformation):
    """
    A year that wrongly holds a biography as what it realizes, although a region realizes
    nothing.
    """

    text: Biography | None = field(
        default=None, metadata=IsRealizationRelationship().as_dict()
    )
    """
    The biography published that year.
    """


# %% Sequences


@dataclass(eq=False, kw_only=True)
class RecipeStep(Accomplishment, HasSuccessors):
    """
    A step of a recipe, followed by the steps that come directly after it.
    """

    instruction: str
    """
    What to do in this step.
    """

    next_steps: list[RecipeStep] = field(
        default_factory=list, metadata=IsPrecedenceRelationship().as_dict()
    )
    """
    The steps directly after this one.
    """
