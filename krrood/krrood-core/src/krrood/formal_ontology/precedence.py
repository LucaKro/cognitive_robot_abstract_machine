"""
Entities whose fields hold what they directly precede in a sequence, such as the next
step of a recipe or the next exit of a motorway: the precedence of DUL
:cite:p:`gangemi_dul_owl`.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from typing_extensions import Any, Generic, TypeVar

from krrood.formal_ontology.semantic_relationship import (
    HasSemanticRelationships,
    IsSemanticRelationship,
)
from krrood.patterns.mixin import Mixin
from krrood.patterns.subclass_safe_generic import SubClassSafeGeneric

# %% Relationship marker


@dataclass(kw_only=True)
class IsPrecedenceRelationship(IsSemanticRelationship):
    """
    Marks a field as holding entities its owner directly precedes in a sequence, such as
    Tuesday for Monday.

    Whether one entity directly precedes another depends on the sequence the model
    describes.
    """


# %% Entities with successors

TPrecedenceRelationship = TypeVar(
    "TPrecedenceRelationship",
    bound=IsPrecedenceRelationship,
    default=IsPrecedenceRelationship,
)


@dataclass(eq=False, kw_only=True)
class HasSuccessors(
    HasSemanticRelationships,
    Generic[TPrecedenceRelationship],
    SubClassSafeGeneric,
    Mixin,
):
    """
    Owner class of the precedence relation: entities whose precedence fields hold what
    they directly precede.
    """

    @property
    def successors(self) -> list[Any]:
        """
        :return: The entities this entity directly precedes, from all of its precedence
            fields.
        """
        return self.related_entities(
            relationship_type=self.get_type_of_generic_parameter(
                parameter=TPrecedenceRelationship
            )
        )
