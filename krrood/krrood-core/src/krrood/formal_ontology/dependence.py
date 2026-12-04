"""
Entities whose fields hold what cannot be present without them, such as the qualities of
a thing: the specific constant dependence of DOLCE :cite:p:`masolo2003wonderweb`
(§3.3.2, Dd69).
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass
from itertools import product

from typing_extensions import Any, Generic, TypeVar

from krrood.formal_ontology.basic_category import Endurant, Perdurant, Quality
from krrood.formal_ontology.semantic_relationship import (
    HasSemanticRelationships,
    IsSemanticRelationship,
    RelataCategories,
)
from krrood.patterns.classproperty import classproperty
from krrood.patterns.mixin import Mixin
from krrood.patterns.subclass_safe_generic import SubClassSafeGeneric

# %% Relationship marker


@dataclass(kw_only=True)
class IsSpecificDependenceRelationship(IsSemanticRelationship):
    """
    Marks a field as holding entities that specifically depend on its owner: at any time
    such an entity is present, its owner is present too.
    """

    @classproperty
    def admitted_relata(cls) -> list[RelataCategories]:
        """
        :return: Any two endurants, perdurants or qualities; regions are not present in
            time, so dependence is not defined for them :cite:p:`masolo2003wonderweb`
            (note to Dd77).
        """
        return [
            RelataCategories(owner_category=owner, related_category=dependent)
            for owner, dependent in product((Endurant, Perdurant, Quality), repeat=2)
        ]


# %% Entities with dependents

TSpecificDependenceRelationship = TypeVar(
    "TSpecificDependenceRelationship",
    bound=IsSpecificDependenceRelationship,
    default=IsSpecificDependenceRelationship,
)


@dataclass(eq=False, kw_only=True)
class HasSpecificDependents(
    HasSemanticRelationships,
    Generic[TSpecificDependenceRelationship],
    SubClassSafeGeneric,
    Mixin,
):
    """
    Owner class of specific dependence: entities whose specific dependence fields hold
    what depends on them.
    """

    @property
    def specific_dependents(self) -> list[Any]:
        """
        :return: What specifically depends on this entity, from all of its specific
            dependence fields, those of narrower kinds such as qualities included.
        """
        return self.related_entities(
            relationship_type=self.get_type_of_generic_parameter(
                parameter=TSpecificDependenceRelationship
            )
        )
