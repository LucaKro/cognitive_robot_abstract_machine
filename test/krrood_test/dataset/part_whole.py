"""
Tables whose fields hold their parts, for the tests of :mod:`krrood.formal_ontology.part_whole`.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass, field

from typing_extensions import TYPE_CHECKING, Any

from krrood.formal_ontology.part_whole import HasParts, IsPartWholeRelationship

if TYPE_CHECKING:
    from krrood.class_diagrams.wrapped_field import WrappedField

# %% Relationship marker


@dataclass(kw_only=True)
class IsOrderedPartWholeRelationship(IsPartWholeRelationship):
    """
    Marks a field as holding parts of its owner whose order matters.
    """


# %% Owner of the ordered kind


@dataclass(eq=False, kw_only=True)
class HasOrderedParts(HasParts[IsOrderedPartWholeRelationship]):
    """
    Wholes whose parts are all ordered, binding the narrower kind once for its subclasses.
    """


# %% Parts


@dataclass(kw_only=True)
class Caption:
    """
    The caption of a table.
    """

    text: str
    """
    What the caption says.
    """


@dataclass(eq=False, kw_only=True)
class Column:
    """
    A column of a table.
    """

    header: str
    """
    The header of the column.
    """

    table: Table | None = None
    """
    The table the column was attached to, if any.
    """


# %% Wholes


@dataclass(eq=False, kw_only=True)
class Table(HasParts):
    """
    A whole with a caption and columns, the columns in an ordered part-whole field.
    """

    caption: Caption | None = field(
        default=None, metadata=IsPartWholeRelationship().as_dict()
    )
    """
    The caption of the table.
    """

    columns: list[Column] = field(
        default_factory=list, metadata=IsOrderedPartWholeRelationship().as_dict()
    )
    """
    The columns of the table, from left to right.
    """


@dataclass(eq=False, kw_only=True)
class TableThatAttachesItsColumns(Table):
    """
    A table that sets itself as the table of every part it is given.
    """

    def _attach_part(self, *, part: Any, wrapped_field: WrappedField) -> None:
        part.table = self


@dataclass(eq=False, kw_only=True)
class ColumnSequence(HasOrderedParts):
    """
    A whole that holds only columns, in order.
    """

    columns: list[Column] = field(
        default_factory=list, metadata=IsOrderedPartWholeRelationship().as_dict()
    )
    """
    The columns, from left to right.
    """
