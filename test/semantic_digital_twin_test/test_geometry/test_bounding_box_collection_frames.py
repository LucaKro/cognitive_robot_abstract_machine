"""
Bounding box collections given boxes, shapes or collections in different frames.
"""

from __future__ import annotations

import pytest

from krrood_spatial_math.exceptions import ReferenceFrameMismatchError
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.exceptions import (
    MissingReferenceFrameError,
)
from semantic_digital_twin.world_description.geometry import Box
from semantic_digital_twin.world_description.shape_collection import (
    BoundingBoxCollection,
    ShapeCollection,
)
from semantic_digital_twin.world_description.world_entity import Body

# %% two frames and a shape in each


@pytest.fixture
def frames() -> list[Body]:
    """
    The root bodies of two worlds.
    """
    return [
        World.create_with_root_body(root_body_name=name).root
        for name in ("first", "second")
    ]


@pytest.fixture
def boxes(frames: list[Body]) -> list[Box]:
    """
    One box in each of the frames.
    """
    return [
        Box(origin=HomogeneousTransformationMatrix3Dimensional(reference_frame=frame))
        for frame in frames
    ]


# %% mixed frames are refused


def test_a_collection_rejects_a_box_of_another_frame(
    frames: list[Body], boxes: list[Box]
) -> None:
    with pytest.raises(ReferenceFrameMismatchError) as raised:
        BoundingBoxCollection(
            shapes=[box.local_frame_bounding_box for box in boxes],
            reference_frame=frames[0],
        )

    assert raised.value.actual_frame is frames[1]


def test_collections_of_different_frames_are_not_merged(frames: list[Body]) -> None:
    first, second = (
        BoundingBoxCollection(shapes=[], reference_frame=frame) for frame in frames
    )

    with pytest.raises(ReferenceFrameMismatchError) as raised:
        first.merge(other=second)

    assert raised.value.expected_frame is frames[0]
    assert raised.value.actual_frame is frames[1]


def test_shapes_of_different_frames_are_not_bounded_together(
    frames: list[Body], boxes: list[Box]
) -> None:
    shapes = ShapeCollection(shapes=boxes, reference_frame=frames[0])

    with pytest.raises(ReferenceFrameMismatchError) as raised:
        BoundingBoxCollection.from_shapes(shapes=shapes)

    assert raised.value.actual_frame is frames[1]


def test_a_collection_needs_a_reference_frame() -> None:
    with pytest.raises(MissingReferenceFrameError):
        BoundingBoxCollection(shapes=[])
