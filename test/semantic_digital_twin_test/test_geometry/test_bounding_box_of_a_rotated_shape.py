"""
The bounding boxes of a shape whose origin is rotated.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Point3Dimensional,
)
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.geometry import (
    Box,
    PlanarBoundingBox,
    Scale,
    VolumetricBoundingBox,
)
from semantic_digital_twin.world_description.shape_collection import (
    BoundingBoxCollection,
    ShapeCollection,
)
from semantic_digital_twin.world_description.world_entity import Body


# %% a long box turned a quarter turn about z, so it runs along y


@pytest.fixture
def body_with_turned_box() -> Body:
    world = World()
    with world.modify_world():
        body = Body(name=PrefixedName(name="body"))
        turned_box = Box(
            origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                yaw=math.pi / 2, reference_frame=body
            ),
            scale=Scale(x=1.0, y=0.1, z=0.1),
        )
        body.collision = ShapeCollection(shapes=[turned_box], reference_frame=body)
        world.add_body(body=body)
    return body


def point_along_y(body: Body) -> Point3Dimensional:
    return Point3Dimensional(0.0, 0.4, 0.0, reference_frame=body)


# %% the bounding box of a shape covers the shape as it is turned


def test_the_bounding_box_of_a_turned_shape_contains_a_point_of_the_shape(
    body_with_turned_box: Body,
) -> None:
    bounding_box = body_with_turned_box.collision[0].local_frame_bounding_box

    assert bounding_box.contains(point=point_along_y(body_with_turned_box))


def test_a_bounding_box_collection_from_a_turned_shape_contains_a_point_of_the_shape(
    body_with_turned_box: Body,
) -> None:
    collection = BoundingBoxCollection.from_shapes(
        shapes=body_with_turned_box.collision
    )

    assert collection.contains(point=point_along_y(body_with_turned_box))


def test_the_bounding_box_of_a_turned_shape_leaves_out_a_point_beside_the_shape(
    body_with_turned_box: Body,
) -> None:
    bounding_box = body_with_turned_box.collision[0].local_frame_bounding_box

    assert not bounding_box.contains(
        point=Point3Dimensional(0.4, 0.0, 0.0, reference_frame=body_with_turned_box)
    )


def test_the_merged_bounding_box_covers_turned_shapes(
    body_with_turned_box: Body,
) -> None:
    collection = BoundingBoxCollection.from_shapes(
        shapes=body_with_turned_box.collision
    )

    merged = collection.bounding_box()

    mesh_bounds = body_with_turned_box.collision.combined_mesh.bounds
    assert np.allclose(merged.to_array_bounds().lower, mesh_bounds[0])
    assert np.allclose(merged.to_array_bounds().upper, mesh_bounds[1])


def test_a_bounding_box_turned_into_a_box_stays_turned(
    body_with_turned_box: Body,
) -> None:
    turned_box = body_with_turned_box.collision[0]

    box = turned_box.local_frame_bounding_box.to_box()

    assert np.allclose(box.origin.to_np(), turned_box.origin.to_np())
    assert box.scale == turned_box.scale


# %% boxes whose origin is neither at the frame nor aligned with it


def test_the_intervals_of_a_box_turned_halfway_span_its_corners(
    body_with_turned_box: Body,
) -> None:
    box = VolumetricBoundingBox(
        min_x=0.0,
        min_y=0.0,
        min_z=0.0,
        max_x=1.0,
        max_y=1.0,
        max_z=1.0,
        origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=5.0, yaw=math.pi / 4, reference_frame=body_with_turned_box
        ),
    )

    bounds = box.to_array_bounds()

    half_diagonal = math.sqrt(2) / 2
    assert np.allclose(bounds.lower, [5.0 - half_diagonal, 0.0, 0.0])
    assert np.allclose(bounds.upper, [5.0 + half_diagonal, 2 * half_diagonal, 1.0])


def test_the_intervals_of_a_turned_planar_box_span_its_corners(
    body_with_turned_box: Body,
) -> None:
    box = PlanarBoundingBox(
        min_x=0.0,
        min_y=0.0,
        max_x=2.0,
        max_y=1.0,
        origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            yaw=math.pi / 2, reference_frame=body_with_turned_box
        ),
    )

    bounds = box.to_array_bounds()

    assert np.allclose(bounds.lower, [-1.0, 0.0])
    assert np.allclose(bounds.upper, [0.0, 2.0])


def test_an_unbounded_axis_leaves_the_other_axes_bounded(
    body_with_turned_box: Body,
) -> None:
    box = VolumetricBoundingBox(
        min_x=-1.0,
        min_y=-1.0,
        min_z=-math.inf,
        max_x=1.0,
        max_y=1.0,
        max_z=math.inf,
        origin=HomogeneousTransformationMatrix3Dimensional(
            reference_frame=body_with_turned_box
        ),
    )

    bounds = box.to_array_bounds()

    assert bounds.lower.tolist() == [-1.0, -1.0, -math.inf]
    assert bounds.upper.tolist() == [1.0, 1.0, math.inf]


@pytest.mark.parametrize("yaw", [0.0, math.pi / 2])
def test_the_intersection_of_shifted_boxes_lies_where_both_are(
    body_with_turned_box: Body, yaw: float
) -> None:
    first, second = (
        Box(
            origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=x, yaw=yaw, reference_frame=body_with_turned_box
            ),
            scale=Scale(x=2.0, y=2.0, z=2.0),
        ).local_frame_bounding_box
        for x in (5.0, 6.0)
    )

    bounds = first.intersection_with(other=second).to_array_bounds()

    assert np.allclose(bounds.lower, [5.0, -1.0, -1.0])
    assert np.allclose(bounds.upper, [6.0, 1.0, 1.0])
