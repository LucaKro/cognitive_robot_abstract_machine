"""
How often a ray tracer builds the mesh of its scene.
"""

from __future__ import annotations

import numpy as np
import pytest
import trimesh

from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import (
    Connection6DoF,
    FixedConnection,
)
from semantic_digital_twin.world_description.geometry import Box, Scale
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body


# %% a world with one box under a reused ray tracer


def body_with_boxes(*, name: str, x_positions: list[float]) -> Body:
    """
    :param name: The name of the body.
    :param x_positions: Where along the x axis of the body to put a box.
    :return: A body with one box of 0.2 m at each of the positions.
    """
    body = Body(name=PrefixedName(name=name))
    body.collision = ShapeCollection(
        shapes=[
            Box(
                origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=x, reference_frame=body
                ),
                scale=Scale(x=0.2, y=0.2, z=0.2),
            )
            for x in x_positions
        ],
        reference_frame=body,
    )
    return body


@pytest.fixture
def world_with_a_box() -> World:
    world = World.create_with_root_body(root_body_name="root")
    with world.modify_world():
        world.add_connection(
            connection=FixedConnection(
                parent=world.root, child=body_with_boxes(name="box", x_positions=[0.0])
            )
        )
    return world


@pytest.fixture
def world_with_a_movable_box() -> World:
    world = World.create_with_root_body(root_body_name="root")
    with world.modify_world():
        world.add_connection(
            connection=Connection6DoF.create_with_dofs(
                world=world,
                parent=world.root,
                child=body_with_boxes(name="box", x_positions=[0.0]),
            )
        )
    return world


# %% rays cast while the world stands still share one scene mesh


def test_ray_tests_at_one_state_build_the_scene_mesh_once(
    world_with_a_box: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    ray_tracer = world_with_a_box.ray_tracer
    builds = []
    original_to_kwargs = trimesh.triangles.to_kwargs

    def counted_to_kwargs(triangles: np.ndarray) -> dict[str, np.ndarray]:
        builds.append(len(triangles))
        return original_to_kwargs(triangles)

    monkeypatch.setattr(trimesh.triangles, "to_kwargs", counted_to_kwargs)

    for _ in range(5):
        ray_tracer.ray_test(
            origin_points=np.array([[0.0, 0.0, 2.0]]),
            target_points=np.array([[0.0, 0.0, -2.0]]),
        )

    assert len(builds) <= 1


def test_a_ray_follows_a_body_moved_after_an_earlier_ray(
    world_with_a_movable_box: World,
) -> None:
    ray_tracer = world_with_a_movable_box.ray_tracer
    box = world_with_a_movable_box.get_body_by_name(name="box")
    above_the_origin = np.array([[0.0, 0.0, 2.0]])
    below_the_origin = np.array([[0.0, 0.0, -2.0]])
    before = ray_tracer.ray_test(
        origin_points=above_the_origin, target_points=below_the_origin
    )

    box.parent_connection.origin = (
        HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=5.0, reference_frame=world_with_a_movable_box.root
        )
    )
    after = ray_tracer.ray_test(
        origin_points=above_the_origin, target_points=below_the_origin
    )

    assert before.bodies == [box]
    assert after.bodies == []


def test_each_hit_names_the_body_of_the_shape_it_hit(
    world_with_a_movable_box: World,
) -> None:
    world = world_with_a_movable_box
    first_box = world.get_body_by_name(name="box")
    second_box = body_with_boxes(name="second box", x_positions=[3.0, 6.0])
    with world.modify_world():
        world.add_connection(
            connection=FixedConnection(parent=world.root, child=second_box)
        )
    x_positions = np.array([6.0, 0.0, 3.0])
    heights = np.full(3, 2.0)

    intersections = world.ray_tracer.ray_test(
        origin_points=np.column_stack((x_positions, np.zeros(3), heights)),
        target_points=np.column_stack((x_positions, np.zeros(3), -heights)),
    )

    hit_bodies = dict(zip(intersections.ray_indices.tolist(), intersections.bodies))
    assert hit_bodies == {0: second_box, 1: first_box, 2: second_box}
