"""
The combined mesh of a shape collection whose shapes change.
"""

from __future__ import annotations

import shutil
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import trimesh
from PIL import Image

from krrood.adapters.json_serializer import from_json, to_json
from krrood_image.color import Color, NamedColor
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from semantic_digital_twin.adapters.world_entity_kwargs_tracker import (
    WorldEntityWithIDKwargsTracker,
)
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.exceptions import MissingWorldModificationContextError
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.geometry import (
    Box,
    Cylinder,
    Mesh,
    Scale,
    Shape,
    Sphere,
)
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body


# %% the combined mesh covers the shapes the collection holds now


def test_combined_mesh_covers_a_shape_appended_after_it_was_read() -> None:
    unit_box = Box(scale=Scale(x=1.0, y=1.0, z=1.0))
    shapes = ShapeCollection(shapes=[unit_box])
    shapes.combined_mesh

    shifted_box = Box(
        origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(x=2.0),
        scale=Scale(x=1.0, y=1.0, z=1.0),
    )
    shapes.append(shape=shifted_box)

    assert shapes.combined_mesh.bounds[1][0] == shifted_box.origin.to_np()[0, 3] + (
        shifted_box.scale.x / 2
    )


def test_combined_mesh_leaves_out_a_shape_removed_after_it_was_read() -> None:
    kept_box = Box(scale=Scale(x=1.0, y=1.0, z=1.0))
    removed_box = Box(scale=Scale(x=3.0, y=3.0, z=3.0))
    shapes = ShapeCollection(shapes=[kept_box, removed_box])
    shapes.combined_mesh

    shapes.shapes.remove(removed_box)

    assert shapes.combined_mesh.extents.tolist() == kept_box.scale.to_np().tolist()


def test_combined_mesh_follows_a_shape_whose_origin_was_replaced() -> None:
    box = Box(scale=Scale(x=1.0, y=1.0, z=1.0))
    shapes = ShapeCollection(shapes=[box])
    shapes.combined_mesh

    box.origin = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(x=2.0)

    assert np.allclose(shapes.combined_mesh.bounds.mean(axis=0), [2.0, 0.0, 0.0])


def test_combined_mesh_follows_a_shape_whose_origin_was_changed_in_place() -> None:
    box = Box(scale=Scale(x=1.0, y=1.0, z=1.0))
    shapes = ShapeCollection(shapes=[box])
    shapes.combined_mesh

    box.origin[0, 3] = 2.0

    assert np.allclose(shapes.combined_mesh.bounds.mean(axis=0), [2.0, 0.0, 0.0])


def test_combined_mesh_follows_a_box_scaled_in_place() -> None:
    box = Box(scale=Scale(x=1.0, y=1.0, z=1.0))
    shapes = ShapeCollection(shapes=[box])
    shapes.combined_mesh

    box.scale.x = 4.0

    assert shapes.combined_mesh.extents.tolist() == box.scale.to_np().tolist()


@pytest.mark.parametrize("shape_type", [Box, Cylinder, Sphere])
def test_combined_mesh_takes_the_colour_its_shapes_are_dyed_in(
    shape_type: type[Shape],
) -> None:
    shape = shape_type()
    shapes = ShapeCollection(shapes=[shape])
    shapes.combined_mesh

    shapes.dye_shapes(color=Color.from_red_green_blue(red=1.0, green=0.0, blue=0.0))

    assert np.array_equal(
        shapes.combined_mesh.visual.vertex_colors, shape.mesh.visual.vertex_colors
    )


# %% dyeing a loaded mesh


@pytest.fixture
def plain_mesh() -> Mesh:
    """
    A mesh loaded from a file that gives it no colour.
    """
    return Mesh.from_trimesh(mesh=trimesh.creation.box())


@pytest.fixture
def textured_mesh(tmp_path: Path) -> Mesh:
    """
    A mesh loaded from a file that paints it with a green texture.
    """
    texture_file = tmp_path / "green.png"
    Image.new("RGB", (2, 2), (0, 255, 0)).save(texture_file)
    box = trimesh.creation.box()
    return Mesh.from_trimesh(
        mesh=box,
        uv=np.zeros((box.faces.size, 2)),
        texture_file_path=str(texture_file),
    )


@pytest.mark.parametrize("mesh_fixture", ["plain_mesh", "textured_mesh"])
@pytest.mark.parametrize("is_loaded_before", [True, False])
@pytest.mark.parametrize("color", [NamedColor.RED.color, NamedColor.WHITE.color])
def test_dyed_mesh_shows_only_the_colour_it_is_dyed_in(
    mesh_fixture: str,
    is_loaded_before: bool,
    color: Color,
    request: pytest.FixtureRequest,
) -> None:
    shape = request.getfixturevalue(mesh_fixture)
    shapes = ShapeCollection(shapes=[shape])
    if is_loaded_before:
        shapes.combined_mesh

    shapes.dye_shapes(color=color)

    expected = trimesh.visual.color.to_rgba(color.to_red_green_blue_opacity())
    for mesh in (shape.mesh, shapes.combined_mesh):
        assert np.array_equal(np.unique(mesh.visual.vertex_colors, axis=0), [expected])


def test_mesh_read_before_dyeing_keeps_its_colour(plain_mesh: Mesh) -> None:
    mesh_before = plain_mesh.mesh
    colors_before = mesh_before.visual.vertex_colors.copy()

    ShapeCollection(shapes=[plain_mesh]).dye_shapes(color=NamedColor.RED.color)

    assert np.array_equal(mesh_before.visual.vertex_colors, colors_before)


# %% dyeing a body of a world


@pytest.fixture
def installed_textured_mesh(textured_mesh: Mesh, installed_mesh_file: Path) -> Mesh:
    """
    A textured mesh whose file lies in an installed package, so its JSON only names it.
    """
    file = installed_mesh_file.parent / textured_mesh.local_file.name
    shutil.copy(textured_mesh.local_file, file)
    return Mesh(filename=str(file))


@pytest.fixture(params=["plain_mesh", "textured_mesh", "installed_textured_mesh"])
def body_in_world(request: pytest.FixtureRequest) -> Body:
    """
    The only body of a world, which looks like a mesh and collides as a box.
    """
    body = Body(
        name=PrefixedName(name="body"),
        visual=ShapeCollection(shapes=[request.getfixturevalue(request.param)]),
        collision=ShapeCollection(shapes=[Box()]),
    )
    world = World()
    with world.modify_world():
        world.add_body(body=body)
    return body


def shown_colors(shapes: ShapeCollection) -> list[list[int]]:
    """
    :return: Every colour the shapes show, once.
    """
    return np.unique(shapes.combined_mesh.visual.vertex_colors, axis=0).tolist()


def colors_of_a_dyed_mesh(color: Color) -> list[list[int]]:
    """
    :return: What :func:`shown_colors` gives for shapes dyed in ``color``.
    """
    return [trimesh.visual.color.to_rgba(color.to_red_green_blue_opacity()).tolist()]


@pytest.mark.parametrize("color", [NamedColor.RED.color, NamedColor.WHITE.color])
def test_dyed_body_looks_the_same_in_a_world_that_receives_the_change(
    body_in_world: Body, color: Color
) -> None:
    world = body_in_world._world
    receiving_world = deepcopy(world)
    with world.modify_world():
        body_in_world.dye_visual(color=color)
        body_in_world.dye_collision(color=color)
    block = world.modification_history[-1]

    kwargs = WorldEntityWithIDKwargsTracker.from_world(
        world=receiving_world
    ).create_kwargs()
    with receiving_world.modify_world():
        from_json(to_json(block), **kwargs).apply(world=receiving_world)

    received_body = receiving_world.get_body_by_name(name=body_in_world.name)
    assert shown_colors(received_body.visual) == colors_of_a_dyed_mesh(color)
    assert shown_colors(received_body.collision) == colors_of_a_dyed_mesh(color)


def test_dyeing_how_a_body_looks_leaves_its_collision_shapes_alone(
    body_in_world: Body,
) -> None:
    colors_before = shown_colors(body_in_world.collision)

    with body_in_world._world.modify_world():
        body_in_world.dye_visual(color=NamedColor.RED.color)

    assert shown_colors(body_in_world.visual) == colors_of_a_dyed_mesh(
        NamedColor.RED.color
    )
    assert shown_colors(body_in_world.collision) == colors_before


def test_dyeing_a_body_outside_a_modification_block_fails(body_in_world: Body) -> None:
    with pytest.raises(MissingWorldModificationContextError):
        body_in_world.dye_visual(color=NamedColor.RED.color)


# %% the combined mesh is reused while the shapes stay as they are


def test_combined_mesh_of_unchanged_shapes_is_the_same_object() -> None:
    shapes = ShapeCollection(shapes=[Box(), Sphere()])

    assert shapes.combined_mesh is shapes.combined_mesh
