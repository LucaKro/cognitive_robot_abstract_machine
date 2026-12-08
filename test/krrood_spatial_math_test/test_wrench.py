"""
Tests of :class:`krrood_spatial_math.spatial_types.Wrench`: the force it exerts along a
screw axis, and how it is re-expressed in another frame.
"""

from __future__ import annotations

# %% Imports
import json

import numpy as np
import pytest

from krrood.adapters.json_serializer import from_json, to_json
from krrood_spatial_math.exceptions import ReferenceFrameMismatchError
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    ScrewAxis,
    Vector3Dimensional,
    Wrench,
)

from .dataset.frames import KnownFrames, NamedFrame


# %% Helpers
def as_float(value: object) -> float:
    """
    :return: A constant scalar expression as a float.
    """
    return float(np.ravel(value.to_np())[0])


@pytest.fixture
def tilted_transformation() -> HomogeneousTransformationMatrix3Dimensional:
    """
    A transformation that both rotates about no particular axis and translates.
    """
    return HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
        x=1.0, y=0.2, z=-0.3, roll=0.3, pitch=-0.2, yaw=0.9
    )


# %% Generalized force along a screw axis
def test_force_at_a_lever_arm_exerts_its_moment_about_a_hinge() -> None:
    """
    A force of 1 N along y at 0.5 m along x turns a hinge along z with 0.5 N m.
    """
    lever_arm = Vector3Dimensional(0.5, 0.0, 0.0)
    force = Vector3Dimensional(0.0, 1.0, 0.0)
    wrench = Wrench(torque=lever_arm.cross(other=force), force=force)
    hinge = ScrewAxis(rotation_per_unit_position=Vector3Dimensional(0.0, 0.0, 1.0))

    assert as_float(wrench.generalized_force(screw_axis=hinge)) == pytest.approx(
        as_float(lever_arm.cross(other=force).z)
    )


def test_force_along_a_slide_is_its_component_along_the_slide() -> None:
    force = Vector3Dimensional(2.0, -1.0, 0.5)
    slide = ScrewAxis(translation_per_unit_position=Vector3Dimensional(1.0, 0.0, 0.0))

    assert as_float(Wrench(force=force).generalized_force(screw_axis=slide)) == (
        pytest.approx(as_float(force.x))
    )


def test_generalized_force_does_not_depend_on_the_frame(
    tilted_transformation: HomogeneousTransformationMatrix3Dimensional,
) -> None:
    """
    The power a wrench delivers along a screw axis is the same in every frame.
    """
    wrench = Wrench(
        torque=Vector3Dimensional(0.1, -0.4, 0.3),
        force=Vector3Dimensional(1.0, 2.0, -0.5),
    )
    screw_axis = ScrewAxis(
        rotation_per_unit_position=Vector3Dimensional(0.0, 0.6, 0.8),
        translation_per_unit_position=Vector3Dimensional(0.2, 0.1, -0.3),
    )

    original = as_float(wrench.generalized_force(screw_axis=screw_axis))
    moved = as_float(
        (tilted_transformation @ wrench).generalized_force(
            screw_axis=tilted_transformation @ screw_axis
        )
    )

    assert moved == pytest.approx(original)


def test_generalized_force_needs_one_frame(
    table_frame: NamedFrame, camera_frame: NamedFrame
) -> None:
    wrench = Wrench(
        force=Vector3Dimensional(1.0, 0.0, 0.0), reference_frame=table_frame
    )
    screw_axis = ScrewAxis(
        translation_per_unit_position=Vector3Dimensional(1.0, 0.0, 0.0),
        reference_frame=camera_frame,
    )

    with pytest.raises(ReferenceFrameMismatchError):
        wrench.generalized_force(screw_axis=screw_axis)


# %% Changing the frame
def test_force_moved_off_the_origin_gains_its_moment() -> None:
    """
    A force given at a frame whose origin lies at p has the moment p × f about the
    origin of the frame it is moved into.
    """
    force = Vector3Dimensional(0.0, 1.0, 0.0)
    position = Vector3Dimensional(0.5, 0.0, 0.0)
    translation = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(x=0.5)

    moved = translation @ Wrench(force=force)

    np.testing.assert_allclose(
        moved.torque.to_np()[:3], position.cross(other=force).to_np()[:3], atol=1e-12
    )
    np.testing.assert_allclose(moved.force.to_np()[:3], force.to_np()[:3])


def test_moved_pair_takes_the_transformation_frame(
    table_frame: NamedFrame, camera_frame: NamedFrame
) -> None:
    transformation = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
        x=1.0, reference_frame=table_frame, child_frame=camera_frame
    )
    wrench = Wrench(
        force=Vector3Dimensional(1.0, 0.0, 0.0), reference_frame=camera_frame
    )

    assert (transformation @ wrench).reference_frame is table_frame


# %% Serialization
def test_wrench_survives_a_json_round_trip(table_frame: NamedFrame) -> None:
    wrench = Wrench(
        torque=Vector3Dimensional(0.1, 0.2, 0.3),
        force=Vector3Dimensional(1.0, -2.0, 0.5),
        reference_frame=table_frame,
    )
    known_frames = KnownFrames()
    known_frames.add(key=table_frame.id, tracked_object=table_frame)

    copy = from_json(
        json.loads(json.dumps(to_json(wrench))), **known_frames.create_kwargs()
    )

    assert copy.reference_frame is table_frame
    np.testing.assert_allclose(copy.to_np(), wrench.to_np())
