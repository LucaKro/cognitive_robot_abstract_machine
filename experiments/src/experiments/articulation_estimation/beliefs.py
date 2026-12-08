"""
Beliefs about a joint that a semantic digital twin might hold, made without the motion
they are tested on: from the fit of another recording of the same joint, as a twin that
saw the part move before would hold it, and from the box around the moving part's mesh.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
import numpy.typing as npt
from typing_extensions import Self

from experiments.articulation_estimation.rbo_dataset import JointKind
from krrood.patterns.classproperty import classproperty
from krrood_spatial_math.spatial_types import ScrewAxis, Vector3Dimensional
from semantic_digital_twin.articulation_estimation.priors import ArticulationPrior


# %% where a belief comes from


@dataclass(kw_only=True)
class BeliefSpreads:
    """
    How far the joints of the RBO dataset lie from a source of beliefs about them, as the
    spreads of an :class:`ArticulationPrior` from that source.
    """

    direction_standard_deviation: float
    """
    The spread of the direction, in rad.
    """

    line_standard_deviation: float
    """
    The spread of a hinge's line, in m.
    """

    @classproperty
    def pitch_standard_deviation(cls) -> float:
        """
        The spread of a hinge's pitch, in m/rad: that of the fits of whole motions of the
        dataset's hinges around zero, 0.8 mm/rad, and of one recording's against
        another's, 1.0 mm/rad.
        """
        return 0.001

    @classproperty
    def rotation_rate_standard_deviation(cls) -> float:
        """
        How much a slide may turn, in rad/m, chosen on the dataset with each object held
        out from 0.02, 0.05, 0.15 and 0.5 by how well hypothesis sets predict the
        handle point.
        """
        return 0.02

    @classmethod
    def other_recording(cls, *, kind: JointKind) -> Self:
        """
        :return: The spreads of the fit of another recording of the same joint: the
            median distance between two recordings' axes, as the spread of a
            two-dimensional normal error (1.5° and 2.6 mm for hinges, 2.15° for slides).
        """
        if kind == JointKind.REVOLUTE:
            return cls(
                direction_standard_deviation=float(np.radians(1.5)),
                line_standard_deviation=0.0026,
            )
        return cls(
            direction_standard_deviation=float(np.radians(2.15)),
            line_standard_deviation=0.0026,
        )

    @classmethod
    def bounding_box(cls, *, kind: JointKind) -> Self:
        """
        :return: The spreads of the nearest edge or axis of the box around the part's
            mesh, measured the same way (3.9° and 1.75 cm for hinges, 3.6° for slides).
        """
        if kind == JointKind.REVOLUTE:
            return cls(
                direction_standard_deviation=float(np.radians(3.9)),
                line_standard_deviation=0.0175,
            )
        return cls(
            direction_standard_deviation=float(np.radians(3.6)),
            line_standard_deviation=0.0175,
        )

    def prior(self, *, screw_axis: ScrewAxis) -> ArticulationPrior:
        """
        :return: A belief in ``screw_axis`` with these spreads.
        """
        return ArticulationPrior(
            screw_axis=screw_axis,
            direction_standard_deviation=self.direction_standard_deviation,
            line_standard_deviation=self.line_standard_deviation,
            pitch_standard_deviation=self.pitch_standard_deviation,
            rotation_rate_standard_deviation=self.rotation_rate_standard_deviation,
        )


@dataclass(kw_only=True)
class PartBoundingBox:
    """
    The box around a part's mesh along the mesh's principal axes, in the parent frame,
    whose edges are the hinges and whose axes are the slides a twin that knows only the
    part's shape would consider.
    """

    centre: npt.NDArray[np.float64]
    """
    The centre of the mesh's points, shape (3,).
    """

    axes: npt.NDArray[np.float64]
    """
    The principal axes as rows, shape (3, 3).
    """

    lower: npt.NDArray[np.float64]
    """
    The box's smallest coordinates along :attr:`axes` from :attr:`centre`, shape (3,).
    """

    upper: npt.NDArray[np.float64]
    """
    Its largest coordinates, shape (3,).
    """

    @classproperty
    def equal_spread_tolerance(cls) -> float:
        """
        The relative difference below which two principal spreads count as equal, so
        that no axis between them is preferred.
        """
        return 1e-9

    @classmethod
    def from_points(cls, *, points: npt.NDArray[np.float64]) -> Self:
        """
        :param points: Points of the part's surface, shape (n, 3).
        """
        centre = points.mean(axis=0)
        axes = cls.principal_axes(offsets=points - centre)
        local = (points - centre) @ axes.T
        return cls(
            centre=centre, axes=axes, lower=local.min(axis=0), upper=local.max(axis=0)
        )

    @classmethod
    def principal_axes(
        cls, *, offsets: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        """
        :param offsets: The points' offsets from their centre, shape (n, 3).
        :return: The principal axes as rows, by decreasing spread; axes of equal spread,
            to within :attr:`equal_spread_tolerance`, are the parent frame's axes
            closest to the span they share, in the parent frame's order.
        """
        _, spreads, axes = np.linalg.svd(offsets, full_matrices=False)
        group_starts = 1 + np.flatnonzero(
            ~np.isclose(
                spreads[1:], spreads[:-1], rtol=cls.equal_spread_tolerance, atol=0.0
            )
        )
        return np.vstack(
            [
                cls.projected_parent_axes(span=group) if len(group) > 1 else group
                for group in np.split(axes, group_starts)
            ]
        )

    @classmethod
    def projected_parent_axes(
        cls, *, span: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        """
        :param span: Orthonormal rows that span a subspace of the parent frame.
        :return: As many orthonormal rows spanning the same subspace, each the parent
            axis that projects furthest into what is left of it, the first of those
            that project equally far.
        """
        basis = []
        for _ in span:
            projections = np.eye(3) @ span.T @ span
            for chosen in basis:
                projections -= np.outer(projections @ chosen, chosen)
            lengths = np.linalg.norm(projections, axis=1)
            longest = np.flatnonzero(
                lengths >= np.max(lengths) * (1.0 - cls.equal_spread_tolerance)
            )[0]
            basis.append(projections[longest] / lengths[longest])
        return np.array(basis)

    @property
    def edge_hinges(self) -> list[ScrewAxis]:
        """
        A hinge along each of the box's twelve edges.
        """
        hinges = []
        for along in range(3):
            first, second = [index for index in range(3) if index != along]
            for first_bound in (self.lower[first], self.upper[first]):
                for second_bound in (self.lower[second], self.upper[second]):
                    local = np.zeros(3)
                    local[first], local[second] = first_bound, second_bound
                    hinges.append(
                        JointBelief.hinge(
                            direction=self.axes[along],
                            point=self.centre + local @ self.axes,
                        )
                    )
        return hinges

    @property
    def axis_slides(self) -> list[ScrewAxis]:
        """
        A slide along each of the box's three axes.
        """
        return [JointBelief.slide(direction=axis) for axis in self.axes]

    @property
    def alternative_priors(self) -> list[ArticulationPrior]:
        """
        A belief in each of :attr:`edge_hinges` and :attr:`axis_slides`, with the
        :meth:`BeliefSpreads.bounding_box` spreads of its kind.
        """
        hinge_spreads = BeliefSpreads.bounding_box(kind=JointKind.REVOLUTE)
        slide_spreads = BeliefSpreads.bounding_box(kind=JointKind.PRISMATIC)
        return [
            *(hinge_spreads.prior(screw_axis=hinge) for hinge in self.edge_hinges),
            *(slide_spreads.prior(screw_axis=slide) for slide in self.axis_slides),
        ]


# %% beliefs


class BeliefCondition(StrEnum):
    """
    How a belief relates to the joint it is about.
    """

    OTHER_RECORDING = "other_recording"
    """
    The axis of the fit of another recording of the same joint.
    """

    OFF = "off"
    """
    That axis turned and, for a hinge, moved, held with the same spreads: a belief as
    confident as one from another recording, but wrong.
    """

    WRONG_KIND = "wrong_kind"
    """
    The edge hinge of the part's box, for a slide, or the axis slide, for a hinge, that
    starts the handle point moving most nearly as the other recording's axis does.
    """


@dataclass(kw_only=True)
class JointBelief:
    """
    A belief about a joint, made without its own motion.
    """

    condition: BeliefCondition
    """
    How it relates to the joint.
    """

    prior: ArticulationPrior
    """
    The belief.
    """

    @classmethod
    def from_other_recording(
        cls,
        *,
        condition: BeliefCondition,
        kind: JointKind,
        screw_axis_entries: npt.NDArray[np.float64],
        handle_point: npt.NDArray[np.float64],
        bounding_box: PartBoundingBox,
        off_angle: float,
        off_distance: float,
        random_numbers: np.random.Generator,
    ) -> Self:
        """
        :param kind: The kind of the joint.
        :param screw_axis_entries: The screw axis of the fit of another recording of it.
        :param handle_point: The handle point that axis gives, at the first observation,
            in the parent frame.
        :param bounding_box: The box around the moving part's mesh, in the parent frame.
        :param off_angle: How far an :attr:`BeliefCondition.OFF` belief is turned, in rad.
        :param off_distance: How far its hinge is moved, in m.
        :param random_numbers: Where an off belief turns and moves.
        :return: The belief of ``condition``.
        """
        rotation, translation = screw_axis_entries[:3], screw_axis_entries[3:]
        velocity = translation + np.cross(rotation, handle_point)
        motion_direction = velocity / np.linalg.norm(velocity)
        spreads = BeliefSpreads.other_recording(kind=kind)
        if condition == BeliefCondition.WRONG_KIND:
            if kind == JointKind.REVOLUTE:
                candidates = bounding_box.axis_slides
            else:
                candidates = bounding_box.edge_hinges
            screw_axis = max(
                candidates,
                key=lambda candidate: cls.alignment(
                    screw_axis=candidate,
                    handle_point=handle_point,
                    motion_direction=motion_direction,
                ),
            )
            other_kind = (
                JointKind.PRISMATIC
                if kind == JointKind.REVOLUTE
                else JointKind.REVOLUTE
            )
            return cls(
                condition=condition,
                prior=BeliefSpreads.other_recording(kind=other_kind).prior(
                    screw_axis=screw_axis
                ),
            )
        if kind == JointKind.PRISMATIC:
            direction = motion_direction
            if condition == BeliefCondition.OFF:
                direction = cls.turned(
                    direction=direction, angle=off_angle, random_numbers=random_numbers
                )
            return cls(
                condition=condition,
                prior=spreads.prior(screw_axis=cls.slide(direction=direction)),
            )
        direction = rotation / np.linalg.norm(rotation)
        point = np.cross(rotation, translation) / (rotation @ rotation)
        if condition == BeliefCondition.OFF:
            direction = cls.turned(
                direction=direction, angle=off_angle, random_numbers=random_numbers
            )
            point = point + off_distance * cls.perpendicular_unit(
                direction=direction, random_numbers=random_numbers
            )
        return cls(
            condition=condition,
            prior=spreads.prior(screw_axis=cls.hinge(direction=direction, point=point)),
        )

    @property
    def vague(self) -> ArticulationPrior:
        """
        The same belief held with :attr:`cautious_spreads`, as an alternative the twin
        does not favor.
        """
        direction_spread, line_spread = self.cautious_spreads
        return ArticulationPrior(
            screw_axis=self.prior.screw_axis,
            direction_standard_deviation=direction_spread,
            line_standard_deviation=line_spread,
        )

    @classproperty
    def alternative_conditions(cls) -> dict[BeliefCondition, BeliefCondition]:
        """
        For the condition of a favored belief, that of the alternative of the other kind
        that competes with it.
        """
        return {
            BeliefCondition.RIGHT: BeliefCondition.WRONG_KIND,
            BeliefCondition.OFF: BeliefCondition.WRONG_KIND,
            BeliefCondition.WRONG_KIND: BeliefCondition.RIGHT,
        }

    @classmethod
    def alignment(
        cls,
        *,
        screw_axis: ScrewAxis,
        handle_point: npt.NDArray[np.float64],
        motion_direction: npt.NDArray[np.float64],
    ) -> float:
        """
        :return: How nearly ``screw_axis`` starts the handle point moving along the unit
            ``motion_direction``, the absolute cosine between the two, or zero if it
            does not move it.
        """
        entries = np.asarray(screw_axis.to_np(), dtype=np.float64).ravel()[:6]
        velocity = entries[3:] + np.cross(entries[:3], handle_point)
        speed = np.linalg.norm(velocity)
        if speed == 0.0:
            return 0.0
        return float(abs(velocity @ motion_direction) / speed)

    @classmethod
    def hinge(
        cls, *, direction: npt.NDArray[np.float64], point: npt.NDArray[np.float64]
    ) -> ScrewAxis:
        """
        :return: The screw axis of a turn about the line through ``point`` along
            ``direction``, which need not be of unit length.
        """
        unit = direction / np.linalg.norm(direction)
        return ScrewAxis(
            rotation_per_unit_position=Vector3Dimensional(*unit),
            translation_per_unit_position=Vector3Dimensional(*np.cross(point, unit)),
        )

    @classmethod
    def slide(cls, *, direction: npt.NDArray[np.float64]) -> ScrewAxis:
        """
        :return: The screw axis of a slide along ``direction``, which need not be of
            unit length.
        """
        return ScrewAxis(
            translation_per_unit_position=Vector3Dimensional(
                *(direction / np.linalg.norm(direction))
            )
        )

    @classmethod
    def perpendicular_unit(
        cls, *, direction: npt.NDArray[np.float64], random_numbers: np.random.Generator
    ) -> npt.NDArray[np.float64]:
        """
        :return: A unit vector perpendicular to the unit ``direction``, at a random
            angle about it.
        """
        helper = np.eye(3)[np.argmin(np.abs(direction))]
        first = np.cross(direction, helper)
        first /= np.linalg.norm(first)
        second = np.cross(direction, first)
        angle = random_numbers.uniform(0.0, 2 * np.pi)
        return np.cos(angle) * first + np.sin(angle) * second

    @classmethod
    def turned(
        cls,
        *,
        direction: npt.NDArray[np.float64],
        angle: float,
        random_numbers: np.random.Generator,
    ) -> npt.NDArray[np.float64]:
        """
        :return: The unit ``direction`` turned by ``angle`` towards a random
            perpendicular direction.
        """
        across = cls.perpendicular_unit(
            direction=direction, random_numbers=random_numbers
        )
        return np.cos(angle) * direction + np.sin(angle) * across
