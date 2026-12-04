"""
Beliefs about a joint, faked from the fit of its whole recorded motion, as a semantic
digital twin might hold them: right, somewhat off, or of the wrong kind. They test how
much a prior helps a fit of the first part of a motion, and how much a wrong one harms.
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


# %% beliefs


class BeliefCondition(StrEnum):
    """
    How a faked belief relates to the joint.
    """

    RIGHT = "right"
    """
    The axis of the fit of the whole motion.
    """

    OFF = "off"
    """
    That axis turned by :attr:`FakedBelief.off_angle` and, for a hinge, moved by
    :attr:`FakedBelief.off_distance`.
    """

    WRONG_KIND = "wrong_kind"
    """
    A slide for a hinge, along the handle's first direction of motion, and a hinge for a
    slide that starts the handle moving the same way.
    """


@dataclass(kw_only=True)
class FakedBelief:
    """
    A belief about a joint, made from the fit of its whole motion.
    """

    condition: BeliefCondition
    """
    How it relates to the joint.
    """

    prior: ArticulationPrior
    """
    The belief.
    """

    @classproperty
    def off_angle(cls) -> float:
        """
        How far an :attr:`BeliefCondition.OFF` belief's direction is turned, in rad.
        """
        return float(np.radians(10.0))

    @classproperty
    def off_distance(cls) -> float:
        """
        How far an :attr:`BeliefCondition.OFF` hinge's line is moved, in m.
        """
        return 0.1

    @classproperty
    def wrong_hinge_radius(cls) -> float:
        """
        How far from the handle the hinge of a :attr:`BeliefCondition.WRONG_KIND`
        belief about a slide lies, in m.
        """
        return 0.3

    @classproperty
    def confident_spreads(cls) -> tuple[float, float]:
        """
        The direction spread in rad and line spread in m of a right or wrong belief.
        """
        return float(np.radians(5.0)), 0.05

    @classproperty
    def cautious_spreads(cls) -> tuple[float, float]:
        """
        The same for a belief that is off.
        """
        return float(np.radians(10.0)), 0.1

    @classmethod
    def from_screw_axis(
        cls,
        *,
        condition: BeliefCondition,
        kind: JointKind,
        screw_axis_entries: npt.NDArray[np.float64],
        handle_point: npt.NDArray[np.float64],
        random_numbers: np.random.Generator,
    ) -> Self:
        """
        :param kind: The kind of the joint.
        :param screw_axis_entries: The screw axis of the fit of the whole motion.
        :param handle_point: The handle at the first observation, in the parent frame.
        :param random_numbers: Where an off belief turns and moves.
        :return: The belief of ``condition``.
        """
        rotation, translation = screw_axis_entries[:3], screw_axis_entries[3:]
        velocity = translation + np.cross(rotation, handle_point)
        motion_direction = velocity / np.linalg.norm(velocity)
        direction_spread, line_spread = (
            cls.cautious_spreads
            if condition == BeliefCondition.OFF
            else cls.confident_spreads
        )
        if kind == JointKind.REVOLUTE:
            direction = rotation / np.linalg.norm(rotation)
            point = np.cross(rotation, translation) / (rotation @ rotation)
            if condition == BeliefCondition.WRONG_KIND:
                screw_axis = cls.slide(direction=motion_direction)
            elif condition == BeliefCondition.OFF:
                turned = cls.turned(direction=direction, random_numbers=random_numbers)
                across = cls.perpendicular_unit(
                    direction=turned, random_numbers=random_numbers
                )
                screw_axis = cls.hinge(
                    direction=turned, point=point + cls.off_distance * across
                )
            else:
                screw_axis = cls.hinge(direction=direction, point=point)
        elif condition == BeliefCondition.WRONG_KIND:
            across = cls.perpendicular_unit(
                direction=motion_direction, random_numbers=random_numbers
            )
            screw_axis = cls.hinge(
                direction=across,
                point=handle_point
                - cls.wrong_hinge_radius * np.cross(across, motion_direction),
            )
        elif condition == BeliefCondition.OFF:
            screw_axis = cls.slide(
                direction=cls.turned(
                    direction=motion_direction, random_numbers=random_numbers
                )
            )
        else:
            screw_axis = cls.slide(direction=motion_direction)
        return cls(
            condition=condition,
            prior=ArticulationPrior(
                screw_axis=screw_axis,
                direction_standard_deviation=direction_spread,
                line_standard_deviation=line_spread,
            ),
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
    def hinge(
        cls, *, direction: npt.NDArray[np.float64], point: npt.NDArray[np.float64]
    ) -> ScrewAxis:
        """
        :return: The screw axis of a turn about the line through ``point`` along the
            unit ``direction``.
        """
        return ScrewAxis(
            rotation_per_unit_position=Vector3Dimensional(*direction),
            translation_per_unit_position=Vector3Dimensional(
                *np.cross(point, direction)
            ),
        )

    @classmethod
    def slide(cls, *, direction: npt.NDArray[np.float64]) -> ScrewAxis:
        """
        :return: The screw axis of a slide along the unit ``direction``.
        """
        return ScrewAxis(translation_per_unit_position=Vector3Dimensional(*direction))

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
        cls, *, direction: npt.NDArray[np.float64], random_numbers: np.random.Generator
    ) -> npt.NDArray[np.float64]:
        """
        :return: The unit ``direction`` turned by :attr:`off_angle` towards a random
            perpendicular direction.
        """
        across = cls.perpendicular_unit(
            direction=direction, random_numbers=random_numbers
        )
        return np.cos(cls.off_angle) * direction + np.sin(cls.off_angle) * across
