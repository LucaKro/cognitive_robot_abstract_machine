"""
The law by which a joint resists being moved: the generalized force that moves it is a
weighted sum of terms, each a function of the joint's motion, and the weights are the
parameters to estimate.
"""

from __future__ import annotations

# %% Imports
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import IntEnum

import numpy as np
from typing_extensions import Self

from semantic_digital_twin.joint_dynamics_estimation.exceptions import (
    EmptyResistanceLawError,
    NonPositiveSettingError,
)


# %% Direction of motion
class MotionDirection(IntEnum):
    """
    Which way the joint moves, with the sign of its velocity as value.
    """

    POSITIVE = 1
    """
    The position increases.
    """

    STANDSTILL = 0
    """
    The joint is too slow to tell; dry friction may then hold any force below its
    breakaway force.
    """

    NEGATIVE = -1
    """
    The position decreases.
    """


# %% Terms
@dataclass(kw_only=True)
class ResistanceTerm(ABC):
    """
    One term of a resistance law: a function of the joint's motion whose weight is a
    parameter, in units of generalized force (newton metre for a turning joint, newton
    for a sliding one) per unit of the function.
    """

    prior_mean: float = 0.0
    """
    The expected weight before any measurement.
    """

    prior_standard_deviation: float = 100.0
    """
    How far the weight may lie from :attr:`prior_mean` before any measurement; wide by
    default, so the measurements decide.
    """

    def __post_init__(self) -> None:
        """
        :raises NonPositiveSettingError: if :attr:`prior_standard_deviation` is not
            positive.
        """
        if self.prior_standard_deviation <= 0:
            raise NonPositiveSettingError(
                setting_name="prior_standard_deviation",
                value=self.prior_standard_deviation,
            )

    @property
    @abstractmethod
    def parameter_name(self) -> str:
        """
        The name of the term's weight, unique within a law.
        """


@dataclass(kw_only=True)
class PositionDerivativeTerm(ResistanceTerm, ABC):
    """
    A term proportional to the position or one of its time derivatives.
    """

    @property
    @abstractmethod
    def derivative_order(self) -> int:
        """
        How often the position is differentiated: 0, 1 or 2.
        """


@dataclass(kw_only=True)
class InertiaTerm(PositionDerivativeTerm):
    """
    The force it takes to accelerate the moving part: its weight is the inertia about
    the joint axis (kilogram square metre) or the mass along it (kilogram).
    """

    @property
    def derivative_order(self) -> int:
        return 2

    @property
    def parameter_name(self) -> str:
        return "inertia"


@dataclass(kw_only=True)
class DampingTerm(PositionDerivativeTerm):
    """
    Viscous friction, proportional to the velocity.
    """

    @property
    def derivative_order(self) -> int:
        return 1

    @property
    def parameter_name(self) -> str:
        return "damping"


@dataclass(kw_only=True)
class StiffnessTerm(PositionDerivativeTerm):
    """
    A linear spring, proportional to the position.
    """

    @property
    def derivative_order(self) -> int:
        return 0

    @property
    def parameter_name(self) -> str:
        return "stiffness"


@dataclass(kw_only=True)
class MotionFunctionTerm(ResistanceTerm, ABC):
    """
    A term that is a function of the position and the direction of motion.
    """

    @abstractmethod
    def evaluate(self, *, position: float, direction: MotionDirection) -> float:
        """
        :param position: The joint position.
        :param direction: Which way the joint moves.
        :return: The value of the function the weight multiplies.
        """


@dataclass(kw_only=True)
class DryFrictionTerm(MotionFunctionTerm):
    """
    Coulomb friction: a constant force against the direction of motion.
    """

    def evaluate(self, *, position: float, direction: MotionDirection) -> float:
        return float(direction)

    @property
    def parameter_name(self) -> str:
        return "dry_friction"


@dataclass(kw_only=True)
class ConstantForceTerm(MotionFunctionTerm):
    """
    A constant generalized force, such as gravity along an inclined sliding joint, or the
    spring's preload at position zero.
    """

    def evaluate(self, *, position: float, direction: MotionDirection) -> float:
        return 1.0

    @property
    def parameter_name(self) -> str:
        return "constant_force"


@dataclass(kw_only=True)
class GravityCosineTerm(MotionFunctionTerm):
    """
    Together with :class:`GravitySineTerm`, the torque gravity exerts on a part turning
    about a non-vertical axis, ``A cos q + B sin q``: the cosine part.
    """

    def evaluate(self, *, position: float, direction: MotionDirection) -> float:
        return float(np.cos(position))

    @property
    def parameter_name(self) -> str:
        return "gravity_cosine"


@dataclass(kw_only=True)
class GravitySineTerm(MotionFunctionTerm):
    """
    The sine part of the gravity torque, see :class:`GravityCosineTerm`.
    """

    def evaluate(self, *, position: float, direction: MotionDirection) -> float:
        return float(np.sin(position))

    @property
    def parameter_name(self) -> str:
        return "gravity_sine"


@dataclass(kw_only=True)
class LocalizedForceTerm(MotionFunctionTerm):
    """
    A force that acts only near one position, as a Gaussian bump; several of them can
    describe a latch, a detent or a soft-close mechanism.
    """

    centre: float
    """
    The position the bump is centred on.
    """

    width: float
    """
    The standard deviation of the bump, in units of position.
    """

    prior_standard_deviation: float = 10.0
    """
    How far the weight may lie from :attr:`prior_mean` before any measurement; tighter
    than for the global terms, so bumps where the joint never went stay near zero.
    """

    def __post_init__(self) -> None:
        """
        :raises NonPositiveSettingError: if :attr:`width` is not positive.
        """
        super().__post_init__()
        if self.width <= 0:
            raise NonPositiveSettingError(setting_name="width", value=self.width)

    def evaluate(self, *, position: float, direction: MotionDirection) -> float:
        offset = (position - self.centre) / self.width
        return float(np.exp(-0.5 * offset * offset))

    @property
    def parameter_name(self) -> str:
        return f"localized_force_at_{self.centre:g}"


# %% Laws
@dataclass(kw_only=True)
class ResistanceLaw:
    """
    The generalized force that moves a joint, as the sum of :attr:`terms` weighted by
    their parameters.
    """

    terms: list[ResistanceTerm]
    """
    The terms, in the order of the parameter vector.
    """

    def __post_init__(self) -> None:
        """
        :raises EmptyResistanceLawError: if :attr:`terms` is empty.
        """
        if not self.terms:
            raise EmptyResistanceLawError()

    @classmethod
    def from_localized_forces(
        cls, *, lowest_position: float, highest_position: float, count: int
    ) -> Self:
        """
        :param lowest_position: The lowest position the joint is expected to reach.
        :param highest_position: The highest position the joint is expected to reach.
        :param count: How many evenly spaced bumps cover that range; zero for none.
        :return: Inertia, damping, dry friction, a linear spring and a constant force,
            plus ``count`` localized forces spaced over the range.
        """
        centres = np.linspace(lowest_position, highest_position, count)
        width = (highest_position - lowest_position) / max(count - 1, 1)
        localized_terms: list[ResistanceTerm] = [
            LocalizedForceTerm(centre=float(centre), width=width) for centre in centres
        ]
        return cls(
            terms=[
                InertiaTerm(),
                DampingTerm(),
                DryFrictionTerm(),
                StiffnessTerm(),
                ConstantForceTerm(),
            ]
            + localized_terms
        )

    @property
    def parameter_names(self) -> list[str]:
        """
        The names of the parameters, in the order of the parameter vector.
        """
        return [term.parameter_name for term in self.terms]

    @property
    def motion_function_terms(self) -> list[MotionFunctionTerm]:
        """
        The terms that are functions of the position and the direction of motion, in
        the order they appear in :attr:`terms`.
        """
        return [term for term in self.terms if isinstance(term, MotionFunctionTerm)]

    @property
    def prior_means(self) -> np.ndarray:
        """
        The expected parameters before any measurement.
        """
        return np.array([term.prior_mean for term in self.terms])

    @property
    def prior_standard_deviations(self) -> np.ndarray:
        """
        How far each parameter may lie from its prior mean before any measurement.
        """
        return np.array([term.prior_standard_deviation for term in self.terms])
