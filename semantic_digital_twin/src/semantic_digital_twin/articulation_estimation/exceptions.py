"""
Errors in estimating articulations from observed poses.
"""

from __future__ import annotations

# %% Imports
from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING

from semantic_digital_twin.exceptions import UsageError

if TYPE_CHECKING:
    from semantic_digital_twin.articulation_estimation.priors import (
        ArticulationPrior,
    )


# %% Observations
@dataclass(kw_only=True)
class TooFewObservationsError(UsageError):
    """
    Raised when fewer poses are observed than it takes to see how a child moves.
    """

    observation_count: int
    """
    The number of poses observed.
    """

    required_observation_count: int
    """
    The fewest poses an estimate needs.
    """

    def error_message(self) -> str:
        return (
            f"{self.observation_count} pose(s) were observed, but estimating how a "
            f"child moves needs at least {self.required_observation_count}."
        )

    def suggest_correction(self) -> str:
        return f"observe the child in at least {self.required_observation_count} poses."


@dataclass(kw_only=True)
class NotHomogeneousTransformationError(UsageError):
    """
    Raised when an observed pose is not a homogeneous transformation matrix: its last
    row is not [0, 0, 0, 1].
    """

    observation_indices: list[int]
    """
    The indices of the observed poses whose last row is not [0, 0, 0, 1].
    """

    def error_message(self) -> str:
        return (
            f"The observed pose(s) at {self.observation_indices} have a last row other "
            f"than [0, 0, 0, 1], so they are not homogeneous transformation matrices."
        )

    def suggest_correction(self) -> str:
        return "pass each pose as a homogeneous transformation matrix."


@dataclass(kw_only=True)
class InvalidStandardDeviationError(UsageError):
    """
    Raised when observation noise is given a standard deviation that is negative or not
    a number, a position standard deviation that is infinite, a number of orientation
    standard deviations other than three, or exactly two infinite orientation standard
    deviations.
    """

    standard_deviations: list[float]
    """
    The standard deviations given.
    """

    def error_message(self) -> str:
        return (
            f"The standard deviation(s) {self.standard_deviations} are invalid: each "
            f"must be zero or positive, a position's finite, and an orientation's one "
            f"per axis of the child's frame, of which none, one or all three may be "
            f"infinite, but not exactly two."
        )

    def suggest_correction(self) -> str:
        return (
            "give a finite position standard deviation and three orientation standard "
            "deviations, infinite for an axis whose orientation is not observed; with "
            "two axes unobserved, leave all three unobserved."
        )


# %% Deflection of a grasp
@dataclass(kw_only=True)
class InvalidComplianceError(UsageError):
    """
    Raised when a grasp's compliance is not a spring a grasp can be: a translational
    stiffness that is not positive, a negative rotational stiffness or play, other than
    three rotational stiffnesses, or two free axes.
    """

    translational_stiffness: float
    """
    The translational stiffness given, in N/m.
    """

    rotational_stiffnesses: list[float]
    """
    The rotational stiffnesses given, in Nm/rad.
    """

    play: float
    """
    The play given, in meters.
    """

    def error_message(self) -> str:
        return (
            f"A grasp with translational stiffness {self.translational_stiffness}, "
            f"rotational stiffnesses {self.rotational_stiffnesses} and play "
            f"{self.play} is invalid."
        )

    def suggest_correction(self) -> str:
        return (
            "give a positive translational stiffness, three non-negative rotational "
            "stiffnesses of which at most one or all three are zero, and a "
            "non-negative play."
        )


@dataclass(kw_only=True)
class InvalidNeighborCountError(UsageError):
    """
    Raised when the wrench that corrects an observation is to be averaged over a
    negative number of estimates on each side of it.
    """

    neighbor_count: int
    """
    The number of estimates on each side given.
    """

    def error_message(self) -> str:
        return (
            f"{self.neighbor_count} estimate(s) on each side of an observation cannot "
            f"be averaged."
        )

    def suggest_correction(self) -> str:
        return "give zero or more estimates on each side of an observation."


@dataclass(kw_only=True)
class MismatchedWrenchCountError(UsageError):
    """
    Raised when the wrenches estimated at a grasp do not come one per observed pose.
    """

    pose_count: int
    """
    The number of poses observed.
    """

    force_count: int
    """
    The number of forces given.
    """

    torque_count: int
    """
    The number of torques given.
    """

    def error_message(self) -> str:
        return (
            f"{self.pose_count} pose(s) were observed with {self.force_count} force(s) "
            f"and {self.torque_count} torque(s)."
        )

    def suggest_correction(self) -> str:
        return "estimate one force and one torque at each observed pose."


# %% Uncertainty
@dataclass(kw_only=True)
class TooFewObservationsForUncertaintyError(UsageError):
    """
    Raised when a fit's uncertainty is asked for with no more observations than the fit
    has observable numbers it shares between them, so that the spread of the
    observations cannot show the spread of those numbers.
    """

    observation_count: int
    """
    The number of poses observed.
    """

    observable_parameter_count: int
    """
    The number of shared numbers that change a prediction.
    """

    def error_message(self) -> str:
        return (
            f"{self.observation_count} pose(s) were observed, but the uncertainty of "
            f"{self.observable_parameter_count} shared numbers needs more than that."
        )

    def suggest_correction(self) -> str:
        return f"observe the child in at least {self.observable_parameter_count + 1} poses."


# %% Hypotheses
@dataclass(kw_only=True)
class NoHypothesesError(UsageError):
    """
    Raised when competing hypotheses about a motion are made from no hypothesis at all,
    so that none can be the most likely.
    """

    def error_message(self) -> str:
        return "Competing hypotheses about a motion were made from no hypothesis."

    def suggest_correction(self) -> str:
        return "pass at least one hypothesis, such as one per kind of connection."


@dataclass(kw_only=True)
class UnfittedHypothesisError(UsageError):
    """
    Raised when the fit of a hypothesis about a motion is asked for before it was fitted
    to any observations.
    """

    prior: ArticulationPrior
    """
    The belief of the hypothesis.
    """

    def error_message(self) -> str:
        return (
            f"The hypothesis with the belief {self.prior} has not been fitted to any "
            f"observations yet."
        )

    def suggest_correction(self) -> str:
        return (
            "update the hypothesis with the observed poses before asking for its fit."
        )
