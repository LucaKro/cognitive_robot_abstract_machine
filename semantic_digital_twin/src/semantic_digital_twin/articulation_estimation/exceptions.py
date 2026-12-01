"""
Errors in estimating articulations from observed poses.
"""

from __future__ import annotations

# %% Imports
from dataclasses import dataclass

from semantic_digital_twin.exceptions import UsageError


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
