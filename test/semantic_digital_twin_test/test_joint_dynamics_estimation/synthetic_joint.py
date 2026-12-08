"""
A joint that follows a resistance law exactly, moved along a smooth path with a
reversal, to test the estimator against known parameters.
"""

from __future__ import annotations

# %% Imports
from dataclasses import dataclass

import numpy as np

from semantic_digital_twin.joint_dynamics_estimation.resistance_law import (
    MotionDirection,
    MotionFunctionTerm,
    PositionDerivativeTerm,
    ResistanceLaw,
)


# %% Synthetic measurements
@dataclass(kw_only=True)
class SyntheticMeasurements:
    """
    Times, positions and generalized forces of a joint that follows a law exactly.
    """

    times: np.ndarray
    """
    When each measurement was taken, in seconds.
    """

    positions: np.ndarray
    """
    The joint position at each time.
    """

    generalized_forces: np.ndarray
    """
    The generalized force the law requires at each time.
    """


@dataclass(kw_only=True)
class SyntheticJoint:
    """
    Moves a joint along ``q(t) = amplitude (sin(w t) + 0.4 sin(2.3 w t))``, which
    reverses several times, faded in from rest over :attr:`fade_in_duration` as a robot's
    pull starts, and computes the generalized force from :attr:`law` and
    :attr:`parameters`.
    """

    law: ResistanceLaw
    """
    The law the joint follows.
    """

    parameters: np.ndarray
    """
    The true parameters, in the order of the law's terms.
    """

    amplitude: float = 0.4
    """
    The scale of the motion, in units of position.
    """

    angular_frequency: float = 1.5
    """
    The base angular frequency of the motion, in radians per second.
    """

    fade_in_duration: float = 1.0
    """
    How long the motion takes to fade in from rest, in seconds.
    """

    def measure(
        self,
        *,
        duration: float,
        sampling_period: float,
        force_noise: float = 0.0,
        position_noise: float = 0.0,
        seed: int = 0,
    ) -> SyntheticMeasurements:
        """
        :param duration: How long the joint is moved, in seconds.
        :param sampling_period: The time between two measurements, in seconds.
        :param force_noise: The standard deviation of the noise on the force.
        :param position_noise: The standard deviation of the noise on the position.
        :param seed: The seed of the noise.
        :return: The measurements.
        """
        random = np.random.default_rng(seed)
        times = np.arange(0.0, duration, sampling_period)
        frequency = self.angular_frequency
        phases = np.stack([frequency * times, 2.3 * frequency * times])
        weights = np.array([1.0, 0.4]) * self.amplitude
        rates = np.array([frequency, 2.3 * frequency])
        waves = weights @ np.sin(phases)
        wave_rates = (weights * rates) @ np.cos(phases)
        wave_accelerations = -(weights * rates**2) @ np.sin(phases)
        progress = np.clip(times / self.fade_in_duration, 0.0, 1.0)
        fading = progress * progress * (3.0 - 2.0 * progress)
        fading_in = progress < 1.0
        fading_rate = np.where(
            fading_in, 6.0 * progress * (1.0 - progress) / self.fade_in_duration, 0.0
        )
        fading_acceleration = np.where(
            fading_in, (6.0 - 12.0 * progress) / self.fade_in_duration**2, 0.0
        )
        positions = fading * waves
        velocities = fading_rate * waves + fading * wave_rates
        accelerations = (
            fading_acceleration * waves
            + 2.0 * fading_rate * wave_rates
            + fading * wave_accelerations
        )
        derivatives = [positions, velocities, accelerations]
        columns = [
            derivatives[term.derivative_order]
            if isinstance(term, PositionDerivativeTerm)
            else self._evaluate(term=term, positions=positions, velocities=velocities)
            for term in self.law.terms
        ]
        forces = np.stack(columns, axis=1) @ self.parameters
        return SyntheticMeasurements(
            times=times,
            positions=positions + random.normal(0.0, position_noise, len(times)),
            generalized_forces=forces + random.normal(0.0, force_noise, len(times)),
        )

    @staticmethod
    def _evaluate(
        *, term: MotionFunctionTerm, positions: np.ndarray, velocities: np.ndarray
    ) -> np.ndarray:
        """
        :return: The term's function along the motion, with the true direction.
        """
        return np.array(
            [
                term.evaluate(
                    position=position,
                    direction=MotionDirection(int(np.sign(velocity))),
                )
                for position, velocity in zip(positions, velocities)
            ]
        )
