"""
Observations of a grasped handle through a compliant grasp: the gripper's poses from the
robot's kinematics, with the deflection the estimated wrench at the grasp implies taken
out, and the errors that leaves.
"""

from __future__ import annotations

# %% Imports
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy.spatial.transform import Rotation
from typing_extensions import Self

from semantic_digital_twin.articulation_estimation.exceptions import (
    InvalidComplianceError,
    InvalidNeighborCountError,
    MismatchedWrenchCountError,
    TooFewObservationsError,
)
from semantic_digital_twin.articulation_estimation.observations import (
    ObservationNoise,
    PoseObservations,
)
from semantic_digital_twin.articulation_estimation.uncertainty import (
    KnownErrorCorrelation,
)


# %% The grasp and the wrench
@dataclass(kw_only=True)
class GraspCompliance:
    """
    How far a grasp gives under a wrench: linear springs between the gripper and the
    handle, those against turning along the gripper's axes, where its fingers give, and
    those against a force behind a dead band, the play, taken up along the force.
    """

    translational_stiffness: float
    """
    The force per displacement of the handle relative to the gripper, in N/m.
    """

    rotational_stiffnesses: npt.NDArray[np.float64]
    """
    The torque per rotation of the handle relative to the gripper about each axis of the
    gripper's frame, in Nm/rad, shape (3,); zero about an axis the grasp turns freely
    about.
    """

    play: float = 0.0
    """
    How far the gripper moves relative to the handle, in any direction, before the
    spring holds any force, in meters.
    """

    def __post_init__(self) -> None:
        """
        :raises InvalidComplianceError: if the translational stiffness is not positive,
            a rotational stiffness or the play is negative, there are not three
            rotational stiffnesses, or exactly two are zero.
        """
        self.rotational_stiffnesses = np.array(
            self.rotational_stiffnesses, dtype=float
        ).ravel()
        if (
            not self.translational_stiffness > 0.0
            or len(self.rotational_stiffnesses) != 3
            or not np.all(self.rotational_stiffnesses >= 0.0)
            or not self.play >= 0.0
            or np.sum(self.rotational_stiffnesses == 0.0) == 2
        ):
            raise InvalidComplianceError(
                translational_stiffness=self.translational_stiffness,
                rotational_stiffnesses=self.rotational_stiffnesses.tolist(),
                play=self.play,
            )

    def predict_gripper_offsets(
        self, *, forces: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        """
        :param forces: Forces on the handle in N, shape (n, 3).
        :return: How far the gripper lies from the handle under each force, in meters,
            shape (n, 3): the spring's deflection and the play, both along the force;
            nothing under no force.
        """
        magnitudes = np.linalg.norm(forces, axis=1, keepdims=True)
        directions = np.divide(
            forces, magnitudes, out=np.zeros_like(forces), where=magnitudes > 0.0
        )
        return forces / self.translational_stiffness + self.play * directions

    @property
    def stiff_axes(self) -> npt.NDArray[np.bool_]:
        """
        Whether the grasp resists a rotation about each axis of the gripper's frame.
        """
        return self.rotational_stiffnesses > 0.0


@dataclass(kw_only=True)
class WrenchesOnHandle:
    """
    The wrench the gripper exerts on the handle, estimated at each observation, in the
    parent frame: the force pulls the handle towards where the gripper holds it.

    .. warning:: A robot's effort estimate gives the opposite, the external wrench the
        handle exerts on the gripper; build from it with :meth:`from_wrenches_on_gripper`.
    """

    forces: npt.NDArray[np.float64]
    """
    The forces on the handle in N, shape (n, 3).
    """

    torques: npt.NDArray[np.float64]
    """
    The torques on the handle about the origin of the gripper's frame in Nm, shape (n,
    3).
    """

    @classmethod
    def from_wrenches_on_gripper(
        cls, *, forces: npt.NDArray[np.float64], torques: npt.NDArray[np.float64]
    ) -> Self:
        """
        :param forces: The forces the handle exerts on the gripper in N, shape (n, 3),
            in the parent frame.
        :param torques: The torques the handle exerts on the gripper about the origin of
            its frame in Nm, shape (n, 3), in the parent frame.
        :return: The wrenches on the handle, equal and opposite.
        """
        return cls(forces=-np.asarray(forces), torques=-np.asarray(torques))


@dataclass(kw_only=True)
class EffortError:
    """
    How far an estimated wrench lies from the true one: noise that changes with every
    estimate and a force bias the zeroing at the grasp leaves, the same for a whole run.
    """

    force_noise_standard_deviation: float
    """
    The standard deviation of each component of an estimated force, in N.
    """

    torque_noise_standard_deviation: float
    """
    The standard deviation of each component of an estimated torque, in Nm.
    """

    force_bias_standard_deviation: float
    """
    The standard deviation of each component of the force bias of a run, in N.
    """

    neighbor_count: int = 0
    """
    How many estimates on each side of an observation are averaged with its own into the
    wrench that corrects it.
    """

    def __post_init__(self) -> None:
        """
        :raises InvalidNeighborCountError: if :attr:`neighbor_count` is negative.
        """
        if self.neighbor_count < 0:
            raise InvalidNeighborCountError(neighbor_count=self.neighbor_count)

    @property
    def filter_length(self) -> int:
        """
        How many consecutive estimates are averaged into the wrench that corrects an
        observation, centered on it.
        """
        return 2 * self.neighbor_count + 1


# %% The corrected observations
@dataclass(kw_only=True)
class HandleObservations:
    """
    Observed poses of a handle together with the errors they carry, as a hypothesis
    weighs them.
    """

    observations: PoseObservations
    """
    The handle's poses relative to the parent.
    """

    noise: ObservationNoise
    """
    The errors that change from one observation to the next.
    """

    error_correlation: KnownErrorCorrelation
    """
    How long :attr:`noise` stays correlated.
    """

    axis_line_offset_standard_deviation: float
    """
    How far, in meters, a fit's axis line may lie from the joint's along each axis of
    the parent, besides its covariance: a constant offset of all poses moves the line
    with it and leaves the evidence as it is, so no spread of the poses shows it.
    """


@dataclass(kw_only=True)
class DeflectionCorrection:
    """
    Observes a grasped handle as the gripper's kinematic pose less the grasp's
    deflection.

    The wrench's noise spreads each observation. How far the joint itself strays from a
    screw is not part of the errors stated: weigh the observations with its own
    :class:`~semantic_digital_twin.articulation_estimation.uncertainty.ModelError`.

    .. warning:: A torque bias that stays the same in the parent frame, and any bias that
        changes with the arm's posture, bend the observed motion, and nothing states it.

    .. note:: Under a force no larger than its noise, the direction the play is taken
        up in is uncertain, an error up to the play that the stated noise leaves out.
    """

    compliance: GraspCompliance
    """
    How far the grasp gives under a wrench.
    """

    effort_error: EffortError
    """
    How far the estimated wrench lies from the true one.
    """

    kinematic_noise: ObservationNoise
    """
    The noise of the gripper's pose the kinematics report.
    """

    kinematic_correlation: KnownErrorCorrelation
    """
    How long the kinematics' noise stays correlated, and how often a pose and a wrench
    arrive.
    """

    def observe_handle(
        self, *, gripper_poses: PoseObservations, wrenches_on_handle: WrenchesOnHandle
    ) -> HandleObservations:
        """
        :param gripper_poses: The gripper's poses relative to the parent from the
            kinematics.
        :param wrenches_on_handle: The wrench estimated at each of those poses.
        :return: The handle's poses but the first and last
            :attr:`EffortError.neighbor_count`, each corrected by the wrench averaged
            over the :attr:`EffortError.filter_length` estimates centered on it, and the
            errors they carry.
        :raises MismatchedWrenchCountError: unless there is one wrench per pose.
        :raises TooFewObservationsError: if fewer than
            :attr:`PoseObservations.required_observation_count` poses would be left.
        """
        stack = gripper_poses.parent_T_child_stack
        if (
            not len(wrenches_on_handle.forces)
            == len(wrenches_on_handle.torques)
            == len(stack)
        ):
            raise MismatchedWrenchCountError(
                pose_count=len(stack),
                force_count=len(wrenches_on_handle.forces),
                torque_count=len(wrenches_on_handle.torques),
            )
        required_observation_count = (
            self.effort_error.filter_length
            - 1
            + PoseObservations.required_observation_count
        )
        if len(stack) < required_observation_count:
            raise TooFewObservationsError(
                observation_count=len(stack),
                required_observation_count=required_observation_count,
            )
        window = np.full(self.effort_error.filter_length, 1.0)
        window /= len(window)
        forces, torques = (
            np.apply_along_axis(np.convolve, 0, values, window, mode="valid")
            for values in (wrenches_on_handle.forces, wrenches_on_handle.torques)
        )
        neighbor_count = self.effort_error.neighbor_count
        corrected = stack[neighbor_count : len(stack) - neighbor_count].copy()
        corrected[:, :3, 3] -= self.compliance.predict_gripper_offsets(forces=forces)
        stiff = self.compliance.stiff_axes
        turns = np.zeros_like(torques)
        turns[:, stiff] = (
            np.einsum("nji,nj->ni", corrected[:, :3, :3], torques)[:, stiff]
            / self.compliance.rotational_stiffnesses[stiff]
        )
        corrected[:, :3, :3] = (
            corrected[:, :3, :3] @ Rotation.from_rotvec(-turns).as_matrix()
        )
        return HandleObservations(
            observations=PoseObservations(parent_T_child_stack=corrected),
            noise=self.noise,
            error_correlation=self.error_correlation,
            axis_line_offset_standard_deviation=self.axis_line_offset_standard_deviation,
        )

    @property
    def noise(self) -> ObservationNoise:
        """
        The kinematics' noise together with the averaged wrench noise turned into a
        deflection; infinite about an axis the grasp turns freely about.
        """
        averaging = np.sqrt(self.effort_error.filter_length)
        return ObservationNoise(
            position_standard_deviation=float(
                np.hypot(
                    self.kinematic_noise.position_standard_deviation,
                    self.effort_error.force_noise_standard_deviation
                    / averaging
                    / self.compliance.translational_stiffness,
                )
            ),
            orientation_standard_deviations=np.where(
                self.compliance.stiff_axes,
                np.hypot(
                    self.kinematic_noise.orientation_standard_deviations,
                    self.estimate_rotation_spread(
                        torque_standard_deviation=(
                            self.effort_error.torque_noise_standard_deviation
                            / averaging
                        )
                    ),
                ),
                np.inf,
            ),
        )

    @property
    def error_correlation(self) -> KnownErrorCorrelation:
        """
        The longer of the kinematics' correlation and the averaging of the wrench.
        """
        rate = self.kinematic_correlation.observation_rate
        return KnownErrorCorrelation(
            correlation_seconds=max(
                self.kinematic_correlation.correlation_seconds,
                self.effort_error.filter_length / rate,
            ),
            observation_rate=rate,
        )

    @property
    def axis_line_offset_standard_deviation(self) -> float:
        """
        How far the force bias moves every pose of a run alike, and a fit's axis line
        with them, in meters.
        """
        return (
            self.effort_error.force_bias_standard_deviation
            / self.compliance.translational_stiffness
        )

    def estimate_rotation_spread(
        self, *, torque_standard_deviation: float
    ) -> npt.NDArray[np.float64]:
        """
        :param torque_standard_deviation: The spread of each component of a torque, in
            Nm.
        :return: The spread of the rotation it turns the handle by about each axis of
            the gripper's frame, in rad; zero about an axis the grasp turns freely
            about, which no torque turns.
        """
        stiff = self.compliance.stiff_axes
        deflection = np.zeros(3)
        deflection[stiff] = (
            torque_standard_deviation / self.compliance.rotational_stiffnesses[stiff]
        )
        return deflection
