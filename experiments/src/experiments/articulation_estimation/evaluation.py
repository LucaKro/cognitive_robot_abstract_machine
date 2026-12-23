"""
How well a screw motion fit predicts the joint motions of the RBO dataset.

The dataset measures the poses of each part, but no joint axes. A fit is therefore judged
by the motion itself: moved along the fitted screw axis, how far does the child's handle
end up from where the recording has it, over the part of the motion the fit has not seen.
"""

from __future__ import annotations

# %% imports
import time
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
from scipy.spatial.transform import RigidTransform
from typing_extensions import Self

from experiments.articulation_estimation.rbo_dataset import JointKind, JointMotion
from krrood.patterns.classproperty import classproperty
from semantic_digital_twin.articulation_estimation.fits import ScrewMotionFit
from semantic_digital_twin.articulation_estimation.observations import (
    ObservationNoise,
    PoseObservations,
)


# %% the handle point


@dataclass(kw_only=True)
class HandlePoint:
    """
    The point of a child part whose motion a fit is judged by: the farthest from the
    turning axis at mid height for a revolute joint, the foremost in the direction of
    motion for a prismatic one, where a hand or a gripper would usually pull.
    """

    point: npt.NDArray[np.float64]
    """
    The point in the frame of the child's marker set, shape (3,).
    """

    @classproperty
    def surface_point_count(cls) -> int:
        """
        How many points of the child's surface are candidates.
        """
        return 20000

    @classproperty
    def mid_height_share(cls) -> float:
        """
        For a revolute joint, how far along the axis a candidate may lie from the part's
        middle, as a share of the part's extent along it.
        """
        return 0.25

    @classmethod
    def from_motion(
        cls, *, motion: JointMotion, screw_axis_entries: npt.NDArray[np.float64]
    ) -> Self:
        """
        :param screw_axis_entries: A screw axis of the motion, which locates the joint.
        """
        local = motion.joint.child_mesh.surface_points(count=cls.surface_point_count)
        first = motion.observations.parent_T_child_stack[0]
        placed = local @ first[:3, :3].T + first[:3, 3]
        rotation, translation = screw_axis_entries[:3], screw_axis_entries[3:]
        if motion.joint.kind == JointKind.PRISMATIC:
            centre = placed.mean(axis=0)
            motion_direction = translation + np.cross(rotation, centre)
            return cls(point=local[np.argmax(placed @ motion_direction)])
        direction = rotation / np.linalg.norm(rotation)
        axis_point = np.cross(rotation, translation) / (rotation @ rotation)
        along = (placed - placed.mean(axis=0)) @ direction
        middle = np.abs(along) <= cls.mid_height_share * np.ptp(along)
        relative = placed - axis_point
        distance = np.linalg.norm(
            relative - np.outer(relative @ direction, direction), axis=1
        )
        return cls(point=local[np.flatnonzero(middle)[np.argmax(distance[middle])]])


# %% predictions


@dataclass(kw_only=True)
class PredictionErrors:
    """
    How far the handle a screw axis predicts lies from the recorded one, over the
    observations from one of them on.
    """

    median_meters: float
    """
    The median distance.
    """

    largest_meters: float
    """
    The largest distance.
    """

    @classmethod
    def from_screw_axis(
        cls,
        *,
        screw_axis_entries: npt.NDArray[np.float64],
        parent_T_child_stack: npt.NDArray[np.float64],
        start: int,
        handle: HandlePoint,
    ) -> Self:
        r"""
        :param screw_axis_entries: The screw axis :math:`S` that predicts the motion.
        :param start: The observation the prediction starts from, the last a fit saw.
        :return: The distances between the recorded handle and the handle moved from the
            pose at ``start`` along :math:`S` to the position that comes closest to each
            later pose: the projection of the displacement's logarithm onto :math:`S`.
        """
        later = parent_T_child_stack[start:]
        displacements = later @ np.linalg.inv(later[0])
        positions = (
            RigidTransform.from_matrix(displacements).as_exp_coords()
            @ screw_axis_entries
            / (screw_axis_entries @ screw_axis_entries)
        )
        predicted = (
            RigidTransform.from_exp_coords(
                np.outer(positions, screw_axis_entries)
            ).as_matrix()
            @ later[0]
        )
        point = np.r_[handle.point, 1.0]
        distances = np.linalg.norm(
            (predicted @ point)[:, :3] - (later @ point)[:, :3], axis=1
        )
        return cls(
            median_meters=float(np.median(distances)),
            largest_meters=float(np.max(distances)),
        )


# %% fits of whole interactions


@dataclass(kw_only=True)
class FullFit:
    """
    The fit of all observations of a joint motion, with the noise it estimates from its
    own errors.
    """

    motion: JointMotion
    """
    The joint motion.
    """

    noise: ObservationNoise
    """
    The noise estimated from the errors of the fit.
    """

    screw_axis_entries: npt.NDArray[np.float64]
    """
    The fitted screw axis with that noise, see :attr:`ScrewMotionFit.screw_axis`.
    """

    positions: npt.NDArray[np.float64]
    """
    The fitted position at each observation, see :attr:`ScrewMotionFit.positions`.
    """

    seconds: float
    """
    The time the last fit took.
    """

    @property
    def mesh_matches_recording(self) -> bool:
        """
        Whether the child's mesh lies where the recording has the part: for a revolute
        joint, its :class:`HandlePoint` lies no farther from the fitted axis than the
        diagonal of the mesh's box along its principal axes. Always true for a prismatic
        joint, whose motion does not locate the part.
        """
        if self.motion.joint.kind == JointKind.PRISMATIC:
            return True
        first = self.motion.observations.parent_T_child_stack[0]
        placed = (
            self.motion.joint.child_mesh.surface_points(
                count=HandlePoint.surface_point_count
            )
            @ first[:3, :3].T
            + first[:3, 3]
        )
        centred = placed - placed.mean(axis=0)
        principal_axes = np.linalg.svd(centred, full_matrices=False)[2]
        diagonal = np.linalg.norm(np.ptp(centred @ principal_axes.T, axis=0))
        rotation, translation = self.screw_axis_entries[:3], self.screw_axis_entries[3:]
        direction = rotation / np.linalg.norm(rotation)
        from_axis = (
            first[:3, :3]
            @ HandlePoint.from_motion(
                motion=self.motion, screw_axis_entries=self.screw_axis_entries
            ).point
            + first[:3, 3]
            - np.cross(rotation, translation) / (rotation @ rotation)
        )
        return bool(
            np.linalg.norm(from_axis - (from_axis @ direction) * direction) <= diagonal
        )

    @classmethod
    def from_motion(
        cls,
        *,
        motion: JointMotion,
        initial_noise: ObservationNoise,
        noise_iterations: int = 3,
    ) -> Self:
        """
        :param initial_noise: The noise assumed for the first fit.
        :param noise_iterations: How often to fit, each time with the noise estimated
            from the errors of the fit before.
        :return: The last fit. The noise is the median absolute error, scaled to a
            standard deviation for normal errors, so that outliers barely change it.
        """
        noise = initial_noise
        fit, seconds = None, 0.0
        for _ in range(noise_iterations):
            start = time.perf_counter()
            fit = ScrewMotionFit.fit(observations=motion.observations, noise=noise)
            seconds = time.perf_counter() - start
            errors = fit.standardized_errors.reshape(-1, 2, 3)
            noise = ObservationNoise(
                position_standard_deviation=noise.position_standard_deviation
                * cls.robust_standard_deviation(values=errors[:, 0].ravel()),
                orientation_standard_deviation=noise.orientation_standard_deviation
                * cls.robust_standard_deviation(values=errors[:, 1].ravel()),
            )
        return cls(
            motion=motion,
            noise=noise,
            screw_axis_entries=fit.screw_axis.to_np(),
            positions=fit.positions,
            seconds=seconds,
        )

    @classmethod
    def robust_standard_deviation(cls, *, values: npt.NDArray[np.float64]) -> float:
        """
        :return: The median absolute deviation, times 1.4826, the factor that makes it
            the standard deviation of normally distributed values.
        """
        return float(1.4826 * np.median(np.abs(values - np.median(values))))

    @classproperty
    def excursion_median_window(cls) -> int:
        """
        The observations over which :attr:`excursion` takes the median: 25, a quarter of
        a second at the dataset's 100 Hz.
        """
        return 25

    @property
    def excursion(self) -> npt.NDArray[np.float64]:
        """
        At each observation, the farthest the joint has moved so far: the fitted angle for
        a revolute joint, the distance the child's origin travelled for a prismatic one,
        each the running median over :attr:`excursion_median_window` observations. The
        median drops outliers, whose positions can lie whole revolutions away, and a
        prismatic fit that turns a little has positions in radians.
        """
        if self.motion.joint.kind == JointKind.REVOLUTE:
            moved = self.positions * np.linalg.norm(self.screw_axis_entries[:3])
        else:
            child_positions = self.motion.observations.parent_T_child_stack[:, :3, 3]
            moved = np.linalg.norm(child_positions - child_positions[0], axis=1)
        half_window = self.excursion_median_window // 2
        medians = np.median(
            np.lib.stride_tricks.sliding_window_view(
                np.pad(moved, half_window, mode="edge"),
                2 * half_window + 1,
            ),
            axis=1,
        )
        return np.maximum.accumulate(np.abs(medians - medians[0]))


# %% results


@dataclass(kw_only=True)
class PartialFitResult:
    """
    The fit of the observations up to a share of a joint motion's excursion.
    """

    excursion_fraction: float
    """
    The share of the motion's full excursion the observations reach.
    """

    observation_count: int
    """
    How many observations the fit saw.
    """

    prediction_errors: PredictionErrors
    """
    How well it predicts the handle over the rest of the motion.
    """

    seconds: float
    """
    The time the fit took.
    """


@dataclass(kw_only=True)
class JointMotionResult:
    """
    The evaluation of one joint motion.
    """

    interaction_name: str
    """
    The name of the recording.
    """

    object_name: str
    """
    The name of the object.
    """

    recording_date: str
    """
    The day of the recording.
    """

    joint_index: int
    """
    The position of the joint in the object model's list of joints.
    """

    kind: JointKind
    """
    The kind of joint the dataset gives it.
    """

    observation_count: int
    """
    How many observations the motion has.
    """

    excursion: float
    """
    The farthest the joint moved from its first position, in radians or meters.
    """

    position_standard_deviation: float
    """
    The noise of the positions, estimated from the full fit, in meters.
    """

    orientation_standard_deviation: float
    """
    The noise of the orientations, estimated from the full fit, in radians.
    """

    full_fit_seconds: float
    """
    The time the full fit took.
    """

    full_fit_prediction_errors: PredictionErrors
    """
    How well the full fit predicts the handle over the whole motion: the part of the
    motion a screw cannot explain, such as the play of a hinge.
    """

    partial_fits: list[PartialFitResult] = field(default_factory=list)
    """
    The fits of the observations up to shares of the excursion.
    """


@dataclass(kw_only=True)
class JointEvaluation:
    """
    Evaluates one joint motion by how well fits of it predict its handle.
    """

    full_fit: FullFit
    """
    The fit of all the motion's observations.
    """

    excursion_fractions: list[float] = field(default_factory=lambda: [0.1, 0.25, 0.5])
    """
    The shares of the excursion up to which the observations are fit again.
    """

    def evaluate(self) -> JointMotionResult:
        """
        :return: The prediction errors of the full fit and of the partial fits.
        """
        motion = self.full_fit.motion
        handle = HandlePoint.from_motion(
            motion=motion, screw_axis_entries=self.full_fit.screw_axis_entries
        )
        excursion = self.full_fit.excursion
        return JointMotionResult(
            interaction_name=motion.interaction.name,
            object_name=motion.interaction.object_name,
            recording_date=motion.interaction.recording_date,
            joint_index=motion.joint_index,
            kind=motion.joint.kind,
            observation_count=len(motion.times),
            excursion=float(excursion[-1]),
            position_standard_deviation=self.full_fit.noise.position_standard_deviation,
            orientation_standard_deviation=self.full_fit.noise.orientation_standard_deviation,
            full_fit_seconds=self.full_fit.seconds,
            full_fit_prediction_errors=PredictionErrors.from_screw_axis(
                screw_axis_entries=self.full_fit.screw_axis_entries,
                parent_T_child_stack=motion.observations.parent_T_child_stack,
                start=0,
                handle=handle,
            ),
            partial_fits=[
                self.partial_fit_result(
                    fraction=fraction,
                    observation_count=int(
                        np.argmax(excursion >= fraction * excursion[-1]) + 1
                    ),
                    handle=handle,
                )
                for fraction in self.excursion_fractions
            ],
        )

    def partial_fit_result(
        self, *, fraction: float, observation_count: int, handle: HandlePoint
    ) -> PartialFitResult:
        """
        :return: How well the fit of the first ``observation_count`` observations, with
            the noise the full fit estimated, predicts the handle from its last one on.
        """
        stack = self.full_fit.motion.observations.parent_T_child_stack
        count = max(observation_count, PoseObservations.required_observation_count)
        start = time.perf_counter()
        fit = ScrewMotionFit.fit(
            observations=PoseObservations(parent_T_child_stack=stack[:count]),
            noise=self.full_fit.noise,
        )
        seconds = time.perf_counter() - start
        return PartialFitResult(
            excursion_fraction=fraction,
            observation_count=count,
            prediction_errors=PredictionErrors.from_screw_axis(
                screw_axis_entries=fit.screw_axis.to_np(),
                parent_T_child_stack=stack,
                start=count - 1,
                handle=handle,
            ),
            seconds=seconds,
        )
