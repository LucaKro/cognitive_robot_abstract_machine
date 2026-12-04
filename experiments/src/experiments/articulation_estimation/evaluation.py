"""
How well a screw motion fit predicts the joint motions of the RBO dataset.

The dataset measures the poses of each part, but no joint axes. A fit is therefore judged
by the motion itself: moved along the fitted screw axis, how far does the child's handle
end up from where the recording has it, over the part of the motion the fit has not seen.
"""

from __future__ import annotations

# %% imports
import time
import zlib
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
from scipy.spatial.transform import RigidTransform
from scipy.stats import chi2
from typing_extensions import Self

from experiments.articulation_estimation.beliefs import BeliefCondition, FakedBelief
from experiments.articulation_estimation.rbo_dataset import (
    JointKind,
    JointMotion,
    RBODataset,
)
from krrood.patterns.classproperty import classproperty
from semantic_digital_twin.articulation_estimation.fits import ScrewMotionFit
from semantic_digital_twin.articulation_estimation.observations import (
    ObservationNoise,
    PoseObservations,
)
from semantic_digital_twin.articulation_estimation.hypotheses import (
    ScrewMotionHypotheses,
)
from semantic_digital_twin.articulation_estimation.priors import PriorWeight
from semantic_digital_twin.articulation_estimation.uncertainty import (
    ErrorCorrelation,
    EstimatedErrorCorrelation,
    KnownErrorCorrelation,
)


# %% the handle


@dataclass(kw_only=True)
class Handle:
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
        handle: Handle,
    ) -> Self:
        r"""
        :param screw_axis_entries: The screw axis :math:`S` that predicts the motion.
        :param start: The observation the prediction starts from, the last a fit saw.
        :return: The distances between the recorded handle and the handle moved from the
            pose at ``start`` along :math:`S` to the position that comes closest to each
            later pose: the projection of the displacement's logarithm onto :math:`S`.
        """
        later = parent_T_child_stack[start:]
        predicted = cls.predicted_poses(
            screw_axis_entries=screw_axis_entries,
            parent_T_child_stack=parent_T_child_stack,
            start=start,
        )
        point = np.r_[handle.point, 1.0]
        distances = np.linalg.norm(
            (predicted @ point)[:, :3] - (later @ point)[:, :3], axis=1
        )
        return cls(
            median_meters=float(np.median(distances)),
            largest_meters=float(np.max(distances)),
        )

    @classmethod
    def predicted_poses(
        cls,
        *,
        screw_axis_entries: npt.NDArray[np.float64],
        parent_T_child_stack: npt.NDArray[np.float64],
        start: int,
    ) -> npt.NDArray[np.float64]:
        """
        :return: The child's pose at ``start`` moved along ``screw_axis_entries`` to the
            position that comes closest to each pose from ``start`` on, shape (n, 4, 4).
        """
        later = parent_T_child_stack[start:]
        displacements = later @ np.linalg.inv(later[0])
        positions = (
            RigidTransform.from_matrix(displacements).as_exp_coords()
            @ screw_axis_entries
            / (screw_axis_entries @ screw_axis_entries)
        )
        return (
            RigidTransform.from_exp_coords(
                np.outer(positions, screw_axis_entries)
            ).as_matrix()
            @ later[0]
        )


# %% how sure a fit is


def skew_symmetric_matrices(
    vectors: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    r"""
    :param vectors: Vectors :math:`a`, shape (n, 3).
    :return: The matrices :math:`a^\wedge` with :math:`a^\wedge x = a \times x`, shape
        (n, 3, 3).
    """
    x, y, z = vectors.T
    zero = np.zeros_like(x)
    return np.stack(
        [
            np.stack([zero, -z, y], axis=-1),
            np.stack([z, zero, -x], axis=-1),
            np.stack([-y, x, zero], axis=-1),
        ],
        axis=-2,
    )


@dataclass(kw_only=True)
class SpreadCoverage:
    """
    How often the recorded handle lies within the region around the predicted one that
    the fit's covariance and the tracker noise of the start pose and of the recorded pose
    predict: 68 % and 95 % of the time for a calibrated spread.
    """

    inner_share: float
    """
    The share of the later observations within the :attr:`inner_probability` region.
    """

    outer_share: float
    """
    The share within the :attr:`outer_probability` region.
    """

    @classproperty
    def inner_probability(cls) -> float:
        """
        The probability of one standard deviation of a normal error.
        """
        return 0.68

    @classproperty
    def outer_probability(cls) -> float:
        """
        The probability of about two standard deviations.
        """
        return 0.95

    @classproperty
    def sampling_step(cls) -> int:
        """
        Every how many later observations the handle is compared.
        """
        return 10

    @classproperty
    def difference_step(cls) -> float:
        """
        The step of the screw axis entries by which the prediction is differentiated.
        """
        return 1e-6

    @classmethod
    def from_fit(
        cls,
        *,
        fit: ScrewMotionFit,
        error_correlation: ErrorCorrelation,
        parent_T_child_stack: npt.NDArray[np.float64],
        handle: Handle,
        tracker_noise: ObservationNoise,
    ) -> Self:
        """
        :param fit: A fit of the first observations of ``parent_T_child_stack``.
        :param tracker_noise: The noise of each recorded pose.
        :return: The coverage of the handles predicted from the fit's last observation on.
        """
        start = len(fit.observations.parent_T_child_stack) - 1
        entries = fit.screw_axis.to_np()
        point = np.r_[handle.point, 1.0]

        def sampled_poses(
            screw_axis_entries: npt.NDArray[np.float64],
        ) -> npt.NDArray[np.float64]:
            """
            :return: Every :attr:`sampling_step`-th pose predicted from ``start`` on.
            """
            return PredictionErrors.predicted_poses(
                screw_axis_entries=screw_axis_entries,
                parent_T_child_stack=parent_T_child_stack,
                start=start,
            )[:: cls.sampling_step]

        poses = sampled_poses(entries)
        points = (poses @ point)[:, :3]
        recorded_poses = parent_T_child_stack[start:][:: cls.sampling_step]
        errors = points - (recorded_poses @ point)[:, :3]
        jacobian = np.stack(
            [
                (
                    (sampled_poses(entries + cls.difference_step * unit) @ point)[:, :3]
                    - points
                )
                / cls.difference_step
                for unit in np.eye(6)
            ],
            axis=-1,
        )
        axis_covariance = fit.shared_parameter_covariance(
            error_correlation=error_correlation
        ).screw_axis_covariance_matrix
        covariance = jacobian @ axis_covariance @ np.swapaxes(
            jacobian, 1, 2
        ) + cls.tracker_covariance(
            poses=poses,
            start_pose=recorded_poses[0],
            handle=handle,
            noise=tracker_noise,
        )
        squared_distances = np.einsum(
            "ni,nij,nj->n", errors, np.linalg.pinv(covariance, hermitian=True), errors
        )
        return cls(
            inner_share=float(
                np.mean(squared_distances <= chi2.ppf(cls.inner_probability, 3))
            ),
            outer_share=float(
                np.mean(squared_distances <= chi2.ppf(cls.outer_probability, 3))
            ),
        )

    @classmethod
    def tracker_covariance(
        cls,
        *,
        poses: npt.NDArray[np.float64],
        start_pose: npt.NDArray[np.float64],
        handle: Handle,
        noise: ObservationNoise,
    ) -> npt.NDArray[np.float64]:
        """
        :param poses: The predicted poses of the child, shape (n, 4, 4).
        :param start_pose: The recorded pose they start from.
        :return: The covariance of the handle's error, shape (n, 3, 3), from the noise of
            the start pose carried along to each prediction and of each recorded pose.
        """

        def at(rotations: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
            """
            :return: The covariance of the handle of a pose with ``rotations``.
            """
            lever = skew_symmetric_matrices(rotations @ handle.point)
            return noise.position_standard_deviation**2 * np.eye(
                3
            ) + noise.orientation_standard_deviation**2 * lever @ np.swapaxes(
                lever, 1, 2
            )

        turned = poses[:, :3, :3] @ start_pose[:3, :3].T
        return turned @ at(start_pose[None, :3, :3]) @ np.swapaxes(turned, 1, 2) + at(
            poses[:, :3, :3]
        )


@dataclass(kw_only=True)
class StillStretch:
    """
    The tracker's noise where the child has not yet started to move: its spread around a
    slow drift and how many consecutive observations it stays correlated over.
    """

    observation_count: int
    """
    How many observations the stretch has.
    """

    position_standard_deviation: float
    """
    The spread of the child's position, in meters.
    """

    orientation_standard_deviation: float
    """
    The spread of the child's orientation, in radians.
    """

    position_correlation_time: float
    """
    The correlation time of the positions, in observations.
    """

    orientation_correlation_time: float
    """
    The correlation time of the orientations, in observations.
    """

    @classproperty
    def smallest_observation_count(cls) -> int:
        """
        The fewest observations from which a stretch is measured.
        """
        return 100

    @classproperty
    def largest_motion(cls) -> dict[JointKind, float]:
        """
        How far the joint may have moved, in radians or meters, within the stretch.
        """
        return {JointKind.REVOLUTE: float(np.radians(0.5)), JointKind.PRISMATIC: 0.002}

    @classproperty
    def correlation_end(cls) -> float:
        """
        The correlation below which the autocorrelation is no longer summed.
        """
        return 0.05

    @classmethod
    def from_fit(cls, *, full_fit: FullFit) -> Self | None:
        """
        :return: The stretch before the joint moved :attr:`largest_motion`, or nothing if
            it is shorter than :attr:`smallest_observation_count`.
        """
        motion = full_fit.motion
        count = int(
            np.argmax(full_fit.excursion > cls.largest_motion[motion.joint.kind])
        )
        if count < cls.smallest_observation_count:
            return None
        stack = motion.observations.parent_T_child_stack[:count]
        rotations = RigidTransform.from_matrix(
            np.linalg.inv(stack[0]) @ stack
        ).as_exp_coords()[:, :3]
        drift = np.vander(np.arange(count), 3)
        positions, rotations = (
            values - drift @ np.linalg.lstsq(drift, values, rcond=None)[0]
            for values in (stack[:, :3, 3], rotations)
        )
        return cls(
            observation_count=count,
            position_standard_deviation=float(np.sqrt(np.mean(positions**2))),
            orientation_standard_deviation=float(np.sqrt(np.mean(rotations**2))),
            position_correlation_time=cls.correlation_time(values=positions),
            orientation_correlation_time=cls.correlation_time(values=rotations),
        )

    @classmethod
    def correlation_time(cls, *, values: npt.NDArray[np.float64]) -> float:
        """
        :param values: Deviations in the order they were observed, shape (n, 3).
        :return: One plus twice the summed autocorrelation, up to the lag at which it
            falls below :attr:`correlation_end`.
        """
        centered = values - values.mean(axis=0)
        total = np.sum(centered**2)
        correlations = np.array(
            [
                np.sum(centered[lag:] * centered[:-lag]) / total
                for lag in range(1, len(values) // 2)
            ]
        )
        below = correlations < cls.correlation_end
        end = int(np.argmax(below)) if np.any(below) else len(correlations)
        return float(1 + 2 * np.sum(correlations[:end]))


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
class BeliefFitResult:
    """
    How well a fit with a faked belief predicts the handle over the rest of the motion.
    """

    condition: BeliefCondition
    """
    How the belief relates to the joint.
    """

    covariance_factor: float
    """
    The factor of the belief's :class:`PriorWeight`.
    """

    prediction_errors: PredictionErrors
    """
    How well the fit predicts the handle.
    """


@dataclass(kw_only=True)
class HypothesisSetShare:
    """
    The most likely hypothesis of a set once the motion reaches a share of its excursion.
    """

    excursion_fraction: float
    """
    The share of the excursion.
    """

    prediction_errors: PredictionErrors
    """
    How well its fit predicts the handle over the rest of the motion.
    """

    is_of_the_right_kind: bool
    """
    Whether it turns the child where the joint is revolute, or not where it slides.
    """


@dataclass(kw_only=True)
class HypothesisSetResult:
    """
    How a set of a favored faked belief and a vague alternative of the other kind,
    updated as the observations arrive, predicts the handle.
    """

    favored_condition: BeliefCondition
    """
    How the favored belief relates to the joint.
    """

    covariance_factor: float
    """
    The factor of the beliefs' :class:`PriorWeight`.
    """

    shares: list[HypothesisSetShare] = field(default_factory=list)
    """
    The most likely hypothesis at each share of the excursion.
    """

    update_seconds: list[float] = field(default_factory=list)
    """
    The time each update of the set took.
    """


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

    estimated_correlation_coverage: SpreadCoverage
    """
    How often its spread holds the recorded handle, with the correlation time estimated
    from its errors.
    """

    sensor_correlation_coverage: SpreadCoverage
    """
    The same with the correlation time of the motion capture.
    """

    tracker_noise_prediction_errors: PredictionErrors
    """
    How well the fit without a belief, assuming the dataset's
    :attr:`RBODataset.tracker_noise` instead of the noise the full fit estimates,
    predicts the handle: the baseline of :attr:`belief_fits`.
    """

    belief_fits: list[BeliefFitResult] = field(default_factory=list)
    """
    The same fit with each faked belief and covariance factor.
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

    still_stretch: StillStretch | None
    """
    The tracker's noise before the joint started to move, if it stood still long enough.
    """

    partial_fits: list[PartialFitResult] = field(default_factory=list)
    """
    The fits of the observations up to shares of the excursion.
    """

    hypothesis_sets: list[HypothesisSetResult] = field(default_factory=list)
    """
    Sets of a favored faked belief and an alternative, updated as the motion goes on.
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

    covariance_factors: list[float] = field(
        default_factory=lambda: [1.0, 3.0, 10.0, 30.0]
    )
    """
    The factors of the faked beliefs' weights.
    """

    set_covariance_factors: list[float] = field(
        default_factory=lambda: [3.0, 10.0, 30.0, 100.0]
    )
    """
    The factors of the beliefs' weights in the hypothesis sets.
    """

    @classproperty
    def update_step(cls) -> int:
        """
        The observations between updates of a hypothesis set: 10 Hz at 100 Hz.
        """
        return 10

    def evaluate(self) -> JointMotionResult:
        """
        :return: The prediction errors of the full fit and of the partial fits.
        """
        motion = self.full_fit.motion
        handle = Handle.from_motion(
            motion=motion, screw_axis_entries=self.full_fit.screw_axis_entries
        )
        excursion = self.full_fit.excursion
        counts = [
            max(
                int(np.argmax(excursion >= fraction * excursion[-1]) + 1),
                PoseObservations.required_observation_count,
            )
            for fraction in self.excursion_fractions
        ]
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
            still_stretch=StillStretch.from_fit(full_fit=self.full_fit),
            full_fit_prediction_errors=PredictionErrors.from_screw_axis(
                screw_axis_entries=self.full_fit.screw_axis_entries,
                parent_T_child_stack=motion.observations.parent_T_child_stack,
                start=0,
                handle=handle,
            ),
            partial_fits=[
                self.partial_fit_result(
                    fraction=fraction, observation_count=count, handle=handle
                )
                for fraction, count in zip(self.excursion_fractions, counts)
            ],
            hypothesis_sets=self.hypothesis_set_results(
                handle=handle, observation_counts=counts
            ),
        )

    def partial_fit_result(
        self, *, fraction: float, observation_count: int, handle: Handle
    ) -> PartialFitResult:
        """
        :return: How well the fit of the first ``observation_count`` observations, with
            the noise the full fit estimated, predicts the handle from its last one on,
            and how often its spread holds the recorded handle.
        """
        stack = self.full_fit.motion.observations.parent_T_child_stack
        count = max(observation_count, PoseObservations.required_observation_count)
        start = time.perf_counter()
        fit = ScrewMotionFit.fit(
            observations=PoseObservations(parent_T_child_stack=stack[:count]),
            noise=self.full_fit.noise,
        )
        seconds = time.perf_counter() - start
        belief_free_fit = ScrewMotionFit.fit(
            observations=PoseObservations(parent_T_child_stack=stack[:count]),
            noise=RBODataset.tracker_noise,
        )
        coverages = [
            SpreadCoverage.from_fit(
                fit=fit,
                error_correlation=error_correlation,
                parent_T_child_stack=stack,
                handle=handle,
                tracker_noise=self.full_fit.noise,
            )
            for error_correlation in (
                EstimatedErrorCorrelation(),
                KnownErrorCorrelation.motion_capture_at_100_hz(),
            )
        ]
        return PartialFitResult(
            excursion_fraction=fraction,
            observation_count=count,
            estimated_correlation_coverage=coverages[0],
            sensor_correlation_coverage=coverages[1],
            tracker_noise_prediction_errors=PredictionErrors.from_screw_axis(
                screw_axis_entries=belief_free_fit.screw_axis.to_np(),
                parent_T_child_stack=stack,
                start=count - 1,
                handle=handle,
            ),
            belief_fits=self.belief_fit_results(
                belief_free_fit=belief_free_fit, handle=handle
            ),
            prediction_errors=PredictionErrors.from_screw_axis(
                screw_axis_entries=fit.screw_axis.to_np(),
                parent_T_child_stack=stack,
                start=count - 1,
                handle=handle,
            ),
            seconds=seconds,
        )

    def belief_fit_results(
        self, *, belief_free_fit: ScrewMotionFit, handle: Handle
    ) -> list[BeliefFitResult]:
        """
        :param belief_free_fit: A fit of the first observations without a belief.
        :return: How well it predicts the handle refined with each faked belief, made
            from the full fit, at each of :attr:`covariance_factors`.
        """
        stack = self.full_fit.motion.observations.parent_T_child_stack
        results = []
        for condition, belief in self.faked_beliefs(handle=handle).items():
            for factor in self.covariance_factors:
                fit = belief_free_fit.refined_with_prior(
                    prior=belief.prior,
                    prior_weight=PriorWeight(
                        error_correlation=EstimatedErrorCorrelation(),
                        covariance_factor=factor,
                    ),
                )
                results.append(
                    BeliefFitResult(
                        condition=condition,
                        covariance_factor=factor,
                        prediction_errors=PredictionErrors.from_screw_axis(
                            screw_axis_entries=fit.screw_axis.to_np(),
                            parent_T_child_stack=stack,
                            start=len(belief_free_fit.positions) - 1,
                            handle=handle,
                        ),
                    )
                )
        return results

    def faked_beliefs(self, *, handle: Handle) -> dict[BeliefCondition, FakedBelief]:
        """
        :return: One faked belief per condition, made from the full fit, turned and moved
            the same way whenever they are asked for.
        """
        motion = self.full_fit.motion
        stack = motion.observations.parent_T_child_stack
        random_numbers = np.random.default_rng(
            zlib.crc32(f"{motion.interaction.name}/{motion.joint_index}".encode())
        )
        handle_point = (stack[0] @ np.r_[handle.point, 1.0])[:3]
        return {
            condition: FakedBelief.from_screw_axis(
                condition=condition,
                kind=motion.joint.kind,
                screw_axis_entries=self.full_fit.screw_axis_entries,
                handle_point=handle_point,
                random_numbers=random_numbers,
            )
            for condition in BeliefCondition
        }

    def hypothesis_set_results(
        self, *, handle: Handle, observation_counts: list[int]
    ) -> list[HypothesisSetResult]:
        """
        :param observation_counts: The observations up to each of
            :attr:`excursion_fractions`.
        :return: For each favored belief and factor, a set of it and the vague
            alternative of the other kind, updated every :attr:`update_step`
            observations with the dataset's :attr:`RBODataset.tracker_noise`, and its
            most likely hypothesis at each share.
        """
        motion = self.full_fit.motion
        stack = motion.observations.parent_T_child_stack
        beliefs = self.faked_beliefs(handle=handle)
        end = max(observation_counts)
        results = []
        for condition, belief in beliefs.items():
            alternative = beliefs[FakedBelief.alternative_conditions[condition]].vague
            for factor in self.set_covariance_factors:
                hypotheses = ScrewMotionHypotheses.from_priors(
                    priors=[belief.prior, alternative],
                    noise=RBODataset.tracker_noise,
                    prior_weight=PriorWeight(
                        error_correlation=EstimatedErrorCorrelation(),
                        covariance_factor=factor,
                    ),
                )
                result = HypothesisSetResult(
                    favored_condition=condition, covariance_factor=factor
                )
                pending = list(zip(self.excursion_fractions, observation_counts))
                for count in [
                    *range(self.update_step, end, self.update_step),
                    end,
                ]:
                    start = time.perf_counter()
                    hypotheses.update(
                        observations=PoseObservations(
                            parent_T_child_stack=stack[:count]
                        )
                    )
                    result.update_seconds.append(time.perf_counter() - start)
                    while pending and count >= pending[0][1]:
                        fraction, _ = pending.pop(0)
                        chosen = hypotheses.most_likely
                        result.shares.append(
                            HypothesisSetShare(
                                excursion_fraction=fraction,
                                prediction_errors=PredictionErrors.from_screw_axis(
                                    screw_axis_entries=chosen.fit.screw_axis.to_np(),
                                    parent_T_child_stack=stack,
                                    start=count - 1,
                                    handle=handle,
                                ),
                                is_of_the_right_kind=chosen.prior.is_revolute
                                == (motion.joint.kind == JointKind.REVOLUTE),
                            )
                        )
                results.append(result)
        return results
