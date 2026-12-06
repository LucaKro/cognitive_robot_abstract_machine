"""
How well a screw motion fit predicts the joint motions of the RBO dataset.

The dataset measures the poses of each part, but no joint axes. A fit is therefore judged
by the motion itself: moved along the fitted screw axis, how far does the child's handle
end up from where the recording has it, over the part of the motion the fit has not seen.
"""

from __future__ import annotations

# %% imports
import time
from functools import cached_property
import zlib
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
from scipy.spatial.transform import RigidTransform, Rotation
from scipy.optimize import least_squares
from scipy.stats import chi2
from typing_extensions import Self

from experiments.articulation_estimation.beliefs import (
    BeliefCondition,
    JointBelief,
    PartBoundingBox,
)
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
    ScrewMotionHypothesis,
)
from semantic_digital_twin.articulation_estimation.uncertainty import (
    ErrorCorrelation,
    EstimatedErrorCorrelation,
    KnownErrorCorrelation,
    ModelError,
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
class HandleSpread:
    """
    Where a screw axis predicts the handle from the last fitted pose on, at every
    :attr:`sampling_step`-th later observation, with the spread its covariance, the
    tracker's noise and the joint's departure from a screw give each prediction.
    """

    points: npt.NDArray[np.float64]
    """
    The predicted handles, shape (n, 3).
    """

    covariances: npt.NDArray[np.float64]
    """
    Their covariances, shape (n, 3, 3).
    """

    @classproperty
    def sampling_step(cls) -> int:
        """
        Every how many later observations the handle is predicted.
        """
        return 10

    @classproperty
    def difference_step(cls) -> float:
        """
        The step of the screw axis entries by which the prediction is differentiated.
        """
        return 1e-6

    @classmethod
    def from_screw_axis(
        cls,
        *,
        screw_axis_entries: npt.NDArray[np.float64],
        screw_axis_covariance: npt.NDArray[np.float64],
        parent_T_child_stack: npt.NDArray[np.float64],
        start: int,
        handle: HandlePoint,
        tracker_noise: ObservationNoise,
        tracker_correlation: KnownErrorCorrelation,
        model_error: ModelError,
    ) -> Self:
        """
        :param screw_axis_covariance: The covariance of ``screw_axis_entries``, shape
            (6, 6).
        :param start: The last observation the fit saw.
        :param tracker_noise: The noise of each recorded pose.
        :param tracker_correlation: How long the noise stays correlated.
        :param model_error: The joint's departure from a screw.

        The errors at the start and at a prediction differ the less, the closer they are
        in time, by :meth:`KnownErrorCorrelation.correlations`.
        """
        point = np.r_[handle.point, 1.0]

        def sampled_poses(
            entries: npt.NDArray[np.float64],
        ) -> npt.NDArray[np.float64]:
            """
            :return: Every :attr:`sampling_step`-th pose predicted from ``start`` on.
            """
            return PredictionErrors.predicted_poses(
                screw_axis_entries=entries,
                parent_T_child_stack=parent_T_child_stack,
                start=start,
            )[:: cls.sampling_step]

        poses = sampled_poses(screw_axis_entries)
        points = (poses @ point)[:, :3]
        jacobian = np.stack(
            [
                (
                    (
                        sampled_poses(screw_axis_entries + cls.difference_step * unit)
                        @ point
                    )[:, :3]
                    - points
                )
                / cls.difference_step
                for unit in np.eye(6)
            ],
            axis=-1,
        )
        lags = np.arange(len(points)) * float(cls.sampling_step)
        covariances = jacobian @ screw_axis_covariance @ np.swapaxes(jacobian, 1, 2)
        for noise, correlation in (
            (tracker_noise, tracker_correlation),
            (model_error.standard_deviations, model_error.error_correlation),
        ):
            covariances = covariances + (1.0 - correlation.correlations(lags=lags))[
                :, None, None
            ] * SpreadCoverage.handle_noise_covariance(
                poses=poses,
                start_pose=parent_T_child_stack[start],
                handle=handle,
                noise=noise,
            )
        return cls(points=points, covariances=covariances)

    @classmethod
    def mixture(
        cls, *, spreads: list[HandleSpread], probabilities: npt.NDArray[np.float64]
    ) -> Self:
        """
        :param probabilities: The probability of each of ``spreads``, summing to one.
        :return: The normal spread with the mean and covariance of the mixture.
        """
        points = np.einsum("h,hni->ni", probabilities, [s.points for s in spreads])
        return cls(
            points=points,
            covariances=sum(
                probability
                * (
                    spread.covariances
                    + np.einsum(
                        "ni,nj->nij", spread.points - points, spread.points - points
                    )
                )
                for spread, probability in zip(spreads, probabilities)
            ),
        )


@dataclass(kw_only=True)
class SpreadCoverage:
    """
    How often the recorded handle lies within the region around the predicted one that
    a :class:`HandleSpread` predicts: 68 % and 95 % of the time for a calibrated spread.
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

    @classmethod
    def from_spread(
        cls,
        *,
        spread: HandleSpread,
        parent_T_child_stack: npt.NDArray[np.float64],
        start: int,
        handle: HandlePoint,
    ) -> Self:
        """
        :param spread: The handles predicted from the observation at ``start`` on.
        :return: How often the recorded handles lie within its regions.
        """
        recorded = (
            parent_T_child_stack[start:][:: HandleSpread.sampling_step]
            @ np.r_[handle.point, 1.0]
        )[:, :3]
        errors = spread.points - recorded
        squared_distances = np.einsum(
            "ni,nij,nj->n",
            errors,
            np.linalg.pinv(spread.covariances, hermitian=True),
            errors,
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
    def from_fit(
        cls,
        *,
        fit: ScrewMotionFit,
        error_correlation: ErrorCorrelation,
        parent_T_child_stack: npt.NDArray[np.float64],
        handle: HandlePoint,
        tracker_noise: ObservationNoise,
        tracker_correlation: KnownErrorCorrelation,
        model_error: ModelError,
    ) -> Self:
        """
        :param fit: A fit of the first observations of ``parent_T_child_stack``.
        :param tracker_noise: The noise of each recorded pose.
        :param tracker_correlation: How long the noise stays correlated.
        :param model_error: The joint's departure from a screw, added to the spread, see
            :meth:`HandleSpread.from_screw_axis`.
        :return: The coverage of the handles predicted from the fit's last observation on.
        """
        start = len(fit.observations.parent_T_child_stack) - 1
        return cls.from_spread(
            spread=HandleSpread.from_screw_axis(
                screw_axis_entries=fit.screw_axis.to_np(),
                screw_axis_covariance=fit.shared_parameter_covariance(
                    error_correlation=error_correlation
                ).screw_axis_covariance_matrix,
                parent_T_child_stack=parent_T_child_stack,
                start=start,
                handle=handle,
                tracker_noise=tracker_noise,
                tracker_correlation=tracker_correlation,
                model_error=model_error,
            ),
            parent_T_child_stack=parent_T_child_stack,
            start=start,
            handle=handle,
        )

    @classmethod
    def handle_noise_covariance(
        cls,
        *,
        poses: npt.NDArray[np.float64],
        start_pose: npt.NDArray[np.float64],
        handle: HandlePoint,
        noise: ObservationNoise,
    ) -> npt.NDArray[np.float64]:
        """
        :param poses: The predicted poses of the child, shape (n, 4, 4).
        :param start_pose: The recorded pose they start from.
        :param noise: Independent errors of each recorded pose.
        :return: The covariance of the handle's error, shape (n, 3, 3), from the errors of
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
    slow drift and how long it stays correlated.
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

    position_correlation_seconds: float
    """
    How long the positions stay correlated, see :meth:`correlation_seconds`.
    """

    orientation_correlation_seconds: float
    """
    How long the orientations stay correlated.
    """

    @classproperty
    def batch_seconds(cls) -> float:
        """
        The length of the batches whose means :meth:`correlation_seconds` compares.
        """
        return 1.0

    @classproperty
    def smallest_batch_count(cls) -> int:
        """
        The fewest batches from which a stretch is measured.
        """
        return 4

    @classproperty
    def largest_motion(cls) -> dict[JointKind, float]:
        """
        How far the joint may have moved, in radians or meters, within the stretch.
        """
        return {JointKind.REVOLUTE: float(np.radians(0.5)), JointKind.PRISMATIC: 0.002}

    @classmethod
    def from_fit(cls, *, full_fit: FullFit) -> Self | None:
        """
        :return: The stretch before the joint moved :attr:`largest_motion`, or nothing if
            it lasts fewer than :attr:`smallest_batch_count` batches.
        """
        motion = full_fit.motion
        count = int(
            np.argmax(full_fit.excursion > cls.largest_motion[motion.joint.kind])
        )
        if count < 2:
            return None
        seconds_per_observation = float(np.median(np.diff(motion.times[:count])))
        if (
            count * seconds_per_observation
            < cls.smallest_batch_count * cls.batch_seconds
        ):
            return None
        stack = motion.observations.parent_T_child_stack[:count]
        rotations = RigidTransform.from_matrix(
            np.linalg.inv(stack[0]) @ stack
        ).as_exp_coords()[:, :3]
        drift = np.vander(np.arange(count), 2)
        positions, rotations = (
            values - drift @ np.linalg.lstsq(drift, values, rcond=None)[0]
            for values in (stack[:, :3, 3], rotations)
        )
        return cls(
            observation_count=count,
            position_standard_deviation=float(np.sqrt(np.mean(positions**2))),
            orientation_standard_deviation=float(np.sqrt(np.mean(rotations**2))),
            position_correlation_seconds=cls.correlation_seconds(
                values=positions, seconds_per_observation=seconds_per_observation
            ),
            orientation_correlation_seconds=cls.correlation_seconds(
                values=rotations, seconds_per_observation=seconds_per_observation
            ),
        )

    @classmethod
    def correlation_seconds(
        cls, *, values: npt.NDArray[np.float64], seconds_per_observation: float
    ) -> float:
        r"""
        :param values: Deviations in the order they were observed, shape (n, 3).
        :return: The summed autocorrelation :math:`1 + 2 \sum_k \rho_k` in seconds,
            from how much less the means over :attr:`batch_seconds` vary than the values:
            unlike the correlation at lag one, it counts slowly fading correlation too.
        """
        batch = max(int(round(cls.batch_seconds / seconds_per_observation)), 1)
        centered = values - values.mean(axis=0)
        batch_count = len(centered) // batch
        means = centered[: batch_count * batch].reshape(batch_count, batch, -1).mean(1)
        observations = np.mean(batch * means.var(axis=0, ddof=1) / centered.var(axis=0))
        return float(observations * seconds_per_observation)


# %% the model error


@dataclass(kw_only=True)
class UnexplainedPredictionErrors:
    """
    The variance of the errors of a prediction of the child's pose from the last fitted
    observation on that neither the spread of the predicting screw axis nor the
    tracker's noise explains: how far the joint strays from a screw, at every
    :attr:`HandleSpread.sampling_step`-th later observation.
    """

    object_name: str
    """
    The name of the object whose motion was predicted.
    """

    kind: JointKind
    """
    The kind of its joint.
    """

    lag_seconds: npt.NDArray[np.float64]
    """
    How long after the last fitted observation each prediction lies.
    """

    position_variances: npt.NDArray[np.float64]
    """
    The unexplained variance of each entry of the child's position, in square meters.
    """

    orientation_variances: npt.NDArray[np.float64]
    """
    The unexplained variance of each entry of its orientation, in square radians.
    """

    @classproperty
    def lag_bin_edges(cls) -> npt.NDArray[np.float64]:
        """
        The edges of the ranges of lags, in seconds, within which
        :meth:`measured_model_error` averages the unexplained variances.
        """
        return np.geomspace(0.1, 5.0, 12)

    @classmethod
    def from_screw_axis(
        cls,
        *,
        motion: JointMotion,
        screw_axis_entries: npt.NDArray[np.float64],
        screw_axis_covariance: npt.NDArray[np.float64],
        start: int,
        tracker_noise: ObservationNoise,
        tracker_correlation: KnownErrorCorrelation,
    ) -> Self:
        """
        :param screw_axis_covariance: The covariance of ``screw_axis_entries``, shape
            (6, 6).
        :param start: The last observation the fit saw.
        :param tracker_noise: The noise of each recorded pose.
        :param tracker_correlation: How long the noise stays correlated.
        :return: The squared errors per entry less the spread of the axis and of the
            tracker's noise at the start and at each prediction, see
            :meth:`HandleSpread.from_screw_axis`.
        """
        stack = motion.observations.parent_T_child_stack

        def sampled_poses(
            entries: npt.NDArray[np.float64],
        ) -> npt.NDArray[np.float64]:
            """
            :return: Every :attr:`HandleSpread.sampling_step`-th pose predicted from
                ``start`` on.
            """
            return PredictionErrors.predicted_poses(
                screw_axis_entries=entries, parent_T_child_stack=stack, start=start
            )[:: HandleSpread.sampling_step]

        predicted = sampled_poses(screw_axis_entries)
        recorded = stack[start:][:: HandleSpread.sampling_step]

        def pose_differences(
            poses: npt.NDArray[np.float64],
        ) -> npt.NDArray[np.float64]:
            """
            :return: The position then the rotation, in the parent frame, from the
                predicted poses to ``poses``, shape (n, 6).
            """
            return np.hstack(
                [
                    poses[:, :3, 3] - predicted[:, :3, 3],
                    Rotation.from_matrix(
                        poses[:, :3, :3] @ np.swapaxes(predicted[:, :3, :3], 1, 2)
                    ).as_rotvec(),
                ]
            )

        errors = pose_differences(recorded)
        jacobian = np.stack(
            [
                pose_differences(
                    sampled_poses(
                        screw_axis_entries + HandleSpread.difference_step * unit
                    )
                )
                / HandleSpread.difference_step
                for unit in np.eye(6)
            ],
            axis=-1,
        )
        axis_variances = np.einsum(
            "nic,cd,nid->ni", jacobian, screw_axis_covariance, jacobian
        )
        lags = np.arange(len(predicted)) * float(HandleSpread.sampling_step)
        tracker_share = 2.0 * (1.0 - tracker_correlation.correlations(lags=lags))
        unexplained = errors**2 - axis_variances
        return cls(
            object_name=motion.interaction.object_name,
            kind=motion.joint.kind,
            lag_seconds=motion.times[start:][:: HandleSpread.sampling_step]
            - motion.times[start],
            position_variances=np.mean(unexplained[:, :3], axis=1)
            - tracker_share * tracker_noise.position_standard_deviation**2,
            orientation_variances=np.mean(unexplained[:, 3:], axis=1)
            - tracker_share * tracker_noise.orientation_standard_deviation**2,
        )

    @classmethod
    def unexplained_variance_curves(
        cls, *, samples: list[Self]
    ) -> npt.NDArray[np.float64]:
        """
        :return: Over the objects of ``samples``, the median of each object's mean lag,
            position and orientation variance within each range of
            :attr:`lag_bin_edges`, shape (3, ranges); NaN where no object has enough.
        """
        edges = cls.lag_bin_edges
        means = []
        for name in sorted({sample.object_name for sample in samples}):
            own = [sample for sample in samples if sample.object_name == name]
            values = np.stack(
                [
                    np.concatenate([sample.lag_seconds for sample in own]),
                    np.concatenate([sample.position_variances for sample in own]),
                    np.concatenate([sample.orientation_variances for sample in own]),
                ]
            )
            bins = np.digitize(values[0], edges)
            means.append(
                [
                    (
                        values[:, bins == index].mean(axis=1)
                        if np.sum(bins == index) >= cls.smallest_bin_count
                        else np.full(3, np.nan)
                    )
                    for index in range(1, len(edges))
                ]
            )
        return np.nanmedian(np.array(means), axis=0).T

    @classproperty
    def smallest_bin_count(cls) -> int:
        """
        The fewest variances whose mean counts for an object's range of lags.
        """
        return 5

    @classmethod
    def measured_model_error(
        cls, *, samples: list[Self], observation_rate: float
    ) -> ModelError:
        r"""
        :param observation_rate: How many observations arrive per second.
        :return: The model error whose variance between the start and a prediction,
            :math:`2 \sigma^2 (1 - e^{-t/\theta})` after :math:`t` with one decay time
            :math:`\theta` for both, fits the :meth:`unexplained_variance_curves` best by
            relative least squares, so that no single object sets it.
        """
        curves = cls.unexplained_variance_curves(samples=samples)
        measured = np.all(np.isfinite(curves), axis=0) & np.all(
            curves[1:] > 0.0, axis=0
        )
        lags, variances = curves[0, measured], curves[1:, measured]

        def relative_misfits(
            parameters: npt.NDArray[np.float64],
        ) -> npt.NDArray[np.float64]:
            """
            :return: The misfit of each measured variance relative to it, for the
                standard deviations then the decay time in ``parameters``.
            """
            shares = 2.0 * (1.0 - np.exp(-lags / parameters[2]))
            return (
                np.outer(parameters[:2] ** 2, shares) - variances
            ).ravel() / variances.ravel()

        position, orientation, decay_seconds = least_squares(
            relative_misfits,
            x0=[0.004, 0.01, 0.5],
            x_scale=[0.001, 0.01, 0.5],
            bounds=(0.0, np.inf),
        ).x
        return ModelError(
            standard_deviations=ObservationNoise(
                position_standard_deviation=float(position),
                orientation_standard_deviation=float(orientation),
            ),
            error_correlation=KnownErrorCorrelation(
                correlation_seconds=float(
                    1.0
                    / np.tanh(0.5 / (decay_seconds * observation_rate))
                    / observation_rate
                ),
                observation_rate=observation_rate,
            ),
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

    @classproperty
    def frame_match_distance(cls) -> float:
        """
        How close, in m, another recording's child must come to this one's first pose
        for :meth:`shares_frames_with`.
        """
        return 0.02

    @classproperty
    def frame_match_angle(cls) -> float:
        """
        How close, in rad, it must come in orientation.
        """
        return float(np.radians(3.0))

    def shares_frames_with(self, *, other: FullFit) -> bool:
        """
        :return: Whether the child of ``other``, a recording of the same joint, passes
            within :attr:`frame_match_distance` and :attr:`frame_match_angle` of this
            motion's first pose, as it does only if both recordings have their marker
            sets in the same places on the parts.
        """
        first_T_other = (
            np.linalg.inv(self.motion.observations.parent_T_child_stack[0])
            @ other.motion.observations.parent_T_child_stack
        )
        return bool(
            np.any(
                (
                    np.linalg.norm(first_T_other[:, :3, 3], axis=1)
                    < self.frame_match_distance
                )
                & (
                    Rotation.from_matrix(first_T_other[:, :3, :3]).magnitude()
                    < self.frame_match_angle
                )
            )
        )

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
class BeliefFitResult:
    """
    How well a fit with a belief predicts the handle over the rest of the motion.
    """

    condition: BeliefCondition
    """
    How the belief relates to the joint.
    """

    off_angle: float
    """
    How far an :attr:`BeliefCondition.OFF` belief is turned, in rad; zero otherwise.
    """

    off_distance: float
    """
    How far its hinge is moved, in m; zero otherwise.
    """

    prediction_errors: PredictionErrors
    """
    How well the fit predicts the handle.
    """


@dataclass(kw_only=True)
class HypothesisOutcome:
    """
    One hypothesis of a set once the motion reaches a share of its excursion, enough to
    weigh the set again under other probabilities before any observation.
    """

    is_revolute: bool
    """
    Whether its belief turns the child.
    """

    log_evidence: float
    """
    Its :attr:`ScrewMotionHypothesis.log_evidence`.
    """

    prediction_errors: PredictionErrors
    """
    How well its fit predicts the handle over the rest of the motion.
    """


@dataclass(kw_only=True)
class AlternativeOutcomes:
    """
    The alternatives all sets of a motion share, once the motion reaches a share of its
    excursion.
    """

    excursion_fraction: float
    """
    The share of the excursion.
    """

    outcomes: list[HypothesisOutcome] = field(default_factory=list)
    """
    Each alternative, in the order of :attr:`PartBoundingBox.alternative_priors`.
    """


@dataclass(kw_only=True)
class HypothesisSetShare:
    """
    The most probable hypothesis of a set once the motion reaches a share of its
    excursion.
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

    favored_probability: float
    """
    The probability of the favored belief given the observations so far.
    """

    favored: HypothesisOutcome
    """
    The favored belief's hypothesis.
    """

    spread_coverage: SpreadCoverage
    """
    How often the recorded handle lies within the spread of the set's prediction: the
    hypotheses' handle spreads weighed by their probabilities, see
    :meth:`HandleSpread.mixture`, each with its own model error.
    """


@dataclass(kw_only=True)
class HypothesisSetResult:
    """
    How a set of a favored belief and the alternatives from the part's box, updated as
    the observations arrive, predicts the handle.
    """

    favored_condition: BeliefCondition
    """
    How the favored belief relates to the joint.
    """

    off_angle: float
    """
    How far an :attr:`BeliefCondition.OFF` favored belief is turned, in rad; zero
    otherwise.
    """

    off_distance: float
    """
    How far its hinge is moved, in m; zero otherwise.
    """

    shares: list[HypothesisSetShare] = field(default_factory=list)
    """
    The most probable hypothesis at each share of the excursion.
    """

    update_seconds: list[float] = field(default_factory=list)
    """
    The time each update of the whole set took.
    """


@dataclass(kw_only=True)
class CompetingBeliefsResult:
    """
    Sets of each favored belief and the alternatives from the part's box, which all sets
    of a motion share, updated as the motion goes on.
    """

    hypothesis_sets: list[HypothesisSetResult] = field(default_factory=list)
    """
    One set per favored belief.
    """

    alternative_outcomes: list[AlternativeOutcomes] = field(default_factory=list)
    """
    The alternatives at each share of the excursion.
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
    How often the spread of the same fit with :attr:`RBODataset.tracker_noise` holds the
    recorded handle, with the correlation time estimated from its errors.
    """

    sensor_correlation_coverage: SpreadCoverage
    """
    The same with the correlation of the motion capture.
    """

    model_error_coverage: SpreadCoverage
    """
    The same with the correlation of the motion capture and the joint kind's model error
    added to the spread.
    """

    tracker_noise_prediction_errors: PredictionErrors
    """
    How well the fit without a belief, assuming the dataset's
    :attr:`RBODataset.tracker_noise` instead of the noise the full fit estimates,
    predicts the handle: the baseline of :attr:`belief_fits`.
    """

    belief_fits: list[BeliefFitResult] = field(default_factory=list)
    """
    The same fit with each belief made from another recording of the joint.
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

    competing_beliefs: CompetingBeliefsResult
    """
    Sets of each favored belief and the alternatives from the part's box, updated as the
    motion goes on; none without another recording.
    """

    model_error: ModelError
    """
    How far the joint strays from a screw motion, as the hypotheses assumed.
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

    other_recording_screw_axis_entries: npt.NDArray[np.float64] | None = None
    """
    The screw axis of the fit of another recording of the same joint whose marker frames
    match, see :meth:`FullFit.shares_frames_with`, which the beliefs are made from;
    without one, no belief is tested.
    """

    off_offsets: list[tuple[float, float]] = field(
        default_factory=lambda: [
            (float(np.radians(5.0)), 0.02),
            (float(np.radians(10.0)), 0.05),
            (float(np.radians(20.0)), 0.1),
        ]
    )
    """
    The angles in rad and distances in m by which :attr:`BeliefCondition.OFF` beliefs
    are turned and moved.
    """

    favored_probability: float = 0.5
    """
    The probability of the favored belief in a hypothesis set before any observation:
    even odds against all alternatives together.
    """

    model_error: ModelError = field(default_factory=lambda: RBODataset.model_error)
    """
    How far the joint strays from a screw motion: every hypothesis weighs the errors by
    it, and its handle spread includes it.
    """

    @classproperty
    def update_step(cls) -> int:
        """
        The observations between updates of a hypothesis set: 10 Hz at 100 Hz.
        """
        return 10

    @cached_property
    def observation_counts(self) -> list[int]:
        """
        How many observations reach each of :attr:`excursion_fractions`, at least as
        many as a fit needs.
        """
        excursion = self.full_fit.excursion
        return [
            max(
                int(np.argmax(excursion >= fraction * excursion[-1]) + 1),
                PoseObservations.required_observation_count,
            )
            for fraction in self.excursion_fractions
        ]

    def evaluate(self) -> JointMotionResult:
        """
        :return: The prediction errors of the full fit and of the partial fits.
        """
        motion = self.full_fit.motion
        handle = HandlePoint.from_motion(
            motion=motion, screw_axis_entries=self.full_fit.screw_axis_entries
        )
        excursion = self.full_fit.excursion
        counts = self.observation_counts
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
            competing_beliefs=self.competing_beliefs_result(
                handle=handle, observation_counts=counts
            ),
            model_error=self.model_error,
        )

    def partial_fit_result(
        self, *, fraction: float, observation_count: int, handle: HandlePoint
    ) -> PartialFitResult:
        """
        :return: How well the fit of the first ``observation_count`` observations, with
            the noise the full fit estimated, predicts the handle from its last one on,
            and how often the spread of that fit with the tracker's noise holds it.
        """
        stack = self.full_fit.motion.observations.parent_T_child_stack
        count = max(observation_count, PoseObservations.required_observation_count)
        start = time.perf_counter()
        fit = ScrewMotionFit.fit(
            observations=PoseObservations(parent_T_child_stack=stack[:count]),
            noise=self.full_fit.noise,
        )
        seconds = time.perf_counter() - start
        tracker_noise_fit = ScrewMotionFit.fit(
            observations=PoseObservations(parent_T_child_stack=stack[:count]),
            noise=RBODataset.tracker_noise,
        )
        coverages = [
            SpreadCoverage.from_fit(
                fit=tracker_noise_fit,
                error_correlation=error_correlation,
                parent_T_child_stack=stack,
                handle=handle,
                tracker_noise=RBODataset.tracker_noise,
                tracker_correlation=KnownErrorCorrelation.motion_capture_at_100_hz(),
                model_error=model_error,
            )
            for error_correlation, model_error in (
                (EstimatedErrorCorrelation(), ModelError.none()),
                (KnownErrorCorrelation.motion_capture_at_100_hz(), ModelError.none()),
                (
                    KnownErrorCorrelation.motion_capture_at_100_hz(),
                    self.model_error,
                ),
            )
        ]
        return PartialFitResult(
            excursion_fraction=fraction,
            observation_count=count,
            estimated_correlation_coverage=coverages[0],
            sensor_correlation_coverage=coverages[1],
            model_error_coverage=coverages[2],
            tracker_noise_prediction_errors=PredictionErrors.from_screw_axis(
                screw_axis_entries=tracker_noise_fit.screw_axis.to_np(),
                parent_T_child_stack=stack,
                start=count - 1,
                handle=handle,
            ),
            belief_fits=self.belief_fit_results(
                belief_free_fit=tracker_noise_fit, handle=handle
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
        self, *, belief_free_fit: ScrewMotionFit, handle: HandlePoint
    ) -> list[BeliefFitResult]:
        """
        :param belief_free_fit: A fit of the first observations without a belief.
        :return: How well it predicts the handle refined with each belief made from
            :attr:`other_recording_screw_axis_entries`, none without one.
        """
        if self.other_recording_screw_axis_entries is None:
            return []
        stack = self.full_fit.motion.observations.parent_T_child_stack
        results = []
        for belief, (off_angle, off_distance) in self.beliefs():
            fit = belief_free_fit.refined_with_prior(
                prior=belief.prior,
                error_correlation=KnownErrorCorrelation.motion_capture_at_100_hz(),
            )
            results.append(
                BeliefFitResult(
                    condition=belief.condition,
                    off_angle=off_angle,
                    off_distance=off_distance,
                    prediction_errors=PredictionErrors.from_screw_axis(
                        screw_axis_entries=fit.screw_axis.to_np(),
                        parent_T_child_stack=stack,
                        start=len(belief_free_fit.positions) - 1,
                        handle=handle,
                    ),
                )
            )
        return results

    @cached_property
    def part_bounding_box(self) -> PartBoundingBox:
        """
        The box around the moving part's mesh at the first observation, in the parent
        frame.
        """
        stack = self.full_fit.motion.observations.parent_T_child_stack
        return PartBoundingBox.from_points(
            points=self.full_fit.motion.joint.child_mesh.surface_points(
                count=HandlePoint.surface_point_count
            )
            @ stack[0, :3, :3].T
            + stack[0, :3, 3]
        )

    def competing_beliefs_result(
        self, *, handle: HandlePoint, observation_counts: list[int]
    ) -> CompetingBeliefsResult:
        """
        :param observation_counts: The observations up to each of
            :attr:`excursion_fractions`.
        :return: For each of :meth:`beliefs`, a set of it, favored, and the part box's
            :attr:`PartBoundingBox.alternative_priors`, updated every
            :attr:`update_step` observations, at each share; none without
            :attr:`other_recording_screw_axis_entries`.
        """
        if self.other_recording_screw_axis_entries is None:
            return CompetingBeliefsResult()
        stack = self.full_fit.motion.observations.parent_T_child_stack
        alternatives = self.part_bounding_box.alternative_priors
        beliefs = self.beliefs()
        hypotheses = [
            ScrewMotionHypothesis(
                prior=prior,
                prior_probability=probability,
                noise=RBODataset.tracker_noise,
                model_error=self.model_error,
                error_correlation=KnownErrorCorrelation.motion_capture_at_100_hz(),
            )
            for prior, probability in [
                *((belief.prior, self.favored_probability) for belief, _ in beliefs),
                *(
                    (prior, (1 - self.favored_probability) / len(alternatives))
                    for prior in alternatives
                ),
            ]
        ]
        favored_count = len(hypotheses) - len(alternatives)
        sets = [
            ScrewMotionHypotheses(hypotheses=[favored, *hypotheses[favored_count:]])
            for favored in hypotheses[:favored_count]
        ]
        result = CompetingBeliefsResult(
            hypothesis_sets=[
                HypothesisSetResult(
                    favored_condition=belief.condition,
                    off_angle=off_angle,
                    off_distance=off_distance,
                )
                for belief, (off_angle, off_distance) in beliefs
            ]
        )
        pending = list(zip(self.excursion_fractions, observation_counts))
        end = max(observation_counts)
        for count in [*range(self.update_step, end, self.update_step), end]:
            observations = PoseObservations(parent_T_child_stack=stack[:count])
            seconds = []
            for hypothesis in hypotheses:
                start = time.perf_counter()
                hypothesis.update(observations=observations)
                seconds.append(time.perf_counter() - start)
            for index, set_result in enumerate(result.hypothesis_sets):
                set_result.update_seconds.append(
                    seconds[index] + sum(seconds[favored_count:])
                )
            while pending and count >= pending[0][1]:
                fraction, _ = pending.pop(0)
                outcomes = [
                    HypothesisOutcome(
                        is_revolute=hypothesis.prior.is_revolute,
                        log_evidence=hypothesis.log_evidence,
                        prediction_errors=PredictionErrors.from_screw_axis(
                            screw_axis_entries=hypothesis.fit.screw_axis.to_np(),
                            parent_T_child_stack=stack,
                            start=count - 1,
                            handle=handle,
                        ),
                    )
                    for hypothesis in hypotheses
                ]
                spreads = [
                    self.handle_spread(
                        hypothesis=hypothesis, start=count - 1, handle=handle
                    )
                    for hypothesis in hypotheses
                ]
                result.alternative_outcomes.append(
                    AlternativeOutcomes(
                        excursion_fraction=fraction,
                        outcomes=outcomes[favored_count:],
                    )
                )
                for index, (hypothesis_set, set_result) in enumerate(
                    zip(sets, result.hypothesis_sets)
                ):
                    members = [index, *range(favored_count, len(hypotheses))]
                    probabilities = hypothesis_set.probabilities
                    chosen = outcomes[members[int(np.argmax(probabilities))]]
                    weighed = probabilities > 0.0
                    set_result.shares.append(
                        HypothesisSetShare(
                            excursion_fraction=fraction,
                            prediction_errors=chosen.prediction_errors,
                            is_of_the_right_kind=chosen.is_revolute
                            == (self.full_fit.motion.joint.kind == JointKind.REVOLUTE),
                            favored_probability=float(probabilities[0]),
                            favored=outcomes[index],
                            spread_coverage=SpreadCoverage.from_spread(
                                spread=HandleSpread.mixture(
                                    spreads=[
                                        spreads[member]
                                        for member, is_weighed in zip(members, weighed)
                                        if is_weighed
                                    ],
                                    probabilities=probabilities[weighed],
                                ),
                                parent_T_child_stack=stack,
                                start=count - 1,
                                handle=handle,
                            ),
                        )
                    )
        return result

    def handle_spread(
        self, *, hypothesis: ScrewMotionHypothesis, start: int, handle: HandlePoint
    ) -> HandleSpread | None:
        """
        :param start: The last observation the hypothesis saw.
        :return: Its handle spread with its model error, none where its posterior is not
            normal.
        """
        if hypothesis.screw_axis_covariance_matrix is None:
            return None
        return HandleSpread.from_screw_axis(
            screw_axis_entries=hypothesis.fit.screw_axis.to_np(),
            screw_axis_covariance=hypothesis.screw_axis_covariance_matrix,
            parent_T_child_stack=self.full_fit.motion.observations.parent_T_child_stack,
            start=start,
            handle=handle,
            tracker_noise=RBODataset.tracker_noise,
            tracker_correlation=KnownErrorCorrelation.motion_capture_at_100_hz(),
            model_error=hypothesis.model_error,
        )

    def unexplained_prediction_errors(self) -> list[UnexplainedPredictionErrors]:
        """
        :return: Those of the hypothesis of the belief from another recording, updated
            at each of :attr:`observation_counts` in turn and weighing the errors by
            :attr:`model_error`, where its posterior is normal; none without
            :attr:`other_recording_screw_axis_entries`.
        """
        if self.other_recording_screw_axis_entries is None:
            return []
        motion = self.full_fit.motion
        belief = next(
            belief
            for belief, _ in self.beliefs()
            if belief.condition == BeliefCondition.OTHER_RECORDING
        )
        hypothesis = ScrewMotionHypothesis(
            prior=belief.prior,
            prior_probability=1.0,
            noise=RBODataset.tracker_noise,
            model_error=self.model_error,
            error_correlation=KnownErrorCorrelation.motion_capture_at_100_hz(),
        )
        samples = []
        for count in self.observation_counts:
            hypothesis.update(
                observations=PoseObservations(
                    parent_T_child_stack=motion.observations.parent_T_child_stack[
                        :count
                    ]
                )
            )
            if hypothesis.screw_axis_covariance_matrix is None:
                continue
            samples.append(
                UnexplainedPredictionErrors.from_screw_axis(
                    motion=motion,
                    screw_axis_entries=hypothesis.fit.screw_axis.to_np(),
                    screw_axis_covariance=hypothesis.screw_axis_covariance_matrix,
                    start=count - 1,
                    tracker_noise=RBODataset.tracker_noise,
                    tracker_correlation=KnownErrorCorrelation.motion_capture_at_100_hz(),
                )
            )
        return samples

    def beliefs(self) -> list[tuple[JointBelief, tuple[float, float]]]:
        """
        :return: The beliefs made from :attr:`other_recording_screw_axis_entries`, one
            per condition and one per :attr:`off_offsets` for
            :attr:`BeliefCondition.OFF`, each with the offset it was made with, turned
            and moved the same way whenever asked for.
        """
        motion = self.full_fit.motion
        stack = motion.observations.parent_T_child_stack
        random_numbers = np.random.default_rng(
            zlib.crc32(f"{motion.interaction.name}/{motion.joint_index}".encode())
        )
        other_entries = self.other_recording_screw_axis_entries
        handle_point = HandlePoint.from_motion(
            motion=motion, screw_axis_entries=other_entries
        ).point
        offsets = {
            BeliefCondition.OTHER_RECORDING: [(0.0, 0.0)],
            BeliefCondition.OFF: self.off_offsets,
            BeliefCondition.WRONG_KIND: [(0.0, 0.0)],
        }
        return [
            (
                JointBelief.from_other_recording(
                    condition=condition,
                    kind=motion.joint.kind,
                    screw_axis_entries=other_entries,
                    handle_point=stack[0, :3, :3] @ handle_point + stack[0, :3, 3],
                    bounding_box=self.part_bounding_box,
                    off_angle=off_angle,
                    off_distance=off_distance,
                    random_numbers=random_numbers,
                ),
                (off_angle, off_distance),
            )
            for condition in BeliefCondition
            for off_angle, off_distance in offsets[condition]
        ]
