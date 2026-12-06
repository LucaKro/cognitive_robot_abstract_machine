"""
Tests of the RBO articulation estimation experiment on a small synthetic dataset written
in the dataset's own layout, with the downloads mocked.
"""

from __future__ import annotations

# %% Imports
import csv
import io
import tarfile
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
import trimesh
import yaml
from numpy.testing import assert_allclose
from scipy.spatial.transform import RigidTransform, Rotation

from experiments.articulation_estimation import rbo_dataset
from experiments.articulation_estimation.rbo_dataset import (
    DatasetDirectory,
    DatasetFileName,
    InteractionIndexColumn,
    JointKind,
    PoseField,
    RBODataset,
    RecordFileTemplate,
    RigidBodyPosesColumn,
)
from experiments.articulation_estimation.evaluation import (
    FullFit,
    HandlePoint,
    PredictionErrors,
    HandleSpread,
    SpreadCoverage,
    StillStretch,
    UnexplainedPredictionErrors,
)
from experiments.articulation_estimation.beliefs import (
    BeliefCondition,
    BeliefSpreads,
    JointBelief,
    PartBoundingBox,
)
from experiments.articulation_estimation.runner import RBOExperiment
from semantic_digital_twin.articulation_estimation.fits import ScrewMotionFit
from semantic_digital_twin.articulation_estimation.observations import (
    ObservationNoise,
    PoseObservations,
)
from semantic_digital_twin.articulation_estimation.uncertainty import (
    EstimatedErrorCorrelation,
    KnownErrorCorrelation,
    ModelError,
)


# %% A synthetic dataset
@dataclass(kw_only=True)
class SyntheticJoint:
    """
    A joint between two marker sets, moved through known positions and recorded in the
    layout of the RBO dataset.
    """

    kind: JointKind
    """
    The kind of the joint.
    """

    screw_axis_entries: npt.NDArray[np.float64]
    """
    The rotation and then the translation per unit of position, in the parent's frame.
    """

    positions: npt.NDArray[np.float64]
    """
    The position at each row of the recording.
    """

    parent_marker_set: int = 3
    """
    The identifier of the parent's marker set.
    """

    child_marker_set: int = 7
    """
    The identifier of the child's marker set.
    """

    world_T_parent: npt.NDArray[np.float64] = field(
        default_factory=lambda: RigidTransform.from_exp_coords(
            [0.1, -0.2, 0.3, 1.0, 0.5, 0.8]
        ).as_matrix()
    )
    """
    Where the parent stands in the motion capture frame.
    """

    reference_parent_T_child: npt.NDArray[np.float64] = field(
        default_factory=lambda: RigidTransform.from_exp_coords(
            [0.0, 0.2, -0.1, 0.4, 0.1, 0.0]
        ).as_matrix()
    )
    """
    The pose of the child at position zero.
    """

    @property
    def parent_T_child_stack(self) -> npt.NDArray[np.float64]:
        """
        The true pose of the child at each row.
        """
        return (
            RigidTransform.from_exp_coords(
                np.outer(self.positions, self.screw_axis_entries)
            ).as_matrix()
            @ self.reference_parent_T_child
        )

    def write_rigid_body_poses(
        self, *, path: Path, noise: ObservationNoise, seed: int, missing_row: int
    ) -> None:
        """
        Writes the recording with the marker sets in alternating slots, the child's
        missing in ``missing_row``, and each pose disturbed by ``noise``.
        """
        random_numbers = np.random.default_rng(seed)
        world_T_child = self.world_T_parent @ self.parent_T_child_stack
        world_T_child[:, :3, 3] += random_numbers.normal(
            scale=noise.position_standard_deviation, size=(len(self.positions), 3)
        )
        world_T_child[:, :3, :3] = (
            Rotation.from_matrix(world_T_child[:, :3, :3])
            * Rotation.from_rotvec(
                random_numbers.normal(
                    scale=noise.orientation_standard_deviation,
                    size=(len(self.positions), 3),
                )
            )
        ).as_matrix()
        header = [RigidBodyPosesColumn.TIME] + [
            column
            for slot in (0, 1)
            for column in [RigidBodyPosesColumn.MARKER_SET_IDENTIFIER.format(slot=slot)]
            + [
                RigidBodyPosesColumn.MARKER_SET_POSE.format(
                    slot=slot, pose_field=pose_field
                )
                for pose_field in PoseField
            ]
        ]
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(header)
            for row_index, world_T_child_pose in enumerate(world_T_child):
                marker_sets = [
                    (self.parent_marker_set, self.world_T_parent),
                    (self.child_marker_set, world_T_child_pose),
                ]
                if row_index % 2:
                    marker_sets.reverse()
                row = [str(1_000_000_000 + 10_000_000 * row_index)]
                for marker_set, pose in marker_sets:
                    if marker_set == self.child_marker_set and row_index == missing_row:
                        row += [""] * (1 + len(PoseField))
                        continue
                    row += [str(marker_set)] + [
                        repr(float(value))
                        for value in np.concatenate(
                            [pose[:3, 3], Rotation.from_matrix(pose[:3, :3]).as_quat()]
                        )
                    ]
                writer.writerow(row)


@dataclass(kw_only=True)
class SyntheticDataset:
    """
    Recordings of one object with one joint, written to a directory in the dataset's
    layout.
    """

    directory: Path
    """
    The dataset's directory.
    """

    joint: SyntheticJoint
    """
    The object's joint.
    """

    object_name: str = "door"
    """
    The object's name.
    """

    recording_date: str = "2020-01-01"
    """
    The day of all recordings.
    """

    noise: ObservationNoise = field(
        default_factory=lambda: ObservationNoise(
            position_standard_deviation=5e-4, orientation_standard_deviation=2e-3
        )
    )
    """
    The noise of the recorded poses.
    """

    missing_row: int = 5
    """
    The row in which the child's marker set was not seen.
    """

    def interaction_names(self, *, count: int) -> list[str]:
        """
        :return: The names of ``count`` recordings.
        """
        return [f"{self.object_name}{index:02d}" for index in range(1, count + 1)]

    def write(self, *, interaction_count: int) -> RBODataset:
        """
        :return: The dataset with ``interaction_count`` recordings of the joint, each with
            its own noise.
        """
        with (self.directory / DatasetFileName.INTERACTION_INDEX).open(
            "w", newline=""
        ) as file:
            writer = csv.DictWriter(file, fieldnames=list(InteractionIndexColumn))
            writer.writeheader()
            for name in self.interaction_names(count=interaction_count):
                writer.writerow(
                    {
                        InteractionIndexColumn.NAME: name,
                        InteractionIndexColumn.OBJECT: self.object_name,
                        InteractionIndexColumn.RECORDING_DATE: self.recording_date,
                    }
                )
        configuration = (
            self.directory
            / DatasetDirectory.MODELS
            / self.object_name
            / RecordFileTemplate.MODEL_CONFIGURATION_DIRECTORY.format(
                recording_date=self.recording_date
            )
            / f"{self.object_name}_in.yaml"
        )
        configuration.parent.mkdir(parents=True)
        configuration.write_text(yaml.safe_dump(self.model_contents))
        mesh = self.directory / DatasetDirectory.MODELS / self.mesh_path
        mesh.parent.mkdir(parents=True)
        trimesh.creation.box(extents=self.part_extents).export(mesh)
        for seed, name in enumerate(self.interaction_names(count=interaction_count)):
            self.joint.write_rigid_body_poses(
                path=self.directory
                / DatasetDirectory.INTERACTIONS
                / name
                / DatasetFileName.RIGID_BODY_POSES,
                noise=self.noise,
                seed=seed,
                missing_row=self.missing_row,
            )
        return RBODataset(directory=self.directory)

    part_extents: tuple[float, float, float] = (0.4, 0.05, 0.3)
    """
    The size of the box that is the mesh of both parts, centred on their marker sets.
    """

    @property
    def mesh_path(self) -> str:
        """
        The mesh of both parts, relative to the models directory.
        """
        return f"{self.object_name}/meshes/part.obj"

    @property
    def model_contents(self) -> dict[str, object]:
        """
        The object model as its configuration file holds it.
        """
        identity = "<origin xyz='0 0 0' rpy='0 0 0'/>"
        return {
            "link_name_prefix": "rb",
            "link_ids": {
                self.joint.parent_marker_set: "0",
                self.joint.child_marker_set: "1",
            },
            "joints": [
                {
                    "rb1_id": self.joint.parent_marker_set,
                    "rb2_id": self.joint.child_marker_set,
                    "type": str(self.joint.kind),
                }
            ],
            "meshes": {"rb0": self.mesh_path, "rb1": self.mesh_path},
            "mesh_poses": {"rb0": identity, "rb1": identity},
        }


def revolute_joint() -> SyntheticJoint:
    """
    :return: A door turning 1.2 rad about a vertical axis 0.3 m from the parent's origin.
    """
    return SyntheticJoint(
        kind=JointKind.REVOLUTE,
        screw_axis_entries=np.array([0.0, 0.0, 1.0, 0.0, -0.3, 0.0]),
        positions=np.linspace(0.0, 1.2, 120),
    )


def prismatic_joint() -> SyntheticJoint:
    """
    :return: A drawer sliding 0.3 m.
    """
    return SyntheticJoint(
        kind=JointKind.PRISMATIC,
        screw_axis_entries=np.array([0.0, 0.0, 0.0, 0.6, 0.8, 0.0]),
        positions=np.linspace(0.0, 0.3, 120),
    )


# %% Reading the dataset
def test_joint_motion_reads_each_row_by_marker_set_identifier(tmp_path: Path):
    """
    The marker sets swap slots from row to row, and a row without the child is left out:

    the poses read are the true ones.
    """
    synthetic = SyntheticDataset(
        directory=tmp_path,
        joint=revolute_joint(),
        noise=ObservationNoise(
            position_standard_deviation=0.0, orientation_standard_deviation=0.0
        ),
    )
    rbo = synthetic.write(interaction_count=1)

    (motion,) = rbo.joint_motions(interaction=rbo.interactions[0])

    expected = np.delete(
        synthetic.joint.parent_T_child_stack, synthetic.missing_row, axis=0
    )
    assert_allclose(motion.observations.parent_T_child_stack, expected, atol=1e-9)
    assert motion.times[0] == 0
    assert motion.joint.kind == JointKind.REVOLUTE


# %% Downloads
@dataclass(kw_only=True)
class RecordedDownloads:
    """
    Stands in for the record's server: serves archives from memory and remembers the
    addresses asked for.
    """

    archives: dict[str, bytes]
    """
    The contents of each archive, by the name of its file in the record.
    """

    requested_urls: list[str] = field(default_factory=list)
    """
    The addresses asked for, in order.
    """

    def open_url(self, url: str) -> io.BytesIO:
        """
        :return: The archive the address names.
        """
        self.requested_urls.append(url)
        key = url.rsplit("/", 1)[1].split("?")[0]
        return io.BytesIO(self.archives[key])


def gzipped_archive(*, files: dict[str, bytes]) -> bytes:
    """
    :return: A compressed tar archive holding ``files`` by path, in order.
    """
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name, contents in files.items():
            information = tarfile.TarInfo(name=name)
            information.size = len(contents)
            archive.addfile(information, io.BytesIO(contents))
    return buffer.getvalue()


@pytest.mark.parametrize("object_name", ["door", "tripod"])
def test_download_model_unpacks_the_object_model(
    object_name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """
    The model is downloaded on first use from the record's archive of the object, whose
    name the tripod does not follow.
    """
    synthetic = SyntheticDataset(
        directory=tmp_path, joint=revolute_joint(), object_name=object_name
    )
    rbo = RBODataset(directory=tmp_path)
    key = rbo.model_archive_exceptions.get(
        object_name, RecordFileTemplate.MODEL_ARCHIVE.format(object_name=object_name)
    )
    configuration = RecordFileTemplate.MODEL_CONFIGURATION_DIRECTORY.format(
        recording_date=synthetic.recording_date
    )
    downloads = RecordedDownloads(
        archives={
            key: gzipped_archive(
                files={
                    f"{object_name}/{configuration}/{object_name}_in.yaml": yaml.safe_dump(
                        synthetic.model_contents
                    ).encode()
                }
            )
        }
    )
    monkeypatch.setattr(rbo_dataset.urllib.request, "urlopen", downloads.open_url)

    rbo.download_model(object_name=object_name)

    assert downloads.requested_urls == [rbo.file_url(key=key)]
    model_files = list((tmp_path / DatasetDirectory.MODELS / object_name).rglob("*"))
    assert [path.name for path in model_files if path.is_file()] == [
        f"{object_name}_in.yaml"
    ]


def test_download_keeps_only_the_poses_of_an_interaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """
    Of an interaction's archive only the poses of the marker sets are kept.
    """
    rbo = RBODataset(directory=tmp_path)
    poses = b"recorded poses"
    downloads = RecordedDownloads(
        archives={
            RecordFileTemplate.INTERACTION_ARCHIVE.format(
                interaction_name="door01"
            ): gzipped_archive(
                files={
                    "door01/images/0001.png": b"an image",
                    f"door01/{DatasetFileName.RIGID_BODY_POSES}": poses,
                }
            )
        }
    )
    monkeypatch.setattr(rbo_dataset.urllib.request, "urlopen", downloads.open_url)
    synthetic = SyntheticDataset(directory=tmp_path, joint=revolute_joint())
    path = tmp_path / DatasetDirectory.INTERACTIONS / "door01" / "poses.csv"

    rbo.download_rigid_body_poses(
        interaction=rbo_dataset.Interaction(
            name="door01",
            object_name=synthetic.object_name,
            recording_date=synthetic.recording_date,
        ),
        path=path,
    )

    assert path.read_bytes() == poses
    assert [entry.name for entry in path.parent.iterdir()] == [path.name]


# %% The full fit
@pytest.mark.parametrize(
    "joint, travel",
    [(revolute_joint(), 1.2), (prismatic_joint(), 0.3)],
    ids=["revolute", "prismatic"],
)
def test_excursion_ignores_an_outlier(
    joint: SyntheticJoint, travel: float, tmp_path: Path
):
    """
    A pose that jumped far away leaves the excursion at the angle turned or the distance
    slid.
    """
    rbo = SyntheticDataset(directory=tmp_path, joint=joint).write(interaction_count=1)
    (motion,) = rbo.joint_motions(interaction=rbo.interactions[0])
    motion.observations.parent_T_child_stack[60, :3, 3] += [0.5, -0.4, 0.3]

    fit = FullFit.from_motion(
        motion=motion,
        initial_noise=ObservationNoise(
            position_standard_deviation=1e-3, orientation_standard_deviation=5e-3
        ),
    )

    assert fit.excursion[-1] == pytest.approx(travel, abs=0.01)


# %% The experiment
@pytest.mark.parametrize(
    "joint", [revolute_joint(), prismatic_joint()], ids=["revolute", "prismatic"]
)
def test_experiment_recovers_a_joint_recorded_three_times(
    joint: SyntheticJoint, tmp_path: Path
):
    """
    Each of three recordings of the same joint is predicted to within the noise by its
    full fit, and its partial fits predict the rest of it.
    """
    rbo = SyntheticDataset(directory=tmp_path, joint=joint).write(interaction_count=3)

    results = RBOExperiment(dataset=rbo, process_count=1).run()

    assert len(results) == 3
    for result in results:
        assert result.kind == joint.kind
        assert result.full_fit_prediction_errors.median_meters < 0.002
        assert len(result.partial_fits) == 3
        for partial_fit in result.partial_fits:
            assert partial_fit.prediction_errors.median_meters < 0.01
            for coverage in (
                partial_fit.estimated_correlation_coverage,
                partial_fit.sensor_correlation_coverage,
                partial_fit.model_error_coverage,
            ):
                assert 0.0 <= coverage.inner_share <= coverage.outer_share <= 1.0
            assert {fit.condition for fit in partial_fit.belief_fits} == set(
                BeliefCondition
            )
            for belief_fit in partial_fit.belief_fits:
                if belief_fit.condition == BeliefCondition.OTHER_RECORDING:
                    assert belief_fit.prediction_errors.median_meters < 0.01
        competing_beliefs = result.competing_beliefs
        assert [
            (hypothesis_set.favored_condition, hypothesis_set.off_angle)
            for hypothesis_set in competing_beliefs.hypothesis_sets
        ] == [
            (belief_fit.condition, belief_fit.off_angle)
            for belief_fit in result.partial_fits[0].belief_fits
        ]
        for hypothesis_set in competing_beliefs.hypothesis_sets:
            assert len(hypothesis_set.shares) == 3
            if hypothesis_set.favored_condition == BeliefCondition.OTHER_RECORDING:
                assert hypothesis_set.shares[-1].is_of_the_right_kind
        assert [
            alternatives.excursion_fraction
            for alternatives in competing_beliefs.alternative_outcomes
        ] == [partial_fit.excursion_fraction for partial_fit in result.partial_fits]
        for alternatives in competing_beliefs.alternative_outcomes:
            assert [outcome.is_revolute for outcome in alternatives.outcomes] == [
                prior.is_revolute for prior in unit_cube_box().alternative_priors
            ]


# %% Handles and predictions
def test_handle_of_a_door_is_its_far_edge_at_mid_height(tmp_path: Path):
    """
    The handle of a turning part is the point of its surface farthest from the axis,
    away from its top and bottom.
    """
    rbo = SyntheticDataset(directory=tmp_path, joint=revolute_joint()).write(
        interaction_count=1
    )
    (motion,) = rbo.joint_motions(interaction=rbo.interactions[0])
    joint = revolute_joint()

    handle = HandlePoint.from_motion(
        motion=motion, screw_axis_entries=joint.screw_axis_entries
    )

    surface = motion.joint.child_mesh.surface_points(
        count=HandlePoint.surface_point_count
    )
    first = motion.observations.parent_T_child_stack[0]
    placed = surface @ first[:3, :3].T + first[:3, 3]
    handle_placed = first[:3, :3] @ handle.point + first[:3, 3]
    axis_point = np.array([0.3, 0.0, 0.0])
    radial = lambda points: np.linalg.norm((points - axis_point)[..., :2], axis=-1)
    assert radial(handle_placed) == pytest.approx(radial(placed).max(), abs=0.01)
    assert abs(handle_placed[2] - placed[:, 2].mean()) <= 0.25 * np.ptp(placed[:, 2])


def test_a_door_turning_at_its_edge_matches_its_mesh(tmp_path: Path):
    """
    A door whose hinge runs along its edge holds its handle within its mesh's extent.
    """
    rbo = SyntheticDataset(directory=tmp_path, joint=revolute_joint()).write(
        interaction_count=1
    )
    (motion,) = rbo.joint_motions(interaction=rbo.interactions[0])
    joint = revolute_joint()

    full_fit = FullFit(
        motion=motion,
        noise=ObservationNoise(
            position_standard_deviation=0.001, orientation_standard_deviation=0.005
        ),
        screw_axis_entries=joint.screw_axis_entries,
        positions=joint.positions,
        seconds=0.0,
    )

    assert full_fit.mesh_matches_recording


def test_a_hinge_far_from_the_mesh_does_not_match_it(tmp_path: Path):
    """
    A hinge two meters from the mesh, as a mesh placed on the wrong side of its marker
    set gives, puts the handle farther from the hinge than the mesh is long.
    """
    rbo = SyntheticDataset(directory=tmp_path, joint=revolute_joint()).write(
        interaction_count=1
    )
    (motion,) = rbo.joint_motions(interaction=rbo.interactions[0])

    full_fit = FullFit(
        motion=motion,
        noise=ObservationNoise(
            position_standard_deviation=0.001, orientation_standard_deviation=0.005
        ),
        screw_axis_entries=np.array([0.0, 0.0, 1.0, 0.0, -2.0, 0.0]),
        positions=revolute_joint().positions,
        seconds=0.0,
    )

    assert not full_fit.mesh_matches_recording


@pytest.mark.parametrize(
    "joint", [revolute_joint(), prismatic_joint()], ids=["revolute", "prismatic"]
)
def test_true_screw_axis_predicts_the_motion_exactly(joint: SyntheticJoint):
    """
    Without noise, the screw axis that moved the child predicts its handle exactly, from
    any observation on and whatever its scale.
    """
    handle = HandlePoint(point=np.array([0.2, 0.0, 0.1]))

    errors = PredictionErrors.from_screw_axis(
        screw_axis_entries=2.5 * joint.screw_axis_entries,
        parent_T_child_stack=joint.parent_T_child_stack,
        start=30,
        handle=handle,
    )

    assert errors.largest_meters == pytest.approx(0.0, abs=1e-9)


def test_a_tilted_axis_misses_the_handle_by_its_lever():
    """
    An axis tilted by an angle predicts a handle at its lever from the axis off by about
    that lever times the angle once the part has turned.
    """
    joint = revolute_joint()
    tilt = np.radians(2.0)
    tilted = joint.screw_axis_entries.copy()
    tilted[:3] = [np.sin(tilt), 0.0, np.cos(tilt)]
    tilted[3:] = -np.cross(tilted[:3], [0.3, 0.0, 0.0])

    errors = PredictionErrors.from_screw_axis(
        screw_axis_entries=tilted,
        parent_T_child_stack=joint.parent_T_child_stack,
        start=0,
        handle=HandlePoint(point=np.array([0.0, 0.0, 0.15])),
    )

    assert 0.0 < errors.median_meters < errors.largest_meters


# %% How sure a fit is
@pytest.mark.parametrize("correlation", [0.0, 0.8])
def test_still_stretch_correlation_of_autoregressive_noise(correlation: float):
    r"""
    Noise at 100 Hz, each value correlated with the one before by :math:`\phi`, stays
    correlated over :math:`(1 + \phi) / (1 - \phi)` observations of 0.01 s.
    """
    random_numbers = np.random.default_rng(8)
    noise = np.zeros((20_000, 3))
    for index in range(1, len(noise)):
        noise[index] = correlation * noise[index - 1] + random_numbers.normal(size=3)

    assert StillStretch.correlation_seconds(
        values=noise, seconds_per_observation=0.01
    ) == pytest.approx(0.01 * (1 + correlation) / (1 - correlation), rel=0.15)


def test_still_stretch_counts_slow_correlation_under_white_noise():
    r"""
    Half white noise and half noise correlated with the one before by 0.95 stays
    correlated over :math:`0.5 \cdot 39 + 0.5 = 20` observations, though its correlation
    at lag one suggests fewer than three. Means over 100 observations count all but
    :math:`2 \sum_k k \rho_k / 100 = 2 \cdot 190 / 100 = 3.8` of them.
    """
    random_numbers = np.random.default_rng(9)
    slow = np.zeros((40_000, 3))
    for index in range(1, len(slow)):
        slow[index] = 0.95 * slow[index - 1] + np.sqrt(
            1 - 0.95**2
        ) * random_numbers.normal(size=3)
    noise = np.sqrt(0.5) * slow + np.sqrt(0.5) * random_numbers.normal(size=slow.shape)

    assert StillStretch.correlation_seconds(
        values=noise, seconds_per_observation=0.01
    ) == pytest.approx(0.01 * (20 - 3.8), rel=0.1)


def test_spread_of_a_screw_motion_with_independent_noise_holds_the_handle():
    """
    For a door that turns exactly about its axis, recorded with independent noise, the
    spread of a fit of the first half of the motion holds the recorded handle about as
    often as it should.
    """
    joint = SyntheticJoint(
        kind=JointKind.REVOLUTE,
        screw_axis_entries=np.array([0.0, 0.0, 1.0, 0.0, -0.3, 0.0]),
        positions=np.linspace(0.0, 1.2, 600),
    )
    noise = ObservationNoise(
        position_standard_deviation=0.001, orientation_standard_deviation=0.005
    )
    random_numbers = np.random.default_rng(9)
    stack = joint.parent_T_child_stack
    stack[:, :3, 3] += random_numbers.normal(
        scale=noise.position_standard_deviation, size=(len(stack), 3)
    )
    stack[:, :3, :3] = (
        Rotation.from_matrix(stack[:, :3, :3])
        * Rotation.from_rotvec(
            random_numbers.normal(
                scale=noise.orientation_standard_deviation, size=(len(stack), 3)
            )
        )
    ).as_matrix()
    fit = ScrewMotionFit.fit(
        observations=PoseObservations(parent_T_child_stack=stack[:300]), noise=noise
    )

    coverage = SpreadCoverage.from_fit(
        fit=fit,
        error_correlation=EstimatedErrorCorrelation(),
        parent_T_child_stack=stack,
        handle=HandlePoint(point=np.array([0.0, 0.3, 0.0])),
        tracker_noise=noise,
        tracker_correlation=KnownErrorCorrelation(
            correlation_seconds=0.0, observation_rate=100.0
        ),
        model_error=ModelError.none(),
    )

    assert 0.5 < coverage.inner_share < 0.85
    assert coverage.outer_share > 0.85


def test_a_mixture_of_spreads_has_their_weighed_mean_and_spread_between_them():
    """
    Two equally probable predictions a centimeter either side of a point predict that
    point, with their own spread plus a centimeter's along the line between them.
    """
    own = 1e-6 * np.eye(3)[None]
    spreads = [
        HandleSpread(points=np.array([[sign * 0.01, 0.0, 0.0]]), covariances=own)
        for sign in (-1.0, 1.0)
    ]

    mixture = HandleSpread.mixture(spreads=spreads, probabilities=np.array([0.5, 0.5]))

    assert_allclose(mixture.points, [[0.0, 0.0, 0.0]], atol=1e-15)
    assert_allclose(mixture.covariances[0], own[0] + np.diag([0.01**2, 0.0, 0.0]))


def test_a_model_error_spreads_a_prediction_the_more_the_longer_after_the_start():
    """
    A prediction at the start has no model error, since it is the recorded pose; ten
    observations later the errors at the start and there, correlated by a half from one
    observation to the next, differ by twice their variance less the part they share.
    """
    joint = prismatic_joint()
    stack = joint.parent_T_child_stack
    model_error = ModelError(
        standard_deviations=ObservationNoise(
            position_standard_deviation=0.002, orientation_standard_deviation=0.0
        ),
        error_correlation=KnownErrorCorrelation(
            correlation_seconds=0.03, observation_rate=100.0
        ),
    )

    spread = HandleSpread.from_screw_axis(
        screw_axis_entries=joint.screw_axis_entries,
        screw_axis_covariance=np.zeros((6, 6)),
        parent_T_child_stack=stack,
        start=0,
        handle=HandlePoint(point=np.array([0.0, 0.3, 0.0])),
        tracker_noise=ObservationNoise(
            position_standard_deviation=0.0, orientation_standard_deviation=0.0
        ),
        tracker_correlation=KnownErrorCorrelation.motion_capture_at_100_hz(),
        model_error=model_error,
    )

    assert_allclose(spread.covariances[0], np.zeros((3, 3)), atol=1e-20)
    assert_allclose(
        spread.covariances[1],
        2.0 * (1.0 - 0.5**HandleSpread.sampling_step) * 0.002**2 * np.eye(3),
        atol=1e-20,
    )


def unexplained_errors_of(
    *, model_error: ModelError, object_name: str = "cabinet"
) -> UnexplainedPredictionErrors:
    """
    :return: The unexplained variances ``model_error`` makes, without any noise, every
        five hundredths of a second over five seconds.
    """
    lags = np.arange(0.0, 5.0, 0.005)
    shares = 2.0 * (
        1.0
        - model_error.error_correlation.correlations(
            lags=lags * model_error.error_correlation.observation_rate
        )
    )
    return UnexplainedPredictionErrors(
        object_name=object_name,
        kind=JointKind.REVOLUTE,
        lag_seconds=lags,
        position_variances=shares
        * model_error.standard_deviations.position_standard_deviation**2,
        orientation_variances=shares
        * model_error.standard_deviations.orientation_standard_deviation**2,
    )


def assert_same_model_error(*, measured: ModelError, expected: ModelError) -> None:
    """
    Asserts that ``measured`` has the numbers of ``expected``, to the percent that
    averaging a curve over ranges of lags moves them.
    """
    assert measured.error_correlation.correlation_seconds == pytest.approx(
        expected.error_correlation.correlation_seconds, rel=1e-2
    )
    assert measured.standard_deviations.position_standard_deviation == pytest.approx(
        expected.standard_deviations.position_standard_deviation, rel=1e-2
    )
    assert measured.standard_deviations.orientation_standard_deviation == (
        pytest.approx(
            expected.standard_deviations.orientation_standard_deviation, rel=1e-2
        )
    )


def test_the_measured_model_error_is_the_one_that_made_the_unexplained_errors():
    """
    Unexplained variances made by a model error without noise give back that model
    error.
    """
    measured = UnexplainedPredictionErrors.measured_model_error(
        samples=[unexplained_errors_of(model_error=RBODataset.model_error)],
        observation_rate=RBODataset.model_error.error_correlation.observation_rate,
    )

    assert_same_model_error(measured=measured, expected=RBODataset.model_error)


def test_one_object_far_off_does_not_set_the_model_error():
    """
    Of three objects, two alike and one straying ten times as far, the measured model
    error is the two alike's.
    """
    far_off = replace(
        RBODataset.model_error,
        standard_deviations=ObservationNoise(
            position_standard_deviation=0.04, orientation_standard_deviation=0.1
        ),
    )

    measured = UnexplainedPredictionErrors.measured_model_error(
        samples=[
            unexplained_errors_of(model_error=model_error, object_name=name)
            for model_error, name in (
                (RBODataset.model_error, "book"),
                (RBODataset.model_error, "laptop"),
                (far_off, "globe"),
            )
        ],
        observation_rate=RBODataset.model_error.error_correlation.observation_rate,
    )

    assert_same_model_error(measured=measured, expected=RBODataset.model_error)


# %% Beliefs from another recording
def unit_cube_box() -> PartBoundingBox:
    """
    :return: The box of the corners of a unit cube centred at the origin.
    """
    corners = np.array(
        [[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)]
    )
    return PartBoundingBox.from_points(points=corners)


def belief_of(
    *, joint: SyntheticJoint, condition: BeliefCondition, off_angle: float = 0.0
) -> JointBelief:
    """
    :return: The belief of ``condition`` made from ``joint``'s true screw axis as another
        recording's, with its handle point at (0.2, 0.3, 0.1) and a unit cube's box.
    """
    return JointBelief.from_other_recording(
        condition=condition,
        kind=joint.kind,
        screw_axis_entries=joint.screw_axis_entries,
        handle_point=np.array([0.2, 0.3, 0.1]),
        bounding_box=unit_cube_box(),
        off_angle=off_angle,
        off_distance=0.05,
        random_numbers=np.random.default_rng(10),
    )


def test_a_box_gives_a_hinge_on_each_edge_and_a_slide_along_each_axis():
    """
    A box has twelve edges to turn about and three axes to slide along; each edge
    hinge's line runs through two of its corners.
    """
    box = unit_cube_box()

    hinges = box.edge_hinges

    assert len(hinges) == 12
    assert len(box.axis_slides) == 3
    for hinge in hinges:
        entries = np.asarray(hinge.to_np(), dtype=float).ravel()[:6]
        point = np.cross(entries[:3], entries[3:])
        assert_allclose(np.abs(point[np.abs(entries[:3]) < 0.5]), 0.5, atol=1e-9)


def test_a_box_offers_its_edge_hinges_and_axis_slides_with_the_box_spreads():
    """
    The alternatives a box offers are its twelve edge hinges with the hinges' box
    spreads, then its three axis slides with the slides'.
    """
    box = unit_cube_box()

    alternatives = box.alternative_priors

    assert [prior.is_revolute for prior in alternatives] == [True] * 12 + [False] * 3
    for prior, kind in (
        (alternatives[0], JointKind.REVOLUTE),
        (alternatives[-1], JointKind.PRISMATIC),
    ):
        assert (
            prior.direction_standard_deviation
            == BeliefSpreads.bounding_box(kind=kind).direction_standard_deviation
        )


@pytest.mark.parametrize(
    "joint", [revolute_joint(), prismatic_joint()], ids=["revolute", "prismatic"]
)
def test_a_belief_from_another_recording_costs_nothing_at_its_axis(
    joint: SyntheticJoint,
):
    """
    A belief from another recording is that recording's axis, of the same kind.
    """
    belief = belief_of(joint=joint, condition=BeliefCondition.OTHER_RECORDING)

    assert belief.prior.is_revolute is (joint.kind == JointKind.REVOLUTE)
    assert belief.prior.cost(
        screw_axis_entries=joint.screw_axis_entries,
        child_point=np.array([0.2, 0.3, 0.1]),
    ) == pytest.approx(0.0, abs=1e-18)


@pytest.mark.parametrize(
    "joint", [revolute_joint(), prismatic_joint()], ids=["revolute", "prismatic"]
)
def test_a_belief_that_is_off_is_turned_by_its_angle(joint: SyntheticJoint):
    """
    A belief that is off points its angle away from the other recording's axis.
    """
    off_angle = np.radians(10.0)
    right = belief_of(
        joint=joint, condition=BeliefCondition.OTHER_RECORDING
    ).prior.direction
    off = belief_of(
        joint=joint, condition=BeliefCondition.OFF, off_angle=off_angle
    ).prior.direction

    assert np.arccos(np.clip(right @ off, -1.0, 1.0)) == pytest.approx(
        off_angle, abs=1e-9
    )


@pytest.mark.parametrize(
    "joint", [revolute_joint(), prismatic_joint()], ids=["revolute", "prismatic"]
)
def test_a_wrong_belief_is_the_box_candidate_moving_the_handle_most_alike(
    joint: SyntheticJoint,
):
    """
    A belief of the wrong kind is the candidate of the box, of the other kind, that
    starts the handle point moving most nearly as the other recording's axis does.
    """
    handle_point = np.array([0.2, 0.3, 0.1])
    entries = joint.screw_axis_entries
    velocity = entries[3:] + np.cross(entries[:3], handle_point)
    motion_direction = velocity / np.linalg.norm(velocity)
    box = unit_cube_box()
    candidates = (
        box.axis_slides if joint.kind == JointKind.REVOLUTE else box.edge_hinges
    )

    wrong = belief_of(joint=joint, condition=BeliefCondition.WRONG_KIND).prior

    assert wrong.is_revolute is (joint.kind == JointKind.PRISMATIC)
    assert JointBelief.alignment(
        screw_axis=wrong.screw_axis,
        handle_point=handle_point,
        motion_direction=motion_direction,
    ) == pytest.approx(
        max(
            JointBelief.alignment(
                screw_axis=candidate,
                handle_point=handle_point,
                motion_direction=motion_direction,
            )
            for candidate in candidates
        )
    )


def test_recordings_of_the_same_joint_share_frames_unless_a_marker_set_moved(
    tmp_path: Path,
):
    """
    Two recordings of the same door pass through each other's first pose; with the
    child's marker set 10 cm further along the door, they no longer do.
    """
    rbo = SyntheticDataset(directory=tmp_path, joint=revolute_joint()).write(
        interaction_count=2
    )
    first, second = [
        FullFit.from_motion(
            motion=rbo.joint_motions(interaction=interaction)[0],
            initial_noise=ObservationNoise(
                position_standard_deviation=0.001, orientation_standard_deviation=0.005
            ),
        )
        for interaction in rbo.interactions
    ]
    moved_stack = second.motion.observations.parent_T_child_stack.copy()
    moved_stack[:, :3, 3] += moved_stack[:, :3, 0] * 0.1
    moved = replace(
        second,
        motion=replace(
            second.motion,
            observations=PoseObservations(parent_T_child_stack=moved_stack),
        ),
    )

    assert first.shares_frames_with(other=second)
    assert not first.shares_frames_with(other=moved)


def test_the_other_recording_drawn_does_not_depend_on_the_order_of_the_fits(
    tmp_path: Path,
):
    """
    The recording a belief is taken from is drawn the same way whatever order the fits
    arrive in, as they do from processes running at once.
    """
    rbo = SyntheticDataset(directory=tmp_path, joint=revolute_joint()).write(
        interaction_count=4
    )
    fits = [
        FullFit.from_motion(
            motion=rbo.joint_motions(interaction=interaction)[0],
            initial_noise=ObservationNoise(
                position_standard_deviation=0.001, orientation_standard_deviation=0.005
            ),
        )
        for interaction in rbo.interactions
    ]

    drawn = [
        RBOExperiment.other_recording_screw_axis_entries(fit=fits[0], fits=ordered)
        for ordered in (fits, fits[::-1], [fits[2], fits[0], fits[3], fits[1]])
    ]

    for entries in drawn[1:]:
        assert_allclose(entries, drawn[0])
