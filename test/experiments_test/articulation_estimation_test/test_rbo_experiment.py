"""
Tests of the RBO articulation estimation experiment on a small synthetic dataset written
in the dataset's own layout, with the downloads mocked.
"""

from __future__ import annotations

# %% Imports
import csv
import io
import tarfile
from dataclasses import dataclass, field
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
    ScrewModelError,
    SpreadCoverage,
    StillStretch,
)
from experiments.articulation_estimation.beliefs import BeliefCondition, FakedBelief
from experiments.articulation_estimation.runner import RBOExperiment
from semantic_digital_twin.articulation_estimation.fits import ScrewMotionFit
from semantic_digital_twin.articulation_estimation.observations import (
    ObservationNoise,
    PoseObservations,
)
from semantic_digital_twin.articulation_estimation.uncertainty import (
    EstimatedErrorCorrelation,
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
            ):
                assert 0.0 <= coverage.inner_share <= coverage.outer_share <= 1.0
            assert len(partial_fit.belief_fits) == 3 * 4
            for belief_fit in partial_fit.belief_fits:
                if belief_fit.condition == BeliefCondition.RIGHT:
                    assert belief_fit.prediction_errors.median_meters < 0.01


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
    )

    assert 0.5 < coverage.inner_share < 0.85
    assert coverage.outer_share > 0.85


def test_model_error_is_its_floor_at_the_last_fitted_pose_and_grows_with_travel():
    """
    The model error's variance is its floor squared plus the squared share of the
    distance the handle travelled past the last fitted pose, the same in every
    direction.
    """
    model_error = ScrewModelError(floor_standard_deviation=0.001, travel_share=0.1)

    covariances = model_error.covariances(travel_distances=np.array([0.0, 0.2]))

    assert_allclose(covariances[0], 0.001**2 * np.eye(3))
    assert_allclose(covariances[1], (0.001**2 + 0.02**2) * np.eye(3))


# %% Faked beliefs
def belief_of(*, joint: SyntheticJoint, condition: BeliefCondition) -> FakedBelief:
    """
    :return: The belief of ``condition`` about ``joint``, made from its true screw axis,
        with its handle at (0.2, 0.3, 0.1) in the parent frame.
    """
    return FakedBelief.from_screw_axis(
        condition=condition,
        kind=joint.kind,
        screw_axis_entries=joint.screw_axis_entries,
        handle_point=np.array([0.2, 0.3, 0.1]),
        random_numbers=np.random.default_rng(10),
    )


@pytest.mark.parametrize(
    "joint", [revolute_joint(), prismatic_joint()], ids=["revolute", "prismatic"]
)
def test_a_right_belief_costs_nothing_at_the_true_axis(joint: SyntheticJoint):
    """
    A right belief is made from the axis it is about.
    """
    belief = belief_of(joint=joint, condition=BeliefCondition.RIGHT)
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
    A belief that is off points :attr:`FakedBelief.off_angle` away from the true one.
    """
    right = belief_of(joint=joint, condition=BeliefCondition.RIGHT).prior.direction
    off = belief_of(joint=joint, condition=BeliefCondition.OFF).prior.direction
    assert np.arccos(np.clip(right @ off, -1.0, 1.0)) == pytest.approx(
        FakedBelief.off_angle, abs=1e-9
    )


@pytest.mark.parametrize(
    "joint", [revolute_joint(), prismatic_joint()], ids=["revolute", "prismatic"]
)
def test_a_wrong_belief_starts_the_handle_the_same_way(joint: SyntheticJoint):
    """
    A belief of the wrong kind moves the handle at first as the true joint does.
    """
    handle_point = np.array([0.2, 0.3, 0.1])
    wrong = belief_of(joint=joint, condition=BeliefCondition.WRONG_KIND).prior
    assert wrong.is_revolute is (joint.kind == JointKind.PRISMATIC)
    true_velocity = joint.screw_axis_entries[3:] + np.cross(
        joint.screw_axis_entries[:3], handle_point
    )
    entries = wrong.screw_axis_entries
    wrong_velocity = entries[3:] + np.cross(entries[:3], handle_point)
    assert abs(true_velocity @ wrong_velocity) / (
        np.linalg.norm(true_velocity) * np.linalg.norm(wrong_velocity)
    ) == pytest.approx(1.0, abs=1e-9)
