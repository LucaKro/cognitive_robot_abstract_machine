"""
Runs the screw motion fit on the joint motions of the RBO dataset and writes the results
as JSON.

A rerun reuses the files already downloaded.
"""

from __future__ import annotations

# %% imports
import argparse
import json
import zlib
from dataclasses import dataclass, field, replace
from multiprocessing import Pool
from multiprocessing.pool import Pool as ProcessPool
from pathlib import Path

import numpy as np
import numpy.typing as npt

from experiments.articulation_estimation.rbo_dataset import (
    Interaction,
    JointKind,
    RBODataset,
)
from experiments.articulation_estimation.evaluation import (
    FullFit,
    JointEvaluation,
    JointMotionResult,
    UnexplainedPredictionErrors,
)
from krrood.adapters.json_serializer import to_json
from krrood.patterns.called_positionally import called_positionally
from semantic_digital_twin.articulation_estimation.observations import ObservationNoise
from semantic_digital_twin.articulation_estimation.uncertainty import (
    ModelError,
    KnownErrorCorrelation,
)


# %% the experiment


@dataclass(kw_only=True)
class RBOExperiment:
    """
    Fits every joint motion of the chosen objects, then evaluates each by how well its
    fits predict the motion of its handle.
    """

    dataset: RBODataset
    """
    The dataset.
    """

    object_names: list[str] | None = None
    """
    The objects to evaluate, or all of them.
    """

    process_count: int = 4
    """
    How many processes fit at once.
    """

    smallest_excursion: dict[JointKind, float] = field(
        default_factory=lambda: {
            JointKind.REVOLUTE: float(np.radians(15.0)),
            JointKind.PRISMATIC: 0.05,
        }
    )
    """
    The excursion, in radians or meters, below which a joint motion is left out: a part
    that barely moved shows little of its axis.
    """

    initial_noise: ObservationNoise = field(
        default_factory=lambda: ObservationNoise(
            position_standard_deviation=1e-3, orientation_standard_deviation=5e-3
        )
    )
    """
    The noise assumed for the first fit of each motion, before it is estimated.
    """

    tasks_per_process: int = 20
    """
    How many motions a process evaluates before a fresh one replaces it, so that the
    memory its fits leave behind is freed.
    """

    model_error_pass_count: int = 3
    """
    How often :meth:`held_out_model_errors` measures the model error again with the one
    measured last, starting from :attr:`RBODataset.model_error`: the spread of the axis
    that the unexplained errors exclude depends on it.
    """

    def run(self) -> list[JointMotionResult]:
        """
        :return: The evaluation of every joint motion that moved far enough and whose
            child mesh lies where the recording has the part, see
            :attr:`FullFit.mesh_matches_recording`.
        """
        interactions = [
            interaction
            for interaction in self.dataset.interactions
            if self.object_names is None or interaction.object_name in self.object_names
        ]
        with Pool(self.process_count, maxtasksperchild=self.tasks_per_process) as pool:
            full_fits = [
                fit
                for fits in pool.imap_unordered(self.full_fits, interactions)
                for fit in fits
            ]
        moved = [
            fit
            for fit in full_fits
            if fit.excursion[-1] >= self.smallest_excursion[fit.motion.joint.kind]
        ]
        evaluations = [
            JointEvaluation(
                full_fit=fit,
                other_recording_screw_axis_entries=self.other_recording_screw_axis_entries(
                    fit=fit, fits=moved
                ),
            )
            for fit in moved
            if fit.mesh_matches_recording
        ]
        with Pool(self.process_count, maxtasksperchild=self.tasks_per_process) as pool:
            model_errors = self.held_out_model_errors(
                evaluations=evaluations, pool=pool
            )
            return list(
                pool.imap_unordered(
                    JointEvaluation.evaluate,
                    [
                        replace(
                            evaluation,
                            model_error=model_errors[
                                evaluation.full_fit.motion.interaction.object_name
                            ],
                        )
                        for evaluation in evaluations
                    ],
                )
            )

    def held_out_model_errors(
        self, *, evaluations: list[JointEvaluation], pool: ProcessPool
    ) -> dict[str, ModelError]:
        """
        :return: For each object of ``evaluations``, the model error measured from the
            :meth:`JointEvaluation.unexplained_prediction_errors` of the other objects,
            after :attr:`model_error_pass_count` passes over all of them;
            :attr:`RBODataset.model_error` where there is no other object.
        """
        observation_rate = (
            KnownErrorCorrelation.motion_capture_at_100_hz().observation_rate
        )
        model_error = RBODataset.model_error
        samples = []
        for _ in range(self.model_error_pass_count):
            samples = [
                sample
                for motion_samples in pool.imap_unordered(
                    JointEvaluation.unexplained_prediction_errors,
                    [
                        replace(evaluation, model_error=model_error)
                        for evaluation in evaluations
                    ],
                )
                for sample in motion_samples
            ]
            model_error = UnexplainedPredictionErrors.measured_model_error(
                samples=samples, observation_rate=observation_rate
            )
        held_out = {}
        for object_name in {
            evaluation.full_fit.motion.interaction.object_name
            for evaluation in evaluations
        }:
            others = [sample for sample in samples if sample.object_name != object_name]
            held_out[object_name] = (
                UnexplainedPredictionErrors.measured_model_error(
                    samples=others, observation_rate=observation_rate
                )
                if others
                else RBODataset.model_error
            )
        return held_out

    @classmethod
    def other_recording_screw_axis_entries(
        cls, *, fit: FullFit, fits: list[FullFit]
    ) -> npt.NDArray[np.float64] | None:
        """
        :return: The screw axis of one of ``fits`` of another recording of the same
            joint that :meth:`FullFit.shares_frames_with` ``fit``, drawn the same way
            whenever asked for, or none if there is none.
        """
        motion = fit.motion
        candidates = [
            other
            for other in sorted(fits, key=lambda other: other.motion.interaction.name)
            if other.motion.interaction.object_name == motion.interaction.object_name
            and other.motion.joint_index == motion.joint_index
            and other.motion.interaction.name != motion.interaction.name
            and fit.shares_frames_with(other=other)
        ]
        if not candidates:
            return None
        random_numbers = np.random.default_rng(
            zlib.crc32(f"{motion.interaction.name}/{motion.joint_index}".encode())
        )
        return candidates[random_numbers.integers(len(candidates))].screw_axis_entries

    @called_positionally
    def full_fits(self, interaction: Interaction) -> list[FullFit]:
        """
        :return: The full fit of each joint motion of the interaction.
        """
        return [
            FullFit.from_motion(motion=motion, initial_noise=self.initial_noise)
            for motion in self.dataset.joint_motions(interaction=interaction)
        ]


# %% command line


def main() -> None:
    """
    Runs the experiment as the command line arguments say and writes the results.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--objects", nargs="*")
    parser.add_argument("--processes", type=int, default=4)
    arguments = parser.parse_args()
    results = RBOExperiment(
        dataset=RBODataset(directory=arguments.directory),
        object_names=arguments.objects,
        process_count=arguments.processes,
    ).run()
    arguments.output.write_text(json.dumps(to_json(results)))


if __name__ == "__main__":
    main()
