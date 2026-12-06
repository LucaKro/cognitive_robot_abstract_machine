"""
#204 with the debiased residual model error.

argv: evaluations.pkl out.json
"""

from __future__ import annotations

import json, pickle, sys
from multiprocessing import Pool
from krrood.adapters.json_serializer import to_json
from experiments.articulation_estimation.evaluation import JointEvaluation
from semantic_digital_twin.articulation_estimation.observations import ObservationNoise
from semantic_digital_twin.articulation_estimation.uncertainty import (
    KnownErrorCorrelation,
    ModelError,
)

DEBIASED = ModelError(
    standard_deviations=ObservationNoise(
        position_standard_deviation=0.00105, orientation_standard_deviation=0.014
    ),
    error_correlation=KnownErrorCorrelation(
        correlation_seconds=1.45, observation_rate=100.0
    ),
)
if __name__ == "__main__":
    evaluations = [
        JointEvaluation(
            full_fit=e.full_fit,
            other_recording_screw_axis_entries=e.other_recording_screw_axis_entries,
            model_error=DEBIASED,
        )
        for e in pickle.load(open(sys.argv[1], "rb"))
    ]
    with Pool(3, maxtasksperchild=20) as pool:
        results = list(pool.imap_unordered(JointEvaluation.evaluate, evaluations))
    open(sys.argv[2], "w").write(json.dumps(to_json(results)))
    print(len(results), "results")
