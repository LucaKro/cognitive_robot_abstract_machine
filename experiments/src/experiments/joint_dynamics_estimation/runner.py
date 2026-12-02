"""
Runs the joint dynamics experiment on simulated parts, writes the results as JSON and
prints a summary table.

Usage: ``python -m experiments.joint_dynamics_estimation.runner --output results.json``
"""

from __future__ import annotations

# %% Imports
import argparse
import json
from pathlib import Path

from experiments.joint_dynamics_estimation.evaluation import (
    ComparedParameter,
    ExperimentResults,
    JointDynamicsExperiment,
)
from krrood.adapters.json_serializer import to_json


# %% Summary table
def summary_table(*, results: ExperimentResults) -> str:
    """
    :param results: The results of a run.
    :return: A Markdown table with, per kind of part, the median relative errors and
        the coverage of the stated and the widened standard deviations.
    """
    names = ", ".join(parameter.value for parameter in ComparedParameter)
    rows = [
        f"| Part | Parts | Median relative error ({names}) | 68 % coverage, stated "
        f"| 68 % coverage, widened | 95 % coverage, widened |",
        "|---|---|---|---|---|---|",
    ]
    for summary in results.summaries:
        rows.append(
            f"| {summary.kind.value} | {summary.part_count} | "
            + ", ".join(f"{error:.1%}" for error in summary.median_relative_errors)
            + " | "
            + " | ".join(
                ", ".join(f"{share:.2f}" for share in shares)
                for shares in [
                    summary.coverage_68,
                    summary.widened_coverage_68,
                    summary.widened_coverage_95,
                ]
            )
            + " |"
        )
    factors = ", ".join(f"{factor:.2f}" for factor in results.widening.factors)
    rows.append("")
    rows.append(f"Widening factors ({names}): {factors}")
    return "\n".join(rows)


# %% Command line
def main() -> None:
    """
    Runs the experiment as the command line arguments say, writes the results and prints
    the summary.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--parts-per-kind", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    arguments = parser.parse_args()
    results = JointDynamicsExperiment(
        parts_per_kind=arguments.parts_per_kind, seed=arguments.seed
    ).run()
    arguments.output.write_text(json.dumps(to_json(results)))
    print(summary_table(results=results))


if __name__ == "__main__":
    main()
