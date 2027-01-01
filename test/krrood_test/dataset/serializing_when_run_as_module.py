"""
A module that serializes an instance of a class of its own when run with ``python -m``.

It prints the JSON, and fails when reading the JSON back in the same run does not give an
equal instance of its own class.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from krrood.adapters.json_serializer import from_json, to_json

# %% the serialized class


@dataclass(kw_only=True)
class RecordOfARun:
    """
    Something a run writes down.
    """

    run_number: int = 1
    """
    Which run wrote it.
    """


# %% running


def main() -> None:
    """
    Print a record as JSON after reading it back.

    :raises SystemExit: If the record read back differs from the one written.
    """
    record = RecordOfARun()
    written = to_json(record)
    if from_json(written) != record:
        raise SystemExit("The record read back differs from the one written.")
    print(json.dumps(written))


if __name__ == "__main__":
    main()
