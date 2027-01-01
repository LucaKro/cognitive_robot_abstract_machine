"""
The names of classes declared in a module that is run with ``python -m``.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

from krrood.adapters.json_serializer import from_json
from krrood.utils import (
    get_full_class_name,
    module_and_class_name,
    resolve_class_from_full_name,
)

from ..dataset import serializing_when_run_as_module
from ..dataset.serializing_when_run_as_module import RecordOfARun

# %% fixtures


@pytest.fixture
def class_of_the_main_module(monkeypatch: pytest.MonkeyPatch) -> type:
    """
    :return: A class of a module as ``python -m`` runs it: under the name ``__main__``,
        with the specification it is imported by.
    """
    main_module = ModuleType("__main__")
    main_module.__spec__ = serializing_when_run_as_module.__spec__
    main_module.RecordOfARun = type(
        RecordOfARun.__name__, (), {"__module__": main_module.__name__}
    )
    monkeypatch.setitem(sys.modules, main_module.__name__, main_module)
    return main_module.RecordOfARun


# %% naming and resolving


@pytest.mark.parametrize("name_class", [get_full_class_name, module_and_class_name])
def test_class_of_a_module_run_as_main_is_named_after_that_module(
    name_class, class_of_the_main_module: type
) -> None:
    assert name_class(class_of_the_main_module) == (
        f"{serializing_when_run_as_module.__name__}.{RecordOfARun.__name__}"
    )


def test_name_resolves_to_the_class_of_the_running_module(
    class_of_the_main_module: type,
) -> None:
    name = get_full_class_name(class_of_the_main_module)

    assert resolve_class_from_full_name(name) is class_of_the_main_module


def test_class_of_a_script_keeps_the_name_of_the_main_module(
    class_of_the_main_module: type, monkeypatch: pytest.MonkeyPatch
) -> None:
    main_module = sys.modules[class_of_the_main_module.__module__]
    monkeypatch.setattr(main_module, "__spec__", None)

    name = get_full_class_name(class_of_the_main_module)

    assert name == f"{main_module.__name__}.{class_of_the_main_module.__name__}"
    assert resolve_class_from_full_name(name) is class_of_the_main_module


# %% a run of its own


def test_json_of_a_module_run_as_main_is_read_by_another_process() -> None:
    module = serializing_when_run_as_module
    import_root = Path(module.__file__).parents[len(module.__name__.split(".")) - 1]

    run = subprocess.run(
        [sys.executable, "-m", module.__name__],
        cwd=import_root,
        capture_output=True,
        text=True,
    )

    assert run.returncode == 0, run.stderr
    assert from_json(json.loads(run.stdout)) == RecordOfARun()
