"""Access the shared generator without requiring River's unrelated SEA code."""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path
from typing import Any, Callable


def load_unsupervised_generator() -> Callable[..., tuple[Any, Any, Any, Any]]:
    """Import the shared generator, stubbing only the unused River import if absent.

    ``river_impl.py`` imports River at module load time for its separate SEA
    generator. This branch uses only ``make_stream_unsup``. When River is not
    installed, a temporary import stub lets Python load the unchanged shared
    file; calling the SEA generator in that environment will still be unsupported.
    """
    project_root = Path(__file__).resolve().parents[1]
    root_text = str(project_root)
    if root_text not in sys.path:
        sys.path.insert(0, root_text)

    injected: list[str] = []
    if importlib.util.find_spec("river") is None:
        river = types.ModuleType("river")
        datasets = types.ModuleType("river.datasets")
        datasets.synth = types.SimpleNamespace()
        river.datasets = datasets  # type: ignore[attr-defined]
        sys.modules["river"] = river
        sys.modules["river.datasets"] = datasets
        injected = ["river.datasets", "river"]
    if importlib.util.find_spec("matplotlib") is None:
        matplotlib = types.ModuleType("matplotlib")
        pyplot = types.ModuleType("matplotlib.pyplot")
        matplotlib.pyplot = pyplot  # type: ignore[attr-defined]
        sys.modules["matplotlib"] = matplotlib
        sys.modules["matplotlib.pyplot"] = pyplot
        injected = ["matplotlib.pyplot", "matplotlib", *injected]
    try:
        module = importlib.import_module("river_impl")
    finally:
        for module_name in injected:
            sys.modules.pop(module_name, None)
    return module.make_stream_unsup
