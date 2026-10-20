"""Import the installed validation engine without changing its source or contract."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

from support import require


def load_runtime(legacy_dir):
    folder = Path(legacy_dir).resolve()
    for name in ("common_io", "model_backends", "benchmark", "replay_reports"):
        require((folder / (name + ".py")).is_file(), "Missing installed validation module: " + str(folder / name))
        if name in sys.modules:
            require(Path(sys.modules[name].__file__).resolve().parent == folder,
                    "Another validation engine is already imported: " + name)
    sys.path.insert(0, str(folder)) if str(folder) not in sys.path else None
    modules = {name: importlib.import_module(name) for name in
               ("common_io", "model_backends", "benchmark", "replay_reports")}
    return SimpleNamespace(common=modules["common_io"], backend=modules["model_backends"],
                           benchmark=modules["benchmark"], replay=modules["replay_reports"])
