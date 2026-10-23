"""Read-only bridge to the installed validation/M1 engines; no source migrations."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from followup_common import require

sys.dont_write_bytecode = True


def _import_from(folder, names):
    folder = Path(folder).resolve()
    for name in names:
        require((folder / (name + ".py")).is_file(), "Missing installed module: " + str(folder / name))
        if name in sys.modules:
            require(Path(sys.modules[name].__file__).resolve().parent == folder,
                    "A different installed module is already imported: " + name)
    sys.path.insert(0, str(folder)) if str(folder) not in sys.path else None
    return {name: importlib.import_module(name) for name in names}


def load_next(next_dir):
    return _import_from(next_dir, ("support", "legacy_runtime", "backup_models", "model_scoring"))


def server_context(source_run, legacy_dir, m1_run=None, next_dir=None):
    """Return the real frozen context. Paths are explicit and are never rewritten."""
    source_run, legacy_dir = Path(source_run).resolve(), Path(legacy_dir).resolve()
    modules = _import_from(legacy_dir, ("common_io", "model_backends", "benchmark", "replay_reports"))
    from types import SimpleNamespace
    runtime = SimpleNamespace(common=modules["common_io"], backend=modules["model_backends"],
                              benchmark=modules["benchmark"], replay=modules["replay_reports"])
    original = runtime.common.load_contract(source_run)
    keys, candidates, targets, mapped, ledger, old = runtime.common.context(original)
    data = dict(source_run=str(source_run), runtime=runtime, original=original, keys=keys,
                candidates=candidates, targets=targets, mapped=mapped, ledger=ledger, old=old)
    if m1_run is not None:
        require(next_dir is not None, "The unchanged installed M1 code path is required")
        api = load_next(next_dir)
        contract, _ = api["backup_models"].load_contract(m1_run)
        require(Path(contract["parent"]).resolve() == source_run, "M1 belongs to a different frozen source run")
        require(Path(contract["legacy_dir"]).resolve() == legacy_dir, "M1 belongs to a different validation engine")
        models, fit = api["backup_models"].load_models(m1_run, contract)
        data.update(models=models, fit=fit, m1_contract=contract, m1_api=api)
    return data


def read_group_window(data, anchor, groups):
    """Read only required ONU rows, keeping the same T-24h through T-15m window.

    Candidate affected/controls values are global cache row indices. Returned
    candidate copies use local indices; the originals are never mutated.
    """
    anchor = pd.Timestamp(anchor)
    common = data["runtime"].common
    status, problems, stamps = common.window_status(data["source_run"], anchor)
    require(status == "ready", "Incomplete window: " + "; ".join(problems))
    n = int(data["original"]["n_onus"])
    raw_indices = [i for group in groups for key in ("affected", "controls") for i in group[key]]
    require(all(isinstance(i, (int, np.integer)) and 0 <= int(i) < n for i in raw_indices),
            "Candidate ONU members must be global integer cache indices")
    indices = np.asarray(sorted(set(int(i) for i in raw_indices)), dtype=np.int64)
    local = {int(v): i for i, v in enumerate(indices)}
    compact = [dict(g, affected=[local[int(i)] for i in g["affected"]],
                    controls=[local[int(i)] for i in g["controls"]]) for g in groups]
    times = pd.date_range(anchor - pd.Timedelta(hours=24), periods=96, freq="15min")
    days = times.strftime("%Y-%m-%d")
    offline = np.empty((len(indices), 96), dtype=np.float64)
    present = np.empty((len(indices), 96), dtype=np.uint8)
    for day, stamp in stamps.items():
        positions = np.flatnonzero(days == day)
        slots = ((times[positions].hour * 60 + times[positions].minute) // 15).to_numpy()
        folder = Path(stamp["folder"])
        values, seen = [np.load(folder / filename, mmap_mode="r") for filename in ("offline.npy", "present.npy")]
        require(values.shape == (n, 96) and seen.shape == (n, 96), "Cache array dimensions changed")
        offline[:, positions] = values[np.ix_(indices, slots)]
        present[:, positions] = seen[np.ix_(indices, slots)]
    require(stamps == common.window_status(data["source_run"], anchor)[2], "Cache changed while reading")
    return offline, present, compact, stamps


def feature_rows(data, anchor, groups, batch_size=2048):
    """Return actual existing availability features for a small group cohort."""
    offline, present, compact, stamps = read_group_window(data, anchor, groups)
    iterator = data["runtime"].common.FEATURES.iter_features
    frames = list(iterator(offline, present, compact, batch_size=batch_size))
    require(bool(frames), "Feature engine returned no cohort rows")
    frame = pd.concat(frames, ignore_index=True)
    require(not frame.object_id.duplicated().any() and set(frame.object_id) == {g["object_id"] for g in groups},
            "Cohort feature identities changed")
    return frame, stamps
