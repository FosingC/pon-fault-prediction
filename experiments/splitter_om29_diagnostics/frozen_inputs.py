"""Load just the published August model and the relevant read-only daily cache slices."""
from __future__ import annotations

import hashlib
import importlib.util
import io
import pickle
import platform
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from replay_evidence import PACKAGE_MANIFEST_SHA, STEP, check, digest, read_json, sha


class FrozenReader(pickle.Unpickler):
    """Only the numpy arrays and sklearn classes in the hash-pinned LR archive."""
    allowed = {
        ("numpy._core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "scalar"),
        ("numpy", "ndarray"), ("numpy", "dtype"),
        ("sklearn.pipeline", "Pipeline"), ("sklearn.preprocessing._data", "StandardScaler"),
        ("sklearn.impute._base", "SimpleImputer"), ("sklearn.impute._base", "MissingIndicator"),
        ("sklearn.linear_model._logistic", "LogisticRegression"),
    }

    def find_class(self, module, name):
        check((module, name) in self.allowed, f"Unexpected archived class {module}.{name}")
        return super().find_class(module, name)


def versions():
    return dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__)


def load_package(path, contract, audit, cases):
    import json

    with zipfile.ZipFile(path) as z:
        body = z.read("inference_manifest.json")
        check(hashlib.sha256(body).hexdigest() == PACKAGE_MANIFEST_SHA, "Wrong preaug inference archive")
        manifest = json.loads(body)
        check(manifest["model_sha256"] == audit["model_sha256"] == manifest["files"]["models.pkl"]
              and manifest["key_order_sha256"] == contract["keys_sha256"]
              and manifest["candidate_membership_sha256"] == contract["candidate_membership_sha256"]
              and manifest["files"]["contract_features.py"] == contract["code_sha256"]["contract_features.py"],
              "Package incompatible with frozen replay or topology")

        def verified(name):
            buf = z.read(name)
            check(hashlib.sha256(buf).hexdigest() == manifest["files"][name], "Package file changed: " + name)
            return buf

        # This is the audited extractor inside the model ZIP, independent of checkout line endings.
        with tempfile.TemporaryDirectory(prefix="om29_") as temp:
            source = Path(temp) / "contract_features.py"
            source.write_bytes(verified(source.name))
            spec = importlib.util.spec_from_file_location("om29_frozen_features", source)
            engine = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(engine)
        bundle = FrozenReader(io.BytesIO(verified("models.pkl"))).load()
        topology = FrozenReader(io.BytesIO(verified("topology.pkl"))).load()
    check(bundle["contract_sha256"] == digest(contract) and bundle["phase"] == "preaug", "Wrong model contract")
    for stage, model in bundle["models"]["A"].items():
        columns = contract["model_input_columns"][stage]["A"]
        check(list(model["columns"]) == columns == list(model["pipeline"].feature_names_in_)
              and list(model["pipeline"].classes_) == [0, 1], "LR model schema changed " + stage)
    keys = topology["keys"]
    check(len(keys) == audit["full_network_universe"]["onus"] and len(topology["candidates"]) ==
          audit["full_network_universe"]["objects"], "Wrong full-network population")
    required = set()
    for case in cases.values():
        for t in case["targets"]:
            required.update([t["identity"]["object_id"], t["points"][-1]["cutoff_id"]])
    candidates = {g["object_id"]: g for g in topology["candidates"] if g["object_id"] in required}
    check(set(candidates) == required, "Missing candidate or rank-50 comparator")
    del topology
    olts = {g["pon_key"].split("|")[0] for g in candidates.values()}
    olt_rows, pon_rows = defaultdict(list), defaultdict(list)
    for i, (pon, ont) in enumerate(keys):
        olt = pon.split("|")[0]
        if olt in olts:
            olt_rows[olt].append(i)
            pon_rows[pon].append(i)
    for g in candidates.values():
        members = set(map(int, g["affected"]))
        peers = set(map(int, g["controls"]))
        check(members and not members.intersection(peers) and (members | peers) <= set(pon_rows[g["pon_key"]]),
              "Invalid target/control ONU membership " + g["object_id"])
    return dict(engine=engine, models=bundle["models"]["A"], keys=keys, groups=candidates,
                olt_rows=olt_rows, pon_rows=pon_rows, manifest=manifest)


def current_stamp(folder):
    result = {}
    for name in ("manifest.json", "offline.npy", "present.npy"):
        stat = (folder / name).stat()
        result[name] = dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns)
    return result


class Slices:
    def __init__(self, days, n):
        self.days = days
        self.n = n
        self.arrays = {}
        self.days_used = {}
        self.trace = []

    def verify_slices(self, proof):
        """Only re-read the exact row slices used by an existing event checkpoint."""
        self.trace = []
        for record in proof:
            self.read(pd.Timestamp(record["end"]).to_pydatetime(), record["rows"], record["length"],
                      record["presence_only"])
        check(self.trace == proof, "Cache slice content changed since diagnostic checkpoint")

    def day(self, name, slots):
        rec = self.days[name]
        folder = Path(rec["folder"])
        found = current_stamp(folder)
        if found != rec["files"]:
            changed = [f"{name}.{key}" for name, metadata in found.items()
                       for key, value in metadata.items() if rec["files"].get(name, {}).get(key) != value]
            raise ValueError(f"Replay cache stamp changed {folder} ({', '.join(changed)}). "
                             "Verify the migration against the original cache. Do not edit replay_manifest.csv.")
        if name not in self.arrays:
            meta = read_json(folder / "manifest.json")
            valid = set(map(int, meta["source_slots"])) & set(map(int, meta["complete_slots"]))
            values, seen = (np.load(folder / f, mmap_mode="r", allow_pickle=False)
                            for f in ("offline.npy", "present.npy"))
            check(values.shape == seen.shape == (self.n, 96), f"Cache shape changed {name}")
            self.arrays[name] = values, seen, valid, meta.get("snapshot_audit", {})
            self.days_used[name] = dict(files=rec["files"], manifest_sha256=sha(folder / "manifest.json"))
        values, seen, valid, stats = self.arrays[name]
        check(set(slots) <= valid, f"Incomplete cache {name}: missing slots {sorted(set(slots) - valid)}")
        return values, seen, stats

    def read(self, end, rows, length=120, presence_only=False):
        rows = np.asarray(rows, dtype=np.int64)
        check(len(set(rows.tolist())) == len(rows) and np.all((rows >= 0) & (rows < self.n)),
              "Duplicate or invalid cache index")
        times = [end - STEP * k for k in range(length, 0, -1)]
        spans = defaultdict(list)
        for pos, t in enumerate(times):
            spans[str(t.date())].append((pos, t.hour * 4 + t.minute // 15))
        present = np.empty((len(rows), length), dtype=np.uint8)
        offline = None if presence_only else np.empty((len(rows), length), dtype=float)
        audit_counts = [None] * length
        for day, span in spans.items():
            positions, slots = zip(*span)
            values, seen, stats = self.day(day, slots)
            selected = seen[np.ix_(rows, slots)]
            check(np.isin(selected, [0, 1]).all(), "Invalid presence mask " + day)
            present[:, positions] = selected
            if offline is not None:
                offline[:, positions] = values[np.ix_(rows, slots)]
            for pos, slot in span:
                audit_counts[pos] = stats.get(str(slot), {}).get("matched_onus")
            check(current_stamp(Path(self.days[day]["folder"])) == self.days[day]["files"],
                  "Cache changed during read " + day)
        if offline is not None:
            check(not np.isinf(offline).any() and not ((present == 0) & np.isfinite(offline)).any(),
                  "Counter/presence conflict in cache " + str(end))
        block = hashlib.sha256(present.tobytes())
        if offline is not None:
            block.update(offline.tobytes())
        self.trace.append(dict(end=str(end), rows=rows.tolist(), length=length,
                               presence_only=presence_only, sha256=block.hexdigest()))
        return times, offline, present.astype(bool), audit_counts

    def verify(self):
        for day, entry in self.days_used.items():
            folder = Path(self.days[day]["folder"])
            check(current_stamp(folder) == entry["files"] and sha(folder / "manifest.json") == entry["manifest_sha256"],
                  "Cache changed during diagnosis " + day)


def compact_group(g, global_rows):
    local = {int(value): i for i, value in enumerate(global_rows)}
    return dict(g, **{name: np.asarray([local[int(i)] for i in g[name]], dtype=int)
                     for name in ("affected", "controls")})


def lr_rows(runtime, group, values, seen):
    """Score all chronological 96-slot windows together with the published A extractor."""
    n, length = values.shape
    count = length - 95
    check(count in (1, 25) and values.shape == seen.shape, "Invalid number of cache slots")
    blocks, masks, groups = [], [], []
    for i in range(count):
        blocks.append(values[:, i:i+96])
        masks.append(seen[:, i:i+96])
        groups.append(dict(group, object_id=f'{group["object_id"]}@{i}',
                           affected=group["affected"] + i * n, controls=group["controls"] + i * n))
    frames = runtime["engine"].iter_feature_sets(np.vstack(blocks), np.vstack(masks), groups, variants=("A",))
    frame = pd.concat([part["A"] for part in frames], ignore_index=True)
    check(frame.object_id.tolist() == [g["object_id"] for g in groups], "Feature extraction reordered target rows")
    spec = runtime["models"][group["stage"]]
    pipe = spec["pipeline"]
    inputs = frame.loc[:, spec["columns"]]
    transformed = np.asarray(pipe[:-1].transform(inputs), dtype=float)
    names = list(pipe[:-1].get_feature_names_out())
    model = pipe.named_steps["model"]
    contributions = transformed * model.coef_[0]
    logits = contributions.sum(axis=1) + float(model.intercept_[0])
    scores = pipe.predict_proba(inputs)[:, 1]
    check(np.isfinite(scores).all() and np.isfinite(contributions).all() and
          np.allclose(logits, pipe.decision_function(inputs), rtol=1e-11, atol=1e-11) and
          np.allclose(scores, np.exp(-np.logaddexp(0.0, -logits)), rtol=0, atol=1e-11), "LR decomposition failed")
    return dict(scores=scores, observed=frame["affected_observed_24h"].to_numpy(), names=names,
                contributions=contributions, logits=logits, inputs=inputs, transformed=transformed,
                intercept=float(model.intercept_[0]))
