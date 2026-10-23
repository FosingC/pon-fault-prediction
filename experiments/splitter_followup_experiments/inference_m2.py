"""Load a copied M2 model package without server training/cache/source paths."""
from __future__ import annotations

from datetime import datetime, timezone
import importlib
import json
import pickle
import sys
from pathlib import Path, PurePosixPath
import uuid
import zipfile

import numpy as np
import pandas as pd

from followup_common import digest, protect_output, require
from models_m2 import versions
from rank_fusion import all_comparisons, identity_digest, ranks, selected_comparisons

CODE_FILES = ("inference_m2.py", "rank_fusion.py", "followup_common.py", "models_m2.py", "runtime_bridge.py")


def verify_manifest(root):
    root = Path(root).resolve()
    manifest = json.loads((root/"MODEL_MANIFEST.json").read_text())
    require(set(CODE_FILES) <= set(manifest), "Model manifest is missing inference source files")
    for name, record in manifest.items():
        relative = PurePosixPath(name)
        require(not relative.is_absolute() and ".." not in relative.parts, "Invalid model manifest path")
        path = root / name
        require(path.is_file() and path.stat().st_size == record["bytes"] and digest(path) == record["sha256"],
                "Changed exported model member: " + name)
    active = Path(__file__).resolve().parent
    for name in CODE_FILES:
        require(digest(active/name) == manifest[name]["sha256"], "Different inference code is already loaded: " + name)
    return manifest


def load(output, phase="preaug"):
    root = Path(output).resolve()
    if (root/"MODEL_MANIFEST.json").exists():
        verify_manifest(root)
    else:
        require((root/"m2_contract.json").is_file(), "Standalone export is missing MODEL_MANIFEST.json")
        import models_m2
        models_m2.load_contract(root)
    folder = root / "models" / phase
    audit = json.loads((folder / "fit_audit.json").read_text())
    require(audit["complete"] is True, "Model package is incomplete")
    require(audit["runtime_versions"] == versions(), "Use the exact recorded model runtime versions")
    require(digest(folder / "model_sets.pkl") == audit["model_sha256"], "Changed model weights")
    backend = root / "runtime" / "model_backends.py"
    require(digest(backend) == audit["backend_sha256"], "Changed inference backend")
    if "model_backends" in sys.modules:
        require(digest(sys.modules["model_backends"].__file__) == audit["backend_sha256"], "Different backend already imported")
    else:
        sys.path.insert(0, str(backend.parent))
        importlib.import_module("model_backends")
    with (folder / "model_sets.pkl").open("rb") as stream:
        bundle = pickle.load(stream)
    require(bundle["phase"] == phase and bundle["schema"] == "splitter_followup_inference_v1", "Wrong phase/model schema")
    require(bundle["runtime_versions"] == audit["runtime_versions"], "Bundle/audit runtime mismatch")
    return bundle


def predict_base(bundle, frame):
    """Partial batches are permitted for base probabilities, never for global fusion."""
    require({"object_id", "stage"} <= set(frame) and not frame.object_id.duplicated().any(), "Missing/duplicate feature identities")
    require(set(frame.stage) <= {"S2", "S3"}, "Unsupported feature stage")
    result = {name:np.full(len(frame), np.nan) for name in bundle["model_sets"]}
    for stage in ("S2", "S3"):
        indices = np.flatnonzero(frame.stage.to_numpy() == stage)
        part = frame.iloc[indices]
        if part.empty:
            continue
        cache = {}
        for name, specs in bundle["model_sets"].items():
            spec = specs[stage]
            key = (tuple(spec["columns"]), spec.get("artifact_sha256", id(spec["pipeline"])))
            if key not in cache:
                require(set(spec["columns"]) <= set(part.columns), "Missing actual feature columns")
                p = np.asarray(spec["pipeline"].predict_proba(part[spec["columns"]].replace([np.inf, -np.inf], np.nan)), dtype=float)
                classes = np.asarray(getattr(spec["pipeline"], "classes_", [0, 1]))
                positive = np.flatnonzero(classes == 1)
                require(len(positive) == 1 and p.shape == (len(part),len(classes)) and np.isfinite(p).all(), "Invalid model output")
                cache[key] = p[:, int(positive[0])]
            result[name][indices] = cache[key]
    require(all(np.isfinite(p).all() and ((p>=0)&(p<=1)).all() for p in result.values()), "Incomplete probabilities")
    return result


def predict_full(bundle, frame, selection=None, decision_time=None):
    """One decision's complete S2/S3 feature universe is required, order may vary."""
    if "decision_time" in frame:
        times = pd.to_datetime(frame.decision_time, format="mixed", errors="raise")
        require(times.notna().all() and times.nunique() == 1, "Cannot fuse scores from different decision times")
        stamp = pd.Timestamp(times.iloc[0])
        if decision_time is not None:
            require(stamp == pd.Timestamp(decision_time), "Decision metadata disagrees")
    else:
        require(decision_time is not None, "Declare the single decision time for this full feature frame")
        stamp = pd.Timestamp(decision_time)
    require(stamp.tzinfo is None and stamp == stamp.floor("15min"), "Decision must be a naive 15-minute timestamp")
    if "latest_allowed_sample_time" in frame:
        latest = pd.to_datetime(frame.latest_allowed_sample_time, format="mixed", errors="raise")
        require(latest.notna().all() and latest.le(stamp-pd.Timedelta(minutes=15)).all(), "Feature metadata includes future/unavailable samples")
    identities = frame[["object_id", "stage"]].to_dict("records")
    require(len(frame) == bundle["universe"]["objects"] and identity_digest(identities) == bundle["score_identity_sha256"],
            "Rank fusion requires the complete frozen object universe, not a Top-50 union or training sample")
    for stage, expected in bundle["universe"]["stage_counts"].items():
        require(int(frame.stage.eq(stage).sum()) == expected, "Stage universe changed")
    base = predict_base(bundle, frame)
    scores = selected_comparisons(base, identities, selection) if selection is not None else all_comparisons(base, identities)
    return scores


def export(output, phase="preaug", destination=None):
    root = Path(output).resolve()
    load(root, phase)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    destination = Path(destination or root.with_name(root.name + f"_{phase}_model_{stamp}_{uuid.uuid4().hex[:8]}.zip")).resolve()
    protect_output(root, destination)
    protect_output(Path(__file__).resolve().parent, destination)
    if (root/"m2_contract.json").is_file():
        import models_m2
        contract = models_m2.load_contract(root)
        for key in ("source_run","m1_run","legacy_dir","next_dir"):
            protect_output(contract[key],destination)
        original = json.loads((Path(contract["source_run"])/"experiment_contract.json").read_text())
        if original.get("source"):
            protect_output(original["source"],destination)
    require(not destination.exists(), "Refuse to overwrite an existing model export")
    code = Path(__file__).resolve().parent
    files = {f"models/{phase}/{name}":root/"models"/phase/name for name in ("fit_audit.json", "model_sets.pkl", "training_audit.csv")}
    files["runtime/model_backends.py"] = root / "runtime/model_backends.py"
    for name in ("inference_m2.py", "rank_fusion.py", "followup_common.py", "models_m2.py", "runtime_bridge.py"):
        files[name] = code / name
    selection = root / "selection_audit.json"
    if selection.exists():
        if (root/"m2_contract.json").is_file():
            import scoring_m2
            scoring_m2.load_selection(root)
        files["selection_audit.json"] = selection
    manifest = {name:dict(sha256=digest(path), bytes=path.stat().st_size) for name,path in files.items()}
    pending = destination.with_name(destination.name + ".pending")
    with zipfile.ZipFile(pending,"w",zipfile.ZIP_DEFLATED) as archive:
        for name,path in files.items():
            archive.write(path,name)
        archive.writestr("MODEL_MANIFEST.json",json.dumps(manifest,ensure_ascii=False,indent=2))
    with zipfile.ZipFile(pending) as archive:
        require(len(archive.namelist()) == len(set(archive.namelist())) and
                set(archive.namelist()) == set(manifest)|{"MODEL_MANIFEST.json"}, "Model ZIP members changed")
        for name, record in manifest.items():
            import hashlib
            raw = archive.read(name)
            require(len(raw) == record["bytes"] and hashlib.sha256(raw).hexdigest() == record["sha256"], "Model ZIP hash failure: " + name)
    pending.replace(destination)
    return destination
