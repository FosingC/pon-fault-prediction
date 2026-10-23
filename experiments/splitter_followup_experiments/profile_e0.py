"""E0: measured full-network replay and standalone model evidence.

This module deliberately bypasses replay checkpoints. Every measured job reads
the frozen cache window and calls the installed production scorer again.
"""
from __future__ import annotations

import concurrent.futures
import datetime as _datetime
import hashlib
import json
import multiprocessing
import os
import platform
import resource
import sys
import time
import uuid
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from followup_common import (atomic_csv, atomic_json, digest, freeze_output,
                                 protect_output, require, value_digest, writer_lock)
    from runtime_bridge import server_context
except ImportError:  # pragma: no cover - package import path
    from .followup_common import (atomic_csv, atomic_json, digest, freeze_output,
                                  protect_output, require, value_digest, writer_lock)
    from .runtime_bridge import server_context


SCHEMA = "splitter_followup_e0_v1_1"
MODEL_SIGNATURE_ALGORITHM = "physical_package_sha256+canonical_component_metadata_v1"
RESEARCH_MODELS = (
    "selected_preaug", "same_samples_c_0p001", "s3_counter_lr_preaug",
    "s3_mlp_preaug", "s3_mlp_seed_20261010", "s3_mlp_seed_20261011",
    "s3_mlp_seed_20261012",
)
MINIMAL_MODELS = ("selected_preaug", "s3_mlp_preaug")
MODEL_SETS = {"research_7": RESEARCH_MODELS, "minimal_2": MINIMAL_MODELS}
TIE_COLUMNS = (
    "decision_time", "model_name", "board", "stage", "universe_size",
    "saturated_zero", "saturated_one", "top50_threshold_score", "top50_threshold_ties",
)
DEFAULT_ANCHORS = (
    "2026-08-26 06:30", "2026-08-26 06:45",
    "2026-08-26 07:00", "2026-08-26 07:15",
)
_WORKER_CONTEXT = None
_THREAD_LIMIT = None


def _normalize_anchor(anchor):
    stamp = pd.Timestamp(anchor)
    require(not pd.isna(stamp) and stamp == stamp.floor("15min"),
            "E0 anchors must lie on the 15-minute grid")
    return str(stamp)


def _require_tuning(workers, repeats, batch_size):
    require(isinstance(workers, int) and not isinstance(workers, bool) and workers in (1, 2),
            "E0 compares one or two scoring workers; workers must be 1 or 2")
    require(isinstance(repeats, int) and not isinstance(repeats, bool) and repeats >= 1,
            "repeats must be a positive integer")
    require(isinstance(batch_size, int) and not isinstance(batch_size, bool) and batch_size > 0,
            "batch_size must be a positive integer")


def _machine_info():
    versions = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__}
    try:
        import sklearn
        versions["scikit_learn"] = sklearn.__version__
    except ImportError:
        versions["scikit_learn"] = None
    try:
        import threadpoolctl
        versions["threadpoolctl"] = threadpoolctl.__version__
    except ImportError:
        versions["threadpoolctl"] = None
    return {
        "host": platform.node(), "platform": platform.platform(),
        "machine": platform.machine(), "processor": platform.processor() or None,
        "cpu_count": os.cpu_count(), "versions": versions,
    }


def _rss_bytes(usage):
    # macOS reports bytes; Linux and the common BSD implementations report KiB.
    return int(usage.ru_maxrss if sys.platform == "darwin" else usage.ru_maxrss * 1024)


def _resource_snapshot():
    try:
        usage = resource.getrusage(resource.RUSAGE_SELF)
        return {
            "user_cpu_seconds": float(usage.ru_utime),
            "system_cpu_seconds": float(usage.ru_stime),
            "process_lifetime_peak_rss_bytes": _rss_bytes(usage),
            "rss_semantics": "process-lifetime high-water mark; not a per-job peak",
            "input_block_operations": int(usage.ru_inblock),
            "output_block_operations": int(usage.ru_oublock),
            "io_counter_semantics": "getrusage block-operation counts; platform-specific, not bytes",
        }
    except (AttributeError, OSError, ValueError):
        return {"available": False}


def _resource_delta(before, after):
    fields = ("user_cpu_seconds", "system_cpu_seconds", "input_block_operations",
              "output_block_operations")
    result = {field: after[field] - before[field] for field in fields
              if field in before and field in after}
    result["process_lifetime_peak_rss_bytes"] = after.get("process_lifetime_peak_rss_bytes")
    result["rss_semantics"] = after.get("rss_semantics")
    result["io_counter_semantics"] = after.get("io_counter_semantics")
    return result


def _canonical_metadata(value):
    """Only stable values, never estimator pickle bytes or object reprs."""
    if isinstance(value, np.generic):
        return _canonical_metadata(value.item())
    if isinstance(value, np.ndarray):
        return _canonical_metadata(value.tolist())
    if isinstance(value, dict):
        require(all(isinstance(k, str) for k in value), "Model metadata keys must be strings")
        return {k: _canonical_metadata(v) for k, v in sorted(value.items())}
    if isinstance(value, (list, tuple)):
        return [_canonical_metadata(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted((_canonical_metadata(v) for v in value),
                      key=lambda v: json.dumps(v, sort_keys=True, allow_nan=False))
    require(value is None or isinstance(value, (str, int, float, bool)),
            "Unsupported model metadata type: " + type(value).__name__)
    require(not isinstance(value, float) or np.isfinite(value), "Non-finite model metadata")
    return value


def _require_package_sha(package_sha256):
    require(isinstance(package_sha256, str) and len(package_sha256) == 64 and
            all(c in "0123456789abcdef" for c in package_sha256),
            "A valid physical model package SHA-256 is required")


def _component_identity(spec, package_sha256, name, stage):
    """The file SHA covers weights; this describes a component inside that file."""
    _require_package_sha(package_sha256)
    columns = list(spec["columns"])
    require(columns and all(isinstance(c, str) for c in columns) and len(columns) == len(set(columns)),
            "Missing/duplicate model feature columns")
    estimator_type = type(spec["pipeline"])
    metadata = {key: spec.get(key) for key in (
        "kind", "stage", "feature_group", "feature_family", "training_phase",
        "training_rows_sha256", "name", "config", "seed", "seeds", "artifact_sha256")}
    return dict(algorithm=MODEL_SIGNATURE_ALGORITHM, package_sha256=package_sha256,
                model_name=name, stage=stage, columns=columns,
                pipeline_type=estimator_type.__module__ + "." + estimator_type.__qualname__,
                metadata=_canonical_metadata(metadata))


def _model_component_hashes(models, package_sha256, names=None):
    _require_package_sha(package_sha256)
    names = tuple(names or models)
    return {
        name: {stage: value_digest(_component_identity(spec, package_sha256, name, stage))
               for stage, spec in sorted(models[name].items())}
        for name in names
    }


def _models_signature(models, package_sha256=None):
    return value_digest({
        "algorithm": MODEL_SIGNATURE_ALGORITHM,
        "package_sha256": package_sha256,
        "components": _model_component_hashes(models, package_sha256),
    })


def _object_key_digest(candidates):
    identities = sorted((str(item["object_id"]), str(item["stage"]), str(item.get("pon_key", "")),
                         str(item.get("splitter_core_id", "")),
                         tuple(int(i) for i in item["affected"]), tuple(int(i) for i in item["controls"]))
                        for item in candidates)
    return value_digest(identities)


def _model_set(models, name):
    require(name in MODEL_SETS, "Unknown E0 model set: " + str(name))
    wanted = MODEL_SETS[name]
    missing = sorted(set(wanted) - set(models))
    require(not missing, "M1 model package is missing E0 models: " + ", ".join(missing))
    return {key: models[key] for key in wanted}


def _cache_stamps(data, anchors):
    common = data["runtime"].common
    result = {}
    for anchor in anchors:
        status, problems, stamps = common.window_status(data["source_run"], anchor)
        require(status == "ready", "Incomplete cache window at " + anchor + ": " + "; ".join(problems))
        result[anchor] = stamps
    return result


def _protect_recorded_cache_folders(output, stamps):
    folders = sorted({stamp["folder"] for anchor_stamps in stamps.values()
                      for stamp in anchor_stamps.values() if stamp.get("folder")})
    for folder in folders:
        protect_output(folder, output)


def _protect_context_source_root(output, data):
    original = data.get("original") or {}
    source_root = original.get("source") if isinstance(original, dict) else None
    if source_root:
        protect_output(source_root, output)


def _input_definition(data, source_run, m1_run, legacy_dir, next_dir, anchors,
                      worker_counts, repeats, batch_size, stamps):
    models = data["models"]
    require(set(models) == set(RESEARCH_MODELS),
            "Expected the frozen seven-model M1 package; found " + repr(sorted(models)))
    package_sha = data["fit"].get("model_sha256")
    _require_package_sha(package_sha)
    require(digest(Path(m1_run) / "model_sets.pkl") == package_sha, "M1 physical model package changed")
    return {
        "schema": SCHEMA, "source_run": str(Path(source_run).resolve()),
        "m1_run": str(Path(m1_run).resolve()), "legacy_dir": str(Path(legacy_dir).resolve()),
        "next_dir": str(Path(next_dir).resolve()), "anchors": list(anchors),
        "cache_stamps": stamps, "object_count": len(data["candidates"]),
        "object_key_sha256": _object_key_digest(data["candidates"]),
        "mapped_target_count": len(data["mapped"]),
        "model_sets": {name: list(names) for name, names in MODEL_SETS.items()},
        "model_package_sha256": package_sha,
        "model_component_identity_sha256": _model_component_hashes(models, package_sha),
        "model_signature_algorithm": MODEL_SIGNATURE_ALGORITHM,
        "model_signature": _models_signature(models, package_sha),
        "m1_contract_sha256": value_digest(data["m1_contract"]),
        "source_sample_sha256": data["m1_contract"].get("frozen_inputs", {}).get(
            "samples/sample_audit.json"),
        "training_rows_sha256": data["m1_contract"].get("frozen_rows"),
        "worker_counts": list(worker_counts), "repeats": repeats, "batch_size": batch_size,
        "cache_policy": "first/repeat labels only; operating-system cold-cache state is uncontrolled",
        "checkpoint_policy": "Every new measured run reads the cache and calls production score_arrays; exact existing runs are labeled reused",
        "timing_definitions": {
            "cache_read_seconds": "runtime.common.read_window call only; status/stamp checks are separately timed",
            "feature_iterator_next_seconds": "sum of time spent inside each actual feature iterator next() call, including the terminal StopIteration call",
            "score_arrays_seconds": "wall time around production runtime.replay.score_arrays",
            "score_loop_excluding_feature_iterator_next_seconds": "score_arrays wall time minus iterator next() time; includes model prediction and score-loop overhead",
            "ranking_seconds": "production runtime.replay.compact_rankings wall time",
            "result_artifacts_write_seconds": "wall time writing top50, target ranking, and tie CSV files; JSON checkpoint metadata is tracked separately",
        "aggregate_job_seconds": "sum of cache read + cache validation + score_arrays + target selection/ranking + CSV writes + initial run.json write; excludes worker startup/model loading, IPC, scheduler overhead, and the final run.json refresh",
        },
        "ranking_policy": "production compact_rankings; score descending and object_id ascending tie break; latest sample T-15m",
        "resource_caveat": "ru_maxrss is process-lifetime high-water mark; block operation counters are not byte counts",
        "machine": _machine_info(),
    }


def _init_worker(source_run, m1_run, legacy_dir, next_dir, expected_model_sha,
                 expected_model_signature):
    global _WORKER_CONTEXT, _THREAD_LIMIT
    from threadpoolctl import threadpool_limits
    _THREAD_LIMIT = threadpool_limits(limits=1)
    data = server_context(source_run, legacy_dir, m1_run=m1_run, next_dir=next_dir)
    actual_sha = data["fit"].get("model_sha256")
    _require_package_sha(actual_sha)
    require(digest(Path(m1_run) / "model_sets.pkl") == actual_sha,
            "M1 physical model package changed before worker startup")
    require(actual_sha == expected_model_sha, "M1 model package changed before worker startup")
    require(_models_signature(data["models"], actual_sha) == expected_model_signature,
            "M1 model signature changed before worker startup")
    _WORKER_CONTEXT = data


def _timed_feature_iterator(iterator_factory, counters):
    def wrapped(*args, **kwargs):
        iterator = iter(iterator_factory(*args, **kwargs))
        while True:
            started = time.perf_counter()
            counters["next_calls"] += 1
            try:
                frame = next(iterator)
            except StopIteration:
                counters["next_seconds"] += time.perf_counter() - started
                return
            counters["next_seconds"] += time.perf_counter() - started
            counters["yielded_batches"] += 1
            yield frame
    return wrapped


def _array_sha256(values):
    array = np.asarray(values, dtype="<f8")
    return hashlib.sha256(array.tobytes(order="C")).hexdigest()


def _score_digests(scores):
    return {name: _array_sha256(values) for name, values in sorted(scores.items())}


def _compute_job(anchor, model_set_name, batch_size, expected_stamps):
    """Re-read and re-score one anchor; no replay checkpoint is consulted."""
    require(_WORKER_CONTEXT is not None, "E0 scoring worker was not initialized")
    data = _WORKER_CONTEXT
    common, replay = data["runtime"].common, data["runtime"].replay
    resource_before = _resource_snapshot()
    validation_started = time.perf_counter()
    status, problems, before_stamps = common.window_status(data["source_run"], anchor)
    require(status == "ready", "Cache became unavailable at " + anchor + ": " + "; ".join(problems))
    require(before_stamps == expected_stamps, "Cache stamps changed before scoring " + anchor)
    read_started = time.perf_counter()
    offline, present = common.read_window(data["source_run"], anchor)
    cache_read_seconds = time.perf_counter() - read_started
    validation_seconds = time.perf_counter() - validation_started - cache_read_seconds

    object_digest_before = _object_key_digest(data["candidates"])
    model_map = _model_set(data["models"], model_set_name)
    counters = {"next_calls": 0, "yielded_batches": 0, "next_seconds": 0.0}
    feature_engine = common.FEATURES
    iterator = _timed_feature_iterator(feature_engine.iter_features, counters)
    score_started = time.perf_counter()
    scores, observed = replay.score_arrays(
        offline, present, data["candidates"], model_map,
        batch_size=batch_size, feature_iterator=iterator)
    score_arrays_seconds = time.perf_counter() - score_started

    post_started = time.perf_counter()
    post_status, post_problems, after_stamps = common.window_status(data["source_run"], anchor)
    require(post_status == "ready", "Cache became unavailable during scoring " + anchor + ": " + "; ".join(post_problems))
    require(after_stamps == expected_stamps, "Cache stamps changed during scoring " + anchor)
    validation_seconds += time.perf_counter() - post_started
    require(_object_key_digest(data["candidates"]) == object_digest_before,
            "Object key digest changed during scoring")
    resource_after = _resource_snapshot()
    total_worker_seconds = cache_read_seconds + score_arrays_seconds + validation_seconds
    return {
        "anchor": anchor, "model_set": model_set_name,
        "cache_stamps": after_stamps,
        "cache_read_seconds": cache_read_seconds,
        "cache_validation_seconds": validation_seconds,
        "feature_iterator_next_seconds": counters["next_seconds"],
        "feature_iterator_next_calls": counters["next_calls"],
        "feature_iterator_yielded_batches": counters["yielded_batches"],
        "score_arrays_seconds": score_arrays_seconds,
        "score_loop_excluding_feature_iterator_next_seconds": max(
            0.0, score_arrays_seconds - counters["next_seconds"]),
        "score_loop_definition": "residual includes prediction and score-loop overhead; it is not prediction-only timing",
        "worker_compute_and_read_seconds": total_worker_seconds,
        "pid": os.getpid(), "machine": _machine_info(),
        "resource_usage": _resource_delta(resource_before, resource_after),
        "scores": scores, "observed": observed,
        "score_sha256": _score_digests(scores),
        "object_key_sha256": _object_key_digest(data["candidates"]),
    }


def _frame_digest(frame):
    if frame is None or frame.empty:
        content = "[]"
    else:
        content = frame.to_json(orient="records", date_format="iso", double_precision=15)
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _normalize_ties(ties):
    """Normalize production tie rows to a stable CSV/dataframe schema."""
    if isinstance(ties, pd.DataFrame):
        return ties.reindex(columns=TIE_COLUMNS).copy()
    return pd.DataFrame([] if ties is None else ties, columns=TIE_COLUMNS)


def _rank_digests(top, targets, ties, model_names):
    ties = _normalize_ties(ties)
    result = {}
    for name in model_names:
        result[name] = value_digest({
            "top50": _frame_digest(top[top.model_name.eq(name)].reset_index(drop=True)),
            "targets": _frame_digest(targets[targets.model_name.eq(name)].reset_index(drop=True)),
            "ties": _frame_digest(ties[ties.model_name.eq(name)].reset_index(drop=True)),
        })
    return result


def _run_folder(output, workers, anchor, model_set_name, repeat):
    anchor_id = pd.Timestamp(anchor).strftime("%Y%m%dT%H%M%S")
    return (Path(output) / "runs" / f"workers_{workers}" / anchor_id /
            model_set_name / f"repeat_{repeat:02d}")


def _read_completed(folder, signature, stamps):
    marker = folder / "run.json"
    if not marker.exists():
        return None
    record = json.loads(marker.read_text(encoding="utf-8"))
    require(record.get("run_signature") == signature, "E0 checkpoint signature mismatch: " + str(marker))
    require(record.get("cache_stamps") == stamps, "E0 checkpoint cache stamps changed: " + str(marker))
    for relative, expected_sha in record["result_files"].items():
        path = folder / relative
        require(path.is_file() and digest(path) == expected_sha,
                "Corrupt E0 result artifact: " + str(path))
    return record


def _persist_run(output, result, data, input_contract_sha, worker_count, repeat,
                 model_set_name, anchors):
    anchor = result["anchor"]
    folder = _run_folder(output, worker_count, anchor, model_set_name, repeat)
    folder.mkdir(parents=True, exist_ok=True)
    model_names = MODEL_SETS[model_set_name]
    rank_started = time.perf_counter()
    targets = data["runtime"].replay.trajectory_targets(data["mapped"], anchor, 360)
    top, trajectory, ties = data["runtime"].replay.compact_rankings(
        anchor, data["candidates"], result["scores"], result["observed"], targets,
        _model_set(data["models"], model_set_name))
    ranking_seconds = time.perf_counter() - rank_started
    ties = _normalize_ties(ties)
    common_model_names = [name for name in MINIMAL_MODELS if name in model_names]
    result_rank_digests = _rank_digests(top, trajectory, ties, model_names)
    if common_model_names:
        rank_subset = {name: result_rank_digests[name] for name in common_model_names}
    else:  # defensive; both configured sets currently include common models
        rank_subset = result_rank_digests

    write_started = time.perf_counter()
    atomic_csv(folder / "top50.csv.gz", top)
    atomic_csv(folder / "target_rankings.csv.gz", trajectory)
    atomic_csv(folder / "score_ties.csv", ties)
    artifact_write_seconds = time.perf_counter() - write_started
    result_files = {name: digest(folder / name) for name in
                    ("top50.csv.gz", "target_rankings.csv.gz", "score_ties.csv")}
    package_sha = data["fit"]["model_sha256"]
    record = {
        "schema": SCHEMA, "measurement_status": "measured",
        "run_signature": value_digest({
            "input_contract_sha256": input_contract_sha, "anchor": anchor,
            "cache_stamps": result["cache_stamps"], "worker_count": worker_count,
            "model_set": model_set_name, "repeat": repeat,
        }),
        "input_contract_sha256": input_contract_sha,
        "anchor": anchor, "cache_access_label": "first" if repeat == 1 else "repeat",
        "os_cache_controlled": False, "workers": worker_count,
        "model_set": model_set_name, "model_names": list(model_names),
        "repeat": repeat, "batch_size": result.get("batch_size"),
        "pid": result["pid"], "machine": result["machine"],
        "cache_stamps": result["cache_stamps"],
        "model_package_sha256": package_sha,
        "model_component_identity_sha256": _model_component_hashes(data["models"], package_sha, model_names),
        "model_signature_algorithm": MODEL_SIGNATURE_ALGORITHM,
        "model_signature": value_digest(_model_component_hashes(data["models"], package_sha, model_names)),
        "object_count": len(data["candidates"]), "object_key_sha256": result["object_key_sha256"],
        "score_sha256": result["score_sha256"], "ranking_sha256": result_rank_digests,
        "common_model_score_sha256": {name: result["score_sha256"][name] for name in common_model_names},
        "common_model_ranking_sha256": rank_subset,
        "timings_seconds": {
            "cache_read_seconds": result["cache_read_seconds"],
            "cache_validation_seconds": result["cache_validation_seconds"],
            "feature_iterator_next_seconds": result["feature_iterator_next_seconds"],
            "score_arrays_seconds": result["score_arrays_seconds"],
            "score_loop_excluding_feature_iterator_next_seconds": result[
                "score_loop_excluding_feature_iterator_next_seconds"],
            "ranking_seconds": ranking_seconds,
            "result_artifacts_write_seconds": artifact_write_seconds,
        },
        "feature_iterator_next_calls": result["feature_iterator_next_calls"],
        "feature_iterator_yielded_batches": result["feature_iterator_yielded_batches"],
        "score_loop_definition": result["score_loop_definition"],
        "resource_usage": result["resource_usage"],
        "result_files": result_files,
        "timing_note": "first/repeat is access order only; OS cache state is uncontrolled; score residual includes prediction and Python overhead",
    }
    marker = folder / "run.json"
    checkpoint_started = time.perf_counter()
    atomic_json(marker, record)
    checkpoint_seconds = time.perf_counter() - checkpoint_started
    record["timings_seconds"]["checkpoint_metadata_first_write_seconds"] = checkpoint_seconds
    record["timings_seconds"]["measured_output_write_seconds"] = artifact_write_seconds + checkpoint_seconds
    aggregate_seconds = sum(record["timings_seconds"][field] for field in (
        "cache_read_seconds", "cache_validation_seconds", "score_arrays_seconds",
        "ranking_seconds", "result_artifacts_write_seconds",
        "checkpoint_metadata_first_write_seconds"))
    record["timings_seconds"]["aggregate_job_seconds"] = aggregate_seconds
    record["aggregate_job_scope"] = (
        "cache read + pre/post window validation + score_arrays + target selection/compact_rankings + result CSV writes + initial run.json write"
    )
    record["aggregate_job_excludes"] = (
        "worker/process startup and model loading, inter-process result serialization/IPC, scheduler/wait overhead, "
        "the final run.json refresh, raw arrival/cache update/publication, and full production end-to-end latency"
    )
    record["timing_note"] += "; checkpoint metadata duration is the initial atomic write and excludes its small final refresh"
    atomic_json(marker, record)
    return record


def _current_invocation_record(record, status):
    timings = record["timings_seconds"]
    return {
        "anchor": record["anchor"], "workers": record["workers"],
        "model_set": record["model_set"], "repeat": record["repeat"],
        "cache_access_label": record["cache_access_label"],
        "invocation_status": status,
        "stored_measurement_status": record["measurement_status"],
        "pid": record["pid"], "object_count": record["object_count"],
        "object_key_sha256": record["object_key_sha256"],
        "model_package_sha256": record["model_package_sha256"],
        "model_signature": record["model_signature"],
        "score_sha256": record["score_sha256"],
        "ranking_sha256": record["ranking_sha256"],
        "common_model_score_sha256": record["common_model_score_sha256"],
        "common_model_ranking_sha256": record["common_model_ranking_sha256"],
        "cache_stamps_sha256": value_digest(record["cache_stamps"]),
        **{key: (value if status == "measured" else None)
           for key, value in timings.items()},
        "stored_score_arrays_seconds": timings["score_arrays_seconds"],
        "stored_cache_read_seconds": timings["cache_read_seconds"],
        "stored_ranking_seconds": timings["ranking_seconds"],
        "stored_result_artifacts_write_seconds": timings["result_artifacts_write_seconds"],
        "stored_aggregate_job_seconds": timings["aggregate_job_seconds"],
    }


def _batch_record(worker_count, repeat, planned, pending, wall_seconds, started_at):
    return {
        "workers": worker_count, "repeat": repeat, "planned_jobs": planned,
        "recomputed_jobs": pending, "reused_jobs": planned - pending,
        "batch_wall_seconds": wall_seconds, "started_at_utc": started_at,
        "batch_status": "measured" if pending else "reused",
        "batch_wall_scope": "includes process startup/model loading, IPC/queue, scoring, parent target selection/ranking and output writes for pending jobs; not the production data-arrival-to-publication chain",
    }


def _check_common_parity(records):
    by_key = {(item["workers"], item["anchor"], item["repeat"], item["model_set"]): item
              for item in records}
    parity = []
    for worker_count, anchor, repeat in sorted({key[:3] for key in by_key}):
        research = by_key[(worker_count, anchor, repeat, "research_7")]
        minimal = by_key[(worker_count, anchor, repeat, "minimal_2")]
        require(research["object_key_sha256"] == minimal["object_key_sha256"],
                "Full/minimal object key mismatch at " + anchor)
        for model in MINIMAL_MODELS:
            require(research["score_sha256"][model] == minimal["score_sha256"][model],
                    "Full/minimal scores differ for " + model + " at " + anchor)
            require(research["ranking_sha256"][model] == minimal["ranking_sha256"][model],
                    "Full/minimal rankings differ for " + model + " at " + anchor)
        parity.append({
            "workers": worker_count, "anchor": anchor, "repeat": repeat,
            "research_status": research["invocation_status"],
            "minimal_status": minimal["invocation_status"],
            "object_key_sha256": research["object_key_sha256"],
            "score_sha256": json.dumps(research["common_model_score_sha256"], sort_keys=True),
            "ranking_sha256": json.dumps(research["common_model_ranking_sha256"], sort_keys=True),
            "parity": "passed",
        })
    return parity


def run_profile(output, source_run, m1_run, legacy_dir, next_dir, anchors=None,
                workers=2, repeats=2, batch_size=2048):
    """Profile frozen anchors with actual cache reads, feature iteration and scoring.

    ``workers`` is the largest setting to test. The default compares one and two
    scoring processes; the function intentionally does not benchmark 4 workers.
    """
    _require_tuning(workers, repeats, batch_size)
    output = Path(output).expanduser().resolve()
    source_run, m1_run = Path(source_run).expanduser().resolve(), Path(m1_run).expanduser().resolve()
    legacy_dir, next_dir = Path(legacy_dir).expanduser().resolve(), Path(next_dir).expanduser().resolve()
    require(anchors is None or not isinstance(anchors, (str, bytes)),
            "anchors must be a non-empty list of unique 15-minute timestamps")
    normalized_anchors = tuple(_normalize_anchor(item) for item in
                               (DEFAULT_ANCHORS if anchors is None else anchors))
    require(bool(normalized_anchors) and len(set(normalized_anchors)) == len(normalized_anchors),
            "anchors must be a non-empty list of unique 15-minute timestamps")
    worker_counts = tuple(range(1, workers + 1))
    for protected in (source_run, m1_run, legacy_dir, next_dir):
        protect_output(protected, output)

    data = server_context(source_run, legacy_dir, m1_run=m1_run, next_dir=next_dir)
    _protect_context_source_root(output, data)
    stamps = _cache_stamps(data, normalized_anchors)
    _protect_recorded_cache_folders(output, stamps)
    contract = _input_definition(data, source_run, m1_run, legacy_dir, next_dir,
                                 normalized_anchors, worker_counts, repeats, batch_size, stamps)
    output.mkdir(parents=True, exist_ok=True)
    records, batches = [], []
    with writer_lock(output):
        freeze_output(output, contract, "profile_contract.json")
        frozen_contract = json.loads((output / "profile_contract.json").read_text(encoding="utf-8"))
        input_contract_sha = value_digest(frozen_contract)
        expected_model_signature = _models_signature(data["models"], data["fit"]["model_sha256"])
        for worker_count in worker_counts:
            for repeat in range(1, repeats + 1):
                jobs, completed = [], {}
                for anchor in normalized_anchors:
                    for model_set_name in MODEL_SETS:
                        folder = _run_folder(output, worker_count, anchor, model_set_name, repeat)
                        run_signature = value_digest({
                            "input_contract_sha256": input_contract_sha, "anchor": anchor,
                            "cache_stamps": stamps[anchor], "worker_count": worker_count,
                            "model_set": model_set_name, "repeat": repeat,
                        })
                        saved = _read_completed(folder, run_signature, stamps[anchor])
                        if saved is None:
                            jobs.append((anchor, model_set_name, stamps[anchor]))
                        else:
                            completed[(anchor, model_set_name)] = saved
                pool_started = time.perf_counter()
                started_at = _datetime.datetime.now(_datetime.timezone.utc).isoformat()
                if jobs:
                    with concurrent.futures.ProcessPoolExecutor(
                            max_workers=worker_count,
                            mp_context=multiprocessing.get_context("spawn"),
                            initializer=_init_worker,
                            initargs=(str(source_run), str(m1_run), str(legacy_dir), str(next_dir),
                                      data["fit"]["model_sha256"], expected_model_signature)) as pool:
                        future_map = {
                            pool.submit(_compute_job, anchor, model_set_name, batch_size, job_stamps):
                                (anchor, model_set_name)
                            for anchor, model_set_name, job_stamps in jobs
                        }
                        for future in concurrent.futures.as_completed(future_map):
                            anchor, model_set_name = future_map[future]
                            result = future.result()
                            result["batch_size"] = batch_size
                            saved = _persist_run(output, result, data, input_contract_sha,
                                                 worker_count, repeat, model_set_name,
                                                 normalized_anchors)
                            completed[(anchor, model_set_name)] = saved
                batch_wall = time.perf_counter() - pool_started
                batches.append(_batch_record(worker_count, repeat,
                                             len(normalized_anchors) * len(MODEL_SETS),
                                             len(jobs), batch_wall, started_at))
                for anchor in normalized_anchors:
                    for model_set_name in MODEL_SETS:
                        saved = completed[(anchor, model_set_name)]
                        run_status = "measured" if (anchor, model_set_name) in {
                            (item[0], item[1]) for item in jobs} else "reused"
                        records.append(_current_invocation_record(saved, run_status))

        parity = _check_common_parity(records)
        invocations = pd.DataFrame(records)
        atomic_csv(output / "run_results.csv", invocations)
        atomic_csv(output / "worker_batches.csv", pd.DataFrame(batches))
        atomic_csv(output / "common_model_parity.csv", pd.DataFrame(parity))
        summary = {
            "schema": SCHEMA, "input_contract_sha256": input_contract_sha,
            "anchors": list(normalized_anchors), "model_sets": {k: list(v) for k, v in MODEL_SETS.items()},
            "worker_counts": list(worker_counts), "repeats": repeats, "batch_size": batch_size,
            "invocation_status_counts": invocations.invocation_status.value_counts().to_dict(),
            "stored_measurement_status_counts": invocations.stored_measurement_status.value_counts().to_dict(),
            "common_model_parity_pairs": len(parity), "common_model_parity": "passed",
            "os_cache_state_controlled": False,
            "score_time_definition": "score_arrays_seconds includes feature iteration and prediction; residual after iterator-next timing includes prediction and loop overhead",
            "aggregate_job_definition": "sum of cache read + cache validation + score_arrays + target selection/compact_rankings + CSV writes + initial run.json write; excludes worker startup/model loading, IPC and scheduler overhead",
            "production_end_to_end_latency_claim": False,
            "worker_comparison_scope": "Cache read and score_arrays run in one/two worker processes; compact ranking and output writing run in the parent process",
            "machine": _machine_info(), "profile_pid": os.getpid(),
            "result_files": {
                name: digest(output / name) for name in
                ("run_results.csv", "worker_batches.csv", "common_model_parity.csv")
            },
        }
        atomic_json(output / "invocation.json", summary)
    return output


def _archive_member_bytes(m1_run, next_dir):
    m1_run, next_dir = Path(m1_run), Path(next_dir)
    required = {
        "model_sets.pkl": m1_run / "model_sets.pkl",
        "inference_manifest.json": m1_run / "inference_manifest.json",
        "runtime/model_backends.py": m1_run / "runtime" / "model_backends.py",
        "load_next_model.py": next_dir / "load_next_model.py",
        "backup_models.py": next_dir / "backup_models.py",
        "legacy_runtime.py": next_dir / "legacy_runtime.py",
        "support.py": next_dir / "support.py",
    }
    missing = [name for name, path in required.items() if not path.is_file()]
    require(not missing, "Incomplete standalone model package files: " + ", ".join(missing))
    payload = {name: path.read_bytes() for name, path in required.items()}
    manifest = json.loads(payload["inference_manifest.json"].decode("utf-8"))
    require(manifest.get("schema") == "splitter_next_inference_v1", "Unsupported M1 inference package")
    require(hashlib.sha256(payload["model_sets.pkl"]).hexdigest() == manifest.get("model_sha256"),
            "M1 model package SHA does not match its inference manifest")
    require(hashlib.sha256(payload["runtime/model_backends.py"]).hexdigest() == manifest.get("backend_sha256"),
            "M1 model runtime SHA does not match its inference manifest")
    return payload, manifest


def _archive_manifest(payload, inference_manifest, data, source_run, m1_run,
                      next_dir, invocation_summary):
    contract = data["m1_contract"]
    files = {name: {"bytes": len(value), "sha256": hashlib.sha256(value).hexdigest()}
             for name, value in sorted(payload.items())}
    package_sha = files["model_sets.pkl"]["sha256"]
    require(package_sha == data["fit"].get("model_sha256"),
            "Loaded M1 model signature differs from the archived model package")
    model_signature = _models_signature(data["models"], package_sha)
    summary_scope = {
        "status": "profiled" if invocation_summary else "profile_not_found",
    }
    if invocation_summary:
        summary_scope.update({key: invocation_summary.get(key) for key in (
            "anchors", "model_sets", "worker_counts", "repeats", "batch_size",
            "invocation_status_counts", "stored_measurement_status_counts",
            "common_model_parity")})
    return {
        "schema": "splitter_followup_e0_model_archive_v1",
        "archive_created_utc": _datetime.datetime.now(_datetime.timezone.utc).isoformat(),
        "phase": contract.get("schema", "unknown"),
        "training_phase": contract.get("training_phase", "preaug"),
        "source_run": str(Path(source_run).resolve()), "m1_run": str(Path(m1_run).resolve()),
        "next_dir": str(Path(next_dir).resolve()),
        "model_package_sha256": package_sha,
        "model_signature_sha256": model_signature,
        "pipeline_component_identity_sha256": _model_component_hashes(data["models"], package_sha),
        "model_signature_algorithm": MODEL_SIGNATURE_ALGORITHM,
        "source_model_inputs_sha256": contract.get("frozen_inputs", {}),
        "source_sample_sha256": contract.get("frozen_inputs", {}).get("samples/sample_audit.json"),
        "training_rows_sha256": contract.get("frozen_rows"),
        "model_stages": inference_manifest.get("model_stages"),
        "feature_columns": inference_manifest.get("columns"),
        "runtime_versions": inference_manifest.get("runtime_versions"),
        "summary_scope": summary_scope,
        "files": files,
        "review_zip_is_model_backup": False,
        "signature_policy": "physical package SHA covers all stored weights; component identities bind model/stage, ordered columns and stable metadata without re-pickling estimators; ZIP member bytes are independently verified",
    }


def _verify_archive(path, expected_manifest):
    with zipfile.ZipFile(path, "r") as archive:
        names = set(archive.namelist())
        required = set(expected_manifest["files"]) | {"MODEL_PACKAGE_MANIFEST.json"}
        require(names == required, "Standalone model archive has unexpected or missing members")
        archived_manifest = json.loads(archive.read("MODEL_PACKAGE_MANIFEST.json").decode("utf-8"))
        signature = archived_manifest.pop("archive_signature_sha256", None)
        require(signature == value_digest(archived_manifest), "Model archive manifest signature failed")
        archived_manifest["archive_signature_sha256"] = signature
        require(archived_manifest == expected_manifest,
                "Archived model manifest differs from the recomputed manifest")
        for name, expected in expected_manifest["files"].items():
            content = archive.read(name)
            require(len(content) == expected["bytes"] and
                    hashlib.sha256(content).hexdigest() == expected["sha256"],
                    "Standalone archive member failed byte hash: " + name)
        inference = json.loads(archive.read("inference_manifest.json").decode("utf-8"))
        require(expected_manifest["files"]["model_sets.pkl"]["sha256"] == inference["model_sha256"],
                "Archived model package signature does not match inference manifest")
        require(expected_manifest["files"]["runtime/model_backends.py"]["sha256"] == inference["backend_sha256"],
                "Archived runtime signature does not match inference manifest")
    return value_digest(expected_manifest)


def archive_evidence(output, source_run, m1_run, next_dir):
    """Save a uniquely named, standalone M1 model/runtime ZIP and verify it."""
    output = Path(output).expanduser().resolve()
    source_run, m1_run = Path(source_run).expanduser().resolve(), Path(m1_run).expanduser().resolve()
    next_dir = Path(next_dir).expanduser().resolve()
    contract_path = m1_run / "next_contract.json"
    require(contract_path.is_file(), "M1 contract is missing: " + str(contract_path))
    m1_contract = json.loads(contract_path.read_text(encoding="utf-8"))
    legacy_dir = Path(m1_contract["legacy_dir"]).expanduser().resolve()
    for protected in (source_run, m1_run, legacy_dir, next_dir):
        protect_output(protected, output)
    profile_contract_path = output / "profile_contract.json"
    if profile_contract_path.is_file():
        profile_contract = json.loads(profile_contract_path.read_text(encoding="utf-8"))
        _protect_recorded_cache_folders(output, profile_contract.get("cache_stamps", {}))
    data = server_context(source_run, legacy_dir, m1_run=m1_run, next_dir=next_dir)
    _protect_context_source_root(output, data)
    if not profile_contract_path.is_file():
        discovered_stamps = {}
        common = data["runtime"].common
        for anchor in DEFAULT_ANCHORS:
            _, _, anchor_stamps = common.window_status(data["source_run"], anchor)
            discovered_stamps[anchor] = anchor_stamps
        _protect_recorded_cache_folders(output, discovered_stamps)
    payload, inference_manifest = _archive_member_bytes(m1_run, next_dir)
    summary_path = output / "invocation.json"
    invocation_summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else None
    if invocation_summary:
        for name, expected_sha in invocation_summary.get("result_files", {}).items():
            path = output / name
            require(path.is_file() and digest(path) == expected_sha,
                    "E0 summary artifact changed; cannot archive its scope: " + str(path))
    manifest = _archive_manifest(payload, inference_manifest, data, source_run, m1_run,
                                 next_dir, invocation_summary)
    manifest["archive_signature_sha256"] = value_digest(manifest)
    package_dir = output / "model_packages"
    package_dir.mkdir(parents=True, exist_ok=True)
    timestamp = _datetime.datetime.now(_datetime.timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    archive_path = package_dir / (timestamp + "_" + uuid.uuid4().hex[:8] + "_m1_model.zip")
    temporary = archive_path.with_name(archive_path.name + ".pending")
    with writer_lock(output):
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name, content in sorted(payload.items()):
                archive.writestr(name, content)
            archive.writestr("MODEL_PACKAGE_MANIFEST.json",
                             json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))
        temporary.replace(archive_path)
        verified_signature = _verify_archive(archive_path, manifest)
        sidecar = {
            "schema": "splitter_followup_e0_model_archive_sidecar_v1",
            "archive": archive_path.name, "archive_sha256": digest(archive_path),
            "archive_signature_sha256": manifest["archive_signature_sha256"],
            "verified_manifest_sha256": verified_signature,
            "model_package_sha256": manifest["model_package_sha256"],
            "model_signature_sha256": manifest["model_signature_sha256"],
        }
        atomic_json(archive_path.with_suffix(".zip.json"), sidecar)
    return archive_path
