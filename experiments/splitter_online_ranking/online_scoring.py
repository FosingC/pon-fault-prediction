from __future__ import annotations

import json
import os
import resource
import sqlite3
import sys
import threading
import time
from datetime import timedelta
from pathlib import Path

import numpy as np

from common import (atomic_json, dirs, now_local, parse_time, read_csv, require,
                    sha256_file, time_text, write_csv)
from model_runtime import load_frozen_models
from raw_slots import committed_window, load_window


class _PeakRssSampler:
    """Sample Linux RSS during a scoring pass; fall back to process high-water RSS."""
    def __init__(self, interval=0.1):
        self.interval = interval
        self.peak_kb = 0
        self.stop_event = threading.Event()
        self.thread = None

    @staticmethod
    def _read_rss_kb():
        try:
            for line in Path('/proc/self/status').read_text().splitlines():
                if line.startswith('VmRSS:'):
                    return int(line.split()[1])
        except (OSError, ValueError):
            pass
        return 0

    def _sample(self):
        while not self.stop_event.is_set():
            self.peak_kb = max(self.peak_kb, self._read_rss_kb())
            self.stop_event.wait(self.interval)

    def __enter__(self):
        self.thread = threading.Thread(target=self._sample, daemon=True, name='rss-sampler')
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=1)
        if not self.peak_kb:
            value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            self.peak_kb = int(value / 1024 if sys.platform == 'darwin' else value)

    @property
    def peak_mb(self):
        return round(self.peak_kb / 1024, 2)


def _load_active_version(cfg, version_id=None):
    root = Path(cfg["state_dir"]) / "topology"
    pointer_path = root / "active.json"
    require(pointer_path.is_file(), "No active topology version; initialize first")
    active_pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
    if version_id is None:
        pointer = active_pointer
    else:
        folder = root / "versions" / version_id
        manifest_path = folder / "manifest.json"
        require(manifest_path.is_file(), "Pinned topology version is missing: " + str(version_id))
        pointer = {"version_id": version_id, "manifest_sha256": sha256_file(manifest_path),
                   "activated_at": active_pointer.get("activated_at", "")}
    folder = root / "versions" / pointer["version_id"]
    manifest_path = folder / "manifest.json"
    require(manifest_path.is_file(), "Active topology manifest is missing")
    require(sha256_file(manifest_path) == pointer["manifest_sha256"], "Active topology manifest hash mismatch")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for name, expected in manifest.get("file_sha256", {}).items():
        require(sha256_file(folder / name) == expected, "Topology file hash mismatch: " + name)
    universe = list(read_csv(folder / "universe.csv"))
    candidates = list(read_csv(folder / "candidates.csv"))
    require(universe and candidates, "Active topology has no usable ONU universe/candidate objects")
    return pointer, manifest, folder, universe, candidates


def _load_candidates(rows, n_onus):
    result = []
    ids = set()
    for row in rows:
        affected = np.asarray(json.loads(row["affected"]), dtype=np.int32)
        controls = np.asarray(json.loads(row["controls"]), dtype=np.int32)
        require(len(affected) > 0, "Empty affected group for " + row.get("object_id", ""))
        require(np.all((affected >= 0) & (affected < n_onus)), "Affected ONU index outside active topology")
        require(np.all((controls >= 0) & (controls < n_onus)), "Control ONU index outside active topology")
        require(not np.intersect1d(affected, controls).size, "Affected/control groups overlap")
        obj = {**row, "affected": affected, "controls": controls}
        require(obj["object_id"] not in ids, "Duplicate object ID in active topology")
        ids.add(obj["object_id"])
        result.append(obj)
    return result


def score_anchor(cfg, decision_time, publish_latest=True, model_bundle=None, topology_version=None):
    total_started = time.perf_counter()
    decision = parse_time(decision_time, cfg["timezone"])
    require(decision.minute in (0, 15, 30, 45) and decision.second == 0 and decision.microsecond == 0,
            "Decision time must be aligned to a 15-minute boundary")
    require(decision <= now_local(cfg["timezone"]), "Refusing to publish a future decision time")
    dirs(cfg)
    phase_started = time.perf_counter()
    pointer, topology_manifest, topology_folder, universe, candidate_rows = _load_active_version(cfg, topology_version)
    topology_load_seconds = time.perf_counter() - phase_started
    _, _, missing = committed_window(cfg, decision)
    if missing:
        return {"status": "waiting_missing_raw", "decision_time": time_text(decision),
                "missing_slots": missing, "topology_version": pointer["version_id"],
                "generated_at": time_text(now_local(cfg["timezone"]))}
    candidate_objects = _load_candidates(candidate_rows, len(universe))
    phase_started = time.perf_counter()
    if model_bundle is None:
        model_bundle = load_frozen_models(cfg)
    model_load_seconds = time.perf_counter() - phase_started
    package = model_bundle["package"]
    scorer = model_bundle["inference"]
    models = {"A": {stage: package["models"]["A"][stage] for stage in ("S2", "S3")}}
    phase_started = time.perf_counter()
    offline, present, missing = load_window(cfg, decision, universe)
    raw_window_load_seconds = time.perf_counter() - phase_started
    require(not missing and offline is not None, "Raw window became incomplete before scoring")
    timing = {"feature_generation_seconds": 0.0}
    score_started = time.perf_counter()
    try:
        try:
            from threadpoolctl import threadpool_limits
            limiter = threadpool_limits(limits=1)
        except ImportError:
            limiter = None
        if limiter:
            limiter.__enter__()
        original_iter = scorer.iter_feature_sets

        def timed_feature_sets(*args, **kwargs):
            iterator = iter(original_iter(*args, **kwargs))
            while True:
                feature_started = time.perf_counter()
                try:
                    value = next(iterator)
                except StopIteration:
                    return
                finally:
                    timing["feature_generation_seconds"] += time.perf_counter() - feature_started
                yield value

        try:
            scorer.iter_feature_sets = timed_feature_sets
            with _PeakRssSampler() as rss_sampler:
                score_map, observed = scorer.score_arrays(offline, present, candidate_objects, models,
                                                           batch_size=int(cfg["runtime"].get("feature_batch_size", 2048)))
        finally:
            scorer.iter_feature_sets = original_iter
            if limiter:
                limiter.__exit__(None, None, None)
        score_arrays_seconds = time.perf_counter() - score_started
        model_scoring_validation_seconds = max(0.0, score_arrays_seconds - timing["feature_generation_seconds"])
        values = score_map["A"]
        require(np.isfinite(values).all(), "Model returned nonfinite ranking score")
        generated = now_local(cfg["timezone"])
        rows = []
        topology_stale = str(topology_manifest.get("source", "")).startswith("bootstrap_")
        for i, obj in enumerate(candidate_objects):
            obs = int(observed[i])
            marks = []
            affected_rows = [universe[int(index)] for index in obj["affected"]]
            if obs == 0:
                marks.append("no_onu_observation_in_24h")
            elif obs < int(obj.get("affected_onus", len(obj["affected"]))):
                marks.append("partial_onu_observation_in_24h")
            history_reset_active = False
            for onu in affected_rows:
                start_text = onu.get("identity_start_time", "")
                if start_text:
                    try:
                        if decision <= parse_time(start_text, cfg["timezone"]) + timedelta(hours=24):
                            history_reset_active = True
                    except ValueError:
                        history_reset_active = True
            if history_reset_active:
                marks.append("identity_history_insufficient_24h")
            if obj.get("topology_transition_until"):
                try:
                    if decision <= parse_time(obj["topology_transition_until"], cfg["timezone"]):
                        marks.append("topology_transition_24h")
                except ValueError:
                    marks.append("topology_transition_flag_invalid")
            if topology_stale:
                marks.append("bootstrap_topology_unverified")
            rows.append({"decision_time": time_text(decision), "generated_at": time_text(generated),
                         "stage": obj["stage"], "rank": 0, "object_id": obj["object_id"],
                         "pon_key": obj["pon_key"], "splitter_core_id": obj["splitter_core_id"],
                         "risk_score": float(values[i]), "affected_onus": int(obj["affected_onus"]),
                         "control_onus": int(obj["control_onus"]), "affected_observed_24h": obs,
                         "model_version": model_bundle["model_version"],
                         "model_archive_sha256": model_bundle["archive_sha256"],
                         "topology_version": pointer["version_id"],
                         "topology_status": topology_manifest.get("source", "unknown"),
                         "data_quality_mark": "|".join(marks) if marks else "observed"})
        ranking_started = time.perf_counter()
        top = []
        k = int(cfg["runtime"].get("top_k", 50))
        for stage in ("S2", "S3"):
            part = [r for r in rows if r["stage"] == stage]
            part.sort(key=lambda r: (-r["risk_score"], r["object_id"]))
            for rank, row in enumerate(part[:k], 1):
                row["rank"] = rank
                top.append(row)
        ranking_sort_seconds = time.perf_counter() - ranking_started
        fields = ["decision_time", "generated_at", "stage", "rank", "object_id", "pon_key",
                  "splitter_core_id", "risk_score", "affected_onus", "control_onus",
                  "affected_observed_24h", "model_version", "model_archive_sha256",
                  "topology_version", "topology_status", "data_quality_mark"]
        out = Path(cfg["state_dir"]) / "output"
        ranking_dir = Path(cfg["state_dir"]) / "rankings"
        out.mkdir(parents=True, exist_ok=True)
        ranking_dir.mkdir(parents=True, exist_ok=True)
        compact = decision.strftime("%Y%m%dT%H%M")
        gen_compact = generated.strftime("%Y%m%dT%H%M%S")
        versioned_path = ranking_dir / f"ranking_{compact}_{gen_compact}.csv"
        publish_started = time.perf_counter()
        write_csv(versioned_path, top, fields)
        if publish_latest:
            latest_pointer_path = out / "latest.json"
            if latest_pointer_path.exists():
                old = json.loads(latest_pointer_path.read_text(encoding="utf-8"))
                old_time = parse_time(old["decision_time"], cfg["timezone"])
                require(decision >= old_time, "Historical scoring cannot replace the latest real-time ranking")
            write_csv(out / "latest.csv", top, fields)
            atomic_json(latest_pointer_path, {"decision_time": time_text(decision),
                "generated_at": time_text(generated), "ranking_path": str(versioned_path),
                "top_k_per_stage": k, "row_count": len(top), "model_version": model_bundle["model_version"],
                "model_archive_sha256": model_bundle["archive_sha256"],
                "topology_version": pointer["version_id"], "risk_score_is_calibrated_probability": False})
        details = {"elapsed_seconds": round(time.perf_counter() - total_started, 3),
                   "candidate_objects": len(candidate_objects), "published_rows": len(top),
                   "per_stage_top_k": k, "all_scored_objects": len(rows),
                   "unobserved_objects": sum(r["affected_observed_24h"] == 0 for r in rows),
                   "model_archive_sha256": model_bundle["archive_sha256"],
                   "model_sha256": model_bundle["model_sha256"],
                   "topology_version": pointer["version_id"], "missing_slots": []}
        with sqlite3.connect(Path(cfg["state_dir"]) / "online_state.sqlite3") as db:
            db.execute("""INSERT INTO ranking_runs VALUES(?,?,?,?,?,?,?) ON CONFLICT(decision_time)
                DO UPDATE SET generated_at=excluded.generated_at,ranking_path=excluded.ranking_path,
                model_sha256=excluded.model_sha256,topology_version=excluded.topology_version,
                status=excluded.status,details_json=excluded.details_json""",
                (time_text(decision), time_text(generated), str(versioned_path), model_bundle["model_sha256"],
                 pointer["version_id"], "success", json.dumps(details, ensure_ascii=False)))
        publish_seconds = time.perf_counter() - publish_started
        end_to_end_seconds = time.perf_counter() - total_started
        details.update({"topology_load_seconds": round(topology_load_seconds, 3),
                        "model_load_seconds": round(model_load_seconds, 3),
                        "raw_window_load_seconds": round(raw_window_load_seconds, 3),
                        "feature_generation_seconds": round(timing["feature_generation_seconds"], 3),
                        "model_scoring_validation_seconds": round(model_scoring_validation_seconds, 3),
                        "score_arrays_total_seconds": round(score_arrays_seconds, 3),
                        "ranking_sort_seconds": round(ranking_sort_seconds, 3),
                        "publish_seconds": round(publish_seconds, 3),
                        "end_to_end_seconds": round(end_to_end_seconds, 3),
                        "process_peak_rss_mb": rss_sampler.peak_mb,
                        "cycle_sla_seconds": 900,
                        "cycle_sla_met": end_to_end_seconds <= 900})
        with sqlite3.connect(Path(cfg["state_dir"]) / "online_state.sqlite3") as db:
            db.execute("UPDATE ranking_runs SET details_json=? WHERE decision_time=?",
                       (json.dumps(details, ensure_ascii=False), time_text(decision)))
        return {"status": "success", "decision_time": time_text(decision), "generated_at": time_text(generated),
                "ranking_path": str(versioned_path), "latest_updated": bool(publish_latest), **details}
    finally:
        del offline, present
        for suffix in ("offline", "present"):
            Path(cfg["state_dir"], "scratch", f"{suffix}_{decision.strftime('%Y%m%dT%H%M')}.npy").unlink(missing_ok=True)

