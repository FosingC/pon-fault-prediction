#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import sys
import threading
import time
import zipfile
from datetime import timedelta
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"

from common import (APP_VERSION, atomic_json, dirs, init_state_db, load_config,
                    now_local, parse_time, process_lock, read_csv, require,
                    sha256_file, time_text)
from model_runtime import load_frozen_models, verify_model
from online_scoring import score_anchor
from raw_slots import _cleanup_cache, ingest_ready, online_raw_lookback_hours
from topology_versions import (_import_old_observations, _load_collector, bootstrap_from_model_package,
                               start_or_resume_refresh, topology_status)


def _check_paths(cfg, *, require_model=True, require_raw=True, require_uim=False,
                 require_api=False, require_bootstrap=False):
    if require_raw:
        require(Path(cfg["raw_root"]).is_dir(), "raw_root does not exist: " + cfg["raw_root"])
        raw_root = Path(cfg["raw_root"])
        if next(raw_root.glob("*/olt_*_uni_port.csv.lzo"), None) is not None:
            require(shutil.which("lzop") is not None, "Found .lzo raw data but lzop is not available on PATH")
    if require_uim:
        require(Path(cfg["uim_path"]).is_file(), "uim_path does not exist: " + cfg["uim_path"])
    if require_api:
        require(Path(cfg["api_config"]).is_file(),
                "api_config does not exist; set api_config to the existing secured API config file: " +
                cfg["api_config"])
    if require_bootstrap:
        require(Path(cfg["bootstrap_topology_db"]).is_file(),
                "bootstrap_topology_db does not exist: " + cfg["bootstrap_topology_db"])
    if require_model:
        require(Path(cfg["model_package"]).is_file(), "model_package does not exist: " + cfg["model_package"])


def _require_active_topology(cfg):
    active_path = Path(cfg["state_dir"]) / "topology" / "active.json"
    require(active_path.is_file(), "No active topology. Run `init` successfully before scoring or backfill.")


def _initialize(cfg):
    _check_paths(cfg, require_raw=False, require_api=True, require_bootstrap=True)
    directories = dirs(cfg)
    db_path = init_state_db(Path(cfg["state_dir"]) / "online_state.sqlite3")
    verify = verify_model(cfg)
    model_bundle = load_frozen_models(cfg)
    collector = _load_collector(cfg)
    api_cfg = collector.load_config(cfg["api_config"])
    ns = collector.namespace(api_cfg, cfg.get("api_namespace", "pon-production"))
    cfg["_api_store_namespace"] = ns
    api_store = collector.Store(Path(cfg["state_dir"]) / "topology_store" / "topology_history.sqlite3", ns)
    imported = _import_old_observations(cfg["bootstrap_topology_db"], api_store, ns)
    active_path = Path(cfg["state_dir"]) / "topology" / "active.json"
    if not active_path.exists():
        active_manifest = bootstrap_from_model_package(cfg, model_bundle["package"])
    else:
        active_manifest = json.loads((Path(cfg["state_dir"]) / "topology" / "versions" /
                                      json.loads(active_path.read_text())["version_id"] / "manifest.json").read_text())
    result = {"status": "initialized", "app_version": APP_VERSION,
              "state_dir": cfg["state_dir"], "model": verify,
              "active_topology_version": active_manifest["version_id"],
              "active_topology_source": active_manifest["source"],
              "bootstrap_unverified": str(active_manifest.get("source", "")).startswith("bootstrap_"),
              "imported_api_observations": imported,
              "api_namespace": ns, "state_database": str(db_path),
              "directories": {k: str(v) for k, v in directories.items()},
              "initialized_at": time_text(now_local(cfg["timezone"]))}
    atomic_json(Path(cfg["state_dir"]) / "init_audit.json", result)
    _write_status(cfg, {"status": "initialized", "latest_update_reason": "awaiting_first_complete_raw_window"})
    return result


def _latest_committed_sample(cfg, within_hours=24):
    state_db = Path(cfg["state_dir"]) / "online_state.sqlite3"
    with sqlite3.connect(state_db) as db:
        rows = db.execute("SELECT sample_time,cache_path FROM raw_slots WHERE status='committed' ORDER BY sample_time DESC").fetchall()
    cutoff = now_local(cfg["timezone"]) - timedelta(hours=within_hours)
    for sample, path in rows:
        if parse_time(sample, cfg["timezone"]) + timedelta(minutes=15) <= now_local(cfg["timezone"]) and \
                parse_time(sample, cfg["timezone"]) >= cutoff and Path(path).is_file():
            return sample
    return None


def _last_success(cfg):
    pointer = Path(cfg["state_dir"]) / "output" / "latest.json"
    if pointer.exists():
        return json.loads(pointer.read_text(encoding="utf-8"))
    return None


def _write_status(cfg, value):
    latest = _last_success(cfg)
    topology = topology_status(cfg)
    status = {"app_version": APP_VERSION, "updated_at": time_text(now_local(cfg["timezone"])),
              "latest_ranking": latest,
              "last_successful_decision_time": latest.get("decision_time") if latest else None,
              "topology": topology, **value}
    atomic_json(Path(cfg["state_dir"]) / "output" / "latest_status.json", status)
    return status


def _do_score(cfg, decision_time, publish_latest=True, topology_version=None):
    lock_path = Path(cfg["state_dir"]) / "scoring.lock"
    try:
        with process_lock(lock_path):
            result = score_anchor(cfg, decision_time, publish_latest=publish_latest,
                                  topology_version=topology_version)
    except Exception as exc:
        result = {"status": "scoring_failed", "decision_time": str(decision_time),
                  "error": f"{type(exc).__name__}: {exc}"}
    if result["status"] == "success":
        latest = _last_success(cfg)
        lag = (now_local(cfg["timezone"]) - parse_time(result["decision_time"], cfg["timezone"])).total_seconds() / 60
        _write_status(cfg, {"status": "ok", "last_run": result,
                            "data_delay_minutes": round(max(0, lag), 2), "stale": lag > 15,
                            "latest_update_reason": ("score_committed" if result.get("latest_updated") else
                                "historical_replay_preserved_latest") if lag <= 15 else "score_committed_with_delayed_decision"})
    else:
        _write_status(cfg, {"status": result["status"], "last_run": result,
                            "stale": True, "latest_update_reason": result["status"],
                            "latest_csv_retained": True})
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def _score_latest(cfg, publish_latest=True):
    sample = _latest_committed_sample(cfg)
    if not sample:
        result = {"status": "waiting_for_recent_committed_raw", "generated_at": time_text(now_local(cfg["timezone"]))}
        _write_status(cfg, {"status": result["status"], "last_run": result, "stale": True,
                            "latest_update_reason": result["status"], "latest_csv_retained": True})
        return result
    decision = parse_time(sample, cfg["timezone"]) + timedelta(minutes=15)
    return _do_score(cfg, time_text(decision), publish_latest=publish_latest)


def _refresh_due(cfg):
    status = topology_status(cfg)
    latest_round = status.get("latest_round", {})
    if latest_round.get("status") == "validation_failed":
        summary = latest_round.get("summary", {})
        started = parse_time(summary.get("started_at", status.get("manifest", {}).get("activated_at")), cfg["timezone"])
        return (now_local(cfg["timezone"]) - started).total_seconds() >= \
               float(cfg["topology"].get("refresh_interval_hours", 96)) * 3600
    if status.get("latest_round", {}).get("status") == "in_progress":
        summary = status["latest_round"].get("summary", {})
        updated = parse_time(summary.get("updated_at", summary["started_at"]), cfg["timezone"])
        return (now_local(cfg["timezone"]) - updated).total_seconds() >= \
               float(cfg["topology"].get("retry_interval_minutes", 15)) * 60
    active = status.get("active_pointer")
    if not active:
        return True
    active_source = status.get("manifest", {}).get("source")
    if str(active_source or "").startswith("bootstrap_"):
        return True
    return status.get("age_hours", 0) >= float(cfg["topology"].get("refresh_interval_hours", 96))


def _refresh_worker(cfg):
    try:
        result = start_or_resume_refresh(cfg, force=True)
        result_status = result.get("status")
        service_status = {"complete": "ok", "validation_failed": "topology_refresh_validation_failed"}.get(
            result_status, "topology_refresh_in_progress")
        _write_status(cfg, {"topology_refresh": result, "status": service_status})
    except Exception as exc:
        _write_status(cfg, {"topology_refresh": {"status": "failed", "error": f"{type(exc).__name__}: {exc}"},
                            "status": "topology_refresh_failed"})


def _watch(cfg):
    _check_paths(cfg, require_uim=True, require_api=True)
    _require_active_topology(cfg)
    dirs(cfg)
    init_state_db(Path(cfg["state_dir"]) / "online_state.sqlite3")
    scan_seconds = float(cfg["runtime"].get("scan_seconds", 30))
    refresh_thread = None
    print(f"[watch] scan_seconds={scan_seconds} topology_interval_hours=" +
          str(cfg["topology"].get("refresh_interval_hours", 96)), flush=True)
    while True:
        try:
            ingest = ingest_ready(cfg, only_recent_hours=online_raw_lookback_hours(cfg))
            if ingest.get("errors") or ingest.get("blocked"):
                print("[raw] " + json.dumps({"committed": len(ingest["committed"]),
                    "blocked": ingest["blocked"][:3], "errors": ingest["errors"][:3]}, ensure_ascii=False), flush=True)
            last = _last_success(cfg)
            latest_sample = _latest_committed_sample(cfg)
            if latest_sample:
                decision = parse_time(latest_sample, cfg["timezone"]) + timedelta(minutes=15)
                revision_in_latest_window = False
                if last:
                    last_decision = parse_time(last["decision_time"], cfg["timezone"])
                    oldest = last_decision - timedelta(hours=24)
                    latest_sample_time = last_decision - timedelta(minutes=15)
                    revision_in_latest_window = any(
                        oldest <= parse_time(r["sample_time"], cfg["timezone"]) <= latest_sample_time
                        for r in ingest.get("committed", []))
                if (not last or decision > parse_time(last["decision_time"], cfg["timezone"]) or
                        (decision == parse_time(last["decision_time"], cfg["timezone"]) and revision_in_latest_window)):
                    # If several decision slots accumulated while offline, score only the newest.
                    _score_latest(cfg, publish_latest=True)
            if (refresh_thread is None or not refresh_thread.is_alive()) and _refresh_due(cfg):
                refresh_thread = threading.Thread(target=_refresh_worker, args=(cfg,), daemon=True,
                                                  name="topology-refresh")
                refresh_thread.start()
        except Exception as exc:
            _write_status(cfg, {"status": "watch_iteration_failed",
                                "last_error": f"{type(exc).__name__}: {exc}",
                                "latest_csv_retained": True})
            print(f"[watch] iteration failed: {type(exc).__name__}: {exc}", flush=True)
        time.sleep(scan_seconds)


def _backfill(cfg, wait_seconds=70):
    _check_paths(cfg)
    _require_active_topology(cfg)
    dirs(cfg)
    init_state_db(Path(cfg["state_dir"]) / "online_state.sqlite3")
    deadline = time.time() + max(0, wait_seconds)
    last = None
    while True:
        last = ingest_ready(cfg, only_recent_hours=online_raw_lookback_hours(cfg))
        unstable = [r for r in last["blocked"] if r["reason"] == "input_not_stable_for_required_duration"]
        if not unstable or time.time() >= deadline:
            break
        time.sleep(min(10, max(1, deadline - time.time())))
    result = _score_latest(cfg, publish_latest=True)
    result["backfill_ingest"] = {"committed_slots": len(last["committed"]),
                                  "blocked_slots": len(last["blocked"]),
                                  "errors": len(last["errors"])}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def _status(cfg):
    path = Path(cfg["state_dir"]) / "output" / "latest_status.json"
    if not path.exists():
        result = {"status": "not_initialized"}
    else:
        result = json.loads(path.read_text(encoding="utf-8"))
    result["current_topology"] = topology_status(cfg)
    slots = Path(cfg["state_dir"]) / "online_state.sqlite3"
    if slots.exists():
        with sqlite3.connect(slots) as db:
            result["committed_raw_slots"] = db.execute("SELECT COUNT(*) FROM raw_slots WHERE status='committed'").fetchone()[0]
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def _collect(cfg, output=None):
    status = _status_value(cfg)
    root = Path(cfg["state_dir"])
    if output is None:
        output = root / "reviews" / ("online_review_" + now_local(cfg["timezone"]).strftime("%Y%m%dT%H%M%S") + ".zip")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    candidates = [root / "output" / "latest.csv", root / "output" / "latest.json",
                  root / "output" / "latest_status.json", root / "last_raw_ingest.json"]
    topo = root / "topology"
    active_path = topo / "active.json"
    if active_path.exists():
        active = json.loads(active_path.read_text())
        folder = topo / "versions" / active["version_id"]
        candidates += [folder / n for n in ("manifest.json", "uim_review.csv", "relation_review.csv",
                     "unmapped_onus_review.csv", "identity_resets.csv", "topology_changes.csv")]
    latest_round = status.get("current_topology", {}).get("latest_round") or {}
    if latest_round.get("round_id"):
        round_dir = topo / "rounds" / latest_round["round_id"]
        candidates += [round_dir / n for n in ("round_status.json", "uim_review.csv", "uim_invalid.csv", "uim_conflicts.csv")]
        candidates.extend(round_dir.glob("batches/batch_*/batch_status.json"))
        for batch_status in round_dir.glob("batches/batch_*/batch_status.json"):
            try:
                item = json.loads(batch_status.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if item.get("status") != "complete":
                candidates.append(batch_status.parent / "request_audit.csv")
    candidates.extend(sorted((root / "reviews").glob("parity_*.json"))[-2:])
    candidates.extend(sorted((root / "reviews").glob("parity_*_differences.csv"))[-2:])
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in candidates:
            if path.is_file():
                zf.write(path, arcname=str(path.relative_to(root)))
        zf.writestr("review_status.json", json.dumps(status, ensure_ascii=False, indent=2))
    result = {"review_zip": str(output), "sha256": sha256_file(output), "status": status.get("status")}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def _status_value(cfg):
    path = Path(cfg["state_dir"]) / "output" / "latest_status.json"
    if path.exists():
        result = json.loads(path.read_text(encoding="utf-8"))
    else:
        result = {"status": "not_initialized"}
    result["current_topology"] = topology_status(cfg)
    return result


def _replay(cfg, start, end):
    _check_paths(cfg)
    dirs(cfg)
    init_state_db(Path(cfg["state_dir"]) / "online_state.sqlite3")
    left, right = parse_time(start, cfg["timezone"]), parse_time(end, cfg["timezone"])
    require(right >= left, "replay end precedes start")
    require(left.minute in (0, 15, 30, 45) and right.minute in (0, 15, 30, 45),
            "Replay boundaries must align to 15-minute intervals")
    active_topology = json.loads((Path(cfg["state_dir"]) / "topology" / "active.json").read_text(encoding="utf-8"))
    pinned_topology_version = active_topology["version_id"]
    raw_start = left - timedelta(hours=24)
    raw_end = right - timedelta(minutes=15)
    deadline = time.time() + float(cfg["runtime"].get("replay_stability_wait_seconds", 70))
    while True:
        ingest = ingest_ready(cfg, sample_start=time_text(raw_start), sample_end=time_text(raw_end), cleanup=False)
        unstable = [r for r in ingest["blocked"] if r["reason"] == "input_not_stable_for_required_duration"]
        if not unstable or time.time() >= deadline:
            break
        time.sleep(10)
    records = []
    current = left
    while current <= right:
        result = _do_score(cfg, time_text(current), publish_latest=False,
                           topology_version=pinned_topology_version)
        records.append({"decision_time": time_text(current), "status": result["status"],
                        "ranking_path": result.get("ranking_path", ""),
                        "topology_version": result.get("topology_version", pinned_topology_version),
                        "missing_slots": json.dumps(result.get("missing_slots", []))})
        current += timedelta(minutes=15)
    replay_id = now_local(cfg["timezone"]).strftime("%Y%m%dT%H%M%S")
    replay_csv = Path(cfg["state_dir"]) / "replays" / ("replay_" + left.strftime("%Y%m%dT%H%M") +
        "_" + right.strftime("%Y%m%dT%H%M") + "_" + replay_id + ".csv")
    from common import write_csv
    write_csv(replay_csv, records)
    _cleanup_cache(cfg)
    successful = sum(r["status"] == "success" for r in records)
    failed = len(records) - successful
    result_status = "complete" if failed == 0 else "partial"
    print(json.dumps({"status": result_status, "anchors": len(records), "successful_anchors": successful,
                      "failed_anchors": failed, "report": str(replay_csv),
                      "topology_version_pinned": pinned_topology_version,
                      "latest_ranking_untouched": True}, ensure_ascii=False, indent=2))
    return {"status": result_status, "anchors": len(records), "successful_anchors": successful,
            "failed_anchors": failed, "report": str(replay_csv),
            "topology_version_pinned": pinned_topology_version, "latest_ranking_untouched": True}


def _parity_check(cfg, decision_time, reference_path):
    import pandas as pd
    from common import write_csv
    topo = topology_status(cfg)
    source = topo.get("manifest", {}).get("source", "")
    require(source == "bootstrap_model_package_topology",
            "This parity check requires the model package frozen topology to match the reference; "
            "active topology source is " + str(source))
    target = parse_time(decision_time, cfg["timezone"])
    raw_start, raw_end = target - timedelta(hours=24), target - timedelta(minutes=15)
    deadline = time.time() + float(cfg["runtime"].get("replay_stability_wait_seconds", 70))
    while True:
        ingest = ingest_ready(cfg, sample_start=time_text(raw_start), sample_end=time_text(raw_end), cleanup=False)
        unstable = [r for r in ingest["blocked"] if r["reason"] == "input_not_stable_for_required_duration"]
        if not unstable or time.time() >= deadline:
            break
        time.sleep(10)
    scored = _do_score(cfg, time_text(target), publish_latest=False)
    if scored.get("status") != "success":
        failed = {"status": "parity_failed", "scoring": scored, "latest_ranking_untouched": True}
        print(json.dumps(failed, ensure_ascii=False, indent=2))
        _cleanup_cache(cfg)
        return failed
    reference = pd.read_csv(reference_path, dtype=str, compression="infer").fillna("")
    require({"stage", "object_id", "rank"} <= set(reference.columns),
            "Reference must contain stage, object_id, and rank columns")
    require("decision_time" in reference, "Reference must contain decision_time")
    if "decision_time" in reference:
        normalized = reference.decision_time.map(lambda x: time_text(parse_time(x, cfg["timezone"])))
        reference = reference.loc[normalized.eq(time_text(target))].copy()
    if "model_name" in reference:
        reference = reference.loc[reference.model_name.eq("A")].copy()
    if "board" in reference:
        reference = reference.loc[reference.board.eq("all_objects")].copy()
    require(not reference.empty, "No reference rows remain for this A/all_objects decision time")
    require("risk_score" in reference.columns, "Reference must include risk_score for score parity")
    current = pd.read_csv(scored["ranking_path"], dtype={"object_id": str})
    differences, stage_results = [], {}
    passed = True
    for stage in ("S2", "S3"):
        expected = reference.loc[reference.stage.eq(stage) & pd.to_numeric(reference["rank"], errors="coerce").le(50),
                                 ["object_id", "rank", "risk_score"]].copy()
        actual = current.loc[current.stage.eq(stage), ["object_id", "rank", "risk_score"]].copy()
        expected["rank"] = pd.to_numeric(expected["rank"], errors="coerce").astype("Int64")
        actual["rank"] = pd.to_numeric(actual["rank"], errors="coerce").astype("Int64")
        expected["risk_score"] = pd.to_numeric(expected["risk_score"], errors="coerce")
        actual["risk_score"] = pd.to_numeric(actual["risk_score"], errors="coerce")
        require(expected.object_id.is_unique and actual.object_id.is_unique,
                "Duplicate object IDs in parity Top50 for " + stage)
        joined = expected.merge(actual, on="object_id", how="outer", suffixes=("_reference", "_online"), indicator=True)
        joined.insert(0, "stage", stage)
        valid_scores = joined.loc[joined["_merge"].eq("both")]
        max_error = float((valid_scores.risk_score_reference - valid_scores.risk_score_online).abs().max()) if len(valid_scores) else None
        ranks_equal = bool(len(joined) == len(expected) == len(actual) and joined["_merge"].eq("both").all() and
                           (joined.rank_reference == joined.rank_online).all())
        score_equal = max_error is not None and max_error <= 1e-10
        stage_pass = ranks_equal and score_equal
        passed = passed and stage_pass
        stage_results[stage] = {"reference_rows": int(len(expected)), "online_rows": int(len(actual)),
                                "top50_members_and_ranks_equal": ranks_equal,
                                "max_abs_score_difference": max_error,
                                "score_tolerance": 1e-10, "passed": stage_pass}
        differences.extend(joined.to_dict(orient="records"))
    report = {"status": "passed" if passed else "failed", "decision_time": time_text(target),
              "reference_path": str(Path(reference_path).resolve()),
              "reference_sha256": sha256_file(reference_path), "online_ranking": scored["ranking_path"],
              "model_version": "preaug_7f6674b6f1be5009", "topology_version": scored["topology_version"],
              "stage_results": stage_results, "latest_ranking_untouched": True,
              "raw_ingest_committed": len(ingest["committed"])}
    report_dir = Path(cfg["state_dir"]) / "reviews"
    report_dir.mkdir(parents=True, exist_ok=True)
    tag = target.strftime("%Y%m%dT%H%M")
    report_path = report_dir / f"parity_{tag}.json"
    atomic_json(report_path, report)
    write_csv(report_dir / f"parity_{tag}_differences.csv", differences)
    _cleanup_cache(cfg)
    print(json.dumps({**report, "report_path": str(report_path)}, ensure_ascii=False, indent=2))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="PON/Splitter 15-minute online risk ranking")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("init", "verify-model", "backfill", "run-once", "watch", "topology-refresh", "status", "collect"):
        item = sub.add_parser(name)
        item.add_argument("--config", required=True)
        if name == "run-once":
            item.add_argument("--at", help="Local decision time, ISO-8601 Asia/Shanghai")
        if name == "backfill":
            item.add_argument("--wait-seconds", type=int, default=70)
        if name == "topology-refresh":
            item.add_argument("--force", action="store_true", help="Start or resume a cycle immediately")
        if name == "collect":
            item.add_argument("--output")
    replay = sub.add_parser("replay")
    replay.add_argument("--config", required=True)
    replay.add_argument("--start", required=True)
    replay.add_argument("--end", required=True)
    parity = sub.add_parser("parity-check")
    parity.add_argument("--config", required=True)
    parity.add_argument("--at", required=True)
    parity.add_argument("--reference", required=True)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    if args.command == "init":
        result = _initialize(cfg)
    elif args.command == "verify-model":
        _check_paths(cfg, require_raw=False)
        result = verify_model(cfg)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == "backfill":
        result = _backfill(cfg, args.wait_seconds)
    elif args.command == "run-once":
        _check_paths(cfg)
        _require_active_topology(cfg)
        dirs(cfg)
        init_state_db(Path(cfg["state_dir"]) / "online_state.sqlite3")
        ingest = ingest_ready(cfg, only_recent_hours=online_raw_lookback_hours(cfg))
        if args.at:
            target = parse_time(args.at, cfg["timezone"])
            last = _last_success(cfg)
            publish = not last or target >= parse_time(last["decision_time"], cfg["timezone"])
            result = _do_score(cfg, time_text(target), publish_latest=publish)
        else:
            result = _score_latest(cfg)
        if result.get("status") == "success":
            result["raw_ingest_committed"] = len(ingest["committed"])
            print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == "watch":
        _watch(cfg)
    elif args.command == "topology-refresh":
        _check_paths(cfg, require_model=False, require_raw=False, require_uim=True, require_api=True)
        dirs(cfg)
        init_state_db(Path(cfg["state_dir"]) / "online_state.sqlite3")
        result = start_or_resume_refresh(cfg, force=args.force)
        result_status = result.get("status")
        service_status = {"complete": "ok", "validation_failed": "topology_refresh_validation_failed"}.get(
            result_status, "topology_refresh_in_progress")
        _write_status(cfg, {"topology_refresh": result, "status": service_status})
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == "status":
        result = _status(cfg)
    elif args.command == "collect":
        result = _collect(cfg, args.output)
    elif args.command == "replay":
        result = _replay(cfg, args.start, args.end)
    else:
        _check_paths(cfg)
        dirs(cfg)
        init_state_db(Path(cfg["state_dir"]) / "online_state.sqlite3")
        result = _parity_check(cfg, args.at, args.reference)
    if args.command in ("backfill", "run-once") and result.get("status") != "success":
        return 2
    if args.command == "topology-refresh" and result.get("status") != "complete":
        return 2
    if args.command == "parity-check" and result.get("status") != "passed":
        return 2
    if args.command == "replay" and result.get("status") != "complete":
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
