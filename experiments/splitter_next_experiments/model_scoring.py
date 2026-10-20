"""Shared-cache full-network scoring for the isolated M1 model package."""
from __future__ import annotations

import gzip
import json
import multiprocessing
import pickle
import resource
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

import backup_models
from support import SourceFiles, atomic_csv, atomic_json, booleans, digest, require, value_digest, writer_lock

LEADS = (0, 15, 30, 60, 90, 120, 180, 360)
WORKER = None
THREAD_LIMIT = None


def context(output):
    contract, runtime = backup_models.load_contract(output)
    models, fit = backup_models.load_models(output, contract)
    original = runtime.common.load_contract(contract["parent"])
    keys, candidates, _, all_mapped, all_ledger, _ = runtime.common.context(original)
    require(backup_models.universe_definition(keys,candidates,original) == contract["full_network_universe"],
            "Full-network candidate identities changed")
    start = pd.Timestamp("2026-08-01")
    end = start + pd.offsets.MonthBegin(1)
    calendar = all_ledger[all_ledger.detected_time.ge(start) & all_ledger.detected_time.lt(end)].copy()
    calendar_mapped = all_mapped[all_mapped.event_id.isin(calendar.event_id)].copy()
    ledger, mapped, anchors = runtime.common.evaluation_context(contract["parent"], "refit")
    require(set(ledger.event_id) <= set(calendar.event_id), "Formal sources are not a subset of calendar sources")
    signature = value_digest(dict(contract=value_digest(contract), model_sha256=fit["model_sha256"],
                                  mapped=calendar_mapped.to_json(orient="records", date_format="iso"),
                                  ledger=calendar.to_json(orient="records", date_format="iso"),
                                  tie_break="score descending/object_id ascending", last_sample="T-15min"))
    return dict(contract=contract, original=original, runtime=runtime, models=models, fit=fit, keys=keys, candidates=candidates,
                calendar=calendar, calendar_mapped=calendar_mapped, ledger=ledger, mapped=mapped,
                primary=sorted(str(pd.Timestamp(a["anchor"])) for a in anchors), signature=signature)


def expected_anchors(data, mode):
    if mode == "events":
        return data["primary"]
    if mode == "leads":
        return sorted({str((pd.Timestamp(t) - pd.Timedelta(minutes=lead) - pd.Timedelta(nanoseconds=1)).floor("15min"))
                       for t in data["ledger"].detected_time for lead in LEADS})
    require(mode == "month", "Unknown scoring mode")
    return [str(t) for t in pd.date_range("2026-08-01", "2026-09-01", freq="15min", inclusive="left")]


def _paths(output, signature, anchor):
    directory = Path(output) / "checkpoints" / signature[:20]
    name = pd.Timestamp(anchor).strftime("%Y%m%dT%H%M%S")
    return directory / (name + ".pkl"), directory / (name + ".json")


def checkpoint(output, signature, anchor, stamps, read=False):
    path, marker = _paths(output, signature, anchor)
    if not marker.exists():
        return None
    item = json.loads(marker.read_text())
    require(item["signature"] == signature and item["anchor"] == str(pd.Timestamp(anchor)), "Checkpoint signature mismatch")
    require(item["cache_stamps"] == stamps, "Cache changed since scoring " + str(anchor))
    require(path.is_file() and digest(path) == item["sha256"], "Corrupt checkpoint: " + str(path))
    if read:
        with path.open("rb") as stream:
            return pickle.load(stream)
    return item


def _initialize(output, signature):
    global WORKER, THREAD_LIMIT
    from threadpoolctl import threadpool_limits
    THREAD_LIMIT = threadpool_limits(limits=1)
    data = context(output)
    require(data["signature"] == signature, "Worker inputs changed")
    WORKER = (str(Path(output).resolve()), data)


def _score_one(anchor):
    output, data = WORKER
    common, replay = data["runtime"].common, data["runtime"].replay
    parent = data["contract"]["parent"]
    status, problems, stamps = common.window_status(parent, anchor)
    require(status == "ready", "Unavailable historical window: " + str(problems))
    existing = checkpoint(output, data["signature"], anchor, stamps)
    if existing:
        return existing
    start = time.perf_counter()
    offline, present = common.read_window(parent, anchor)
    scores, observed = replay.score_arrays(offline, present, data["candidates"], data["models"],
                                           batch_size=int(data["original"].get("batch_size", 2048)))
    targets = replay.trajectory_targets(data["calendar_mapped"], anchor, 375)
    top, trajectory, ties = replay.compact_rankings(anchor, data["candidates"], scores, observed, targets, data["models"])
    require(stamps == common.window_status(parent, anchor)[2], "Cache changed during scoring")
    path, marker = _paths(output, data["signature"], anchor)
    common.atomic_pickle(path, dict(top50=top, trajectory=trajectory, ties=ties))
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    item = dict(signature=data["signature"], anchor=str(pd.Timestamp(anchor)), cache_stamps=stamps,
                sha256=digest(path), seconds=time.perf_counter()-start,
                worker_peak_rss_mb=float(rss/(1024*1024) if sys.platform == "darwin" else rss/1024))
    atomic_json(marker, item)
    return item


def execute(output, mode="events", workers=2, limit_anchors=0):
    require(1 <= workers <= 4 and limit_anchors >= 0, "workers must be 1..4; anchor limit nonnegative")
    output = Path(output).resolve()
    data = context(output)
    anchors = expected_anchors(data, mode)
    definition = dict(schema="splitter_next_score_v1", signature=data["signature"], kind=mode, month="202608",
                      model_hashes={"model_sets.pkl": data["fit"]["model_sha256"]},
                      anchors=anchors, primary_anchors=data["primary"],
                      model_stages={name: sorted(parts) for name, parts in data["models"].items()},
                      diagnostic_models=data["contract"]["diagnostic_models"],
                      full_network_universe=data["contract"]["full_network_universe"],
                      all_objects_primary=True, last_allowed_sample="T-15min", source_run=data["contract"]["parent"])
    run_signature = value_digest(definition)
    folder = output / "scores" / mode / run_signature[:20]
    with writer_lock(output):
        atomic_json(folder / "score_contract.json", definition)
        selected = set(anchors[:limit_anchors] if limit_anchors else anchors)
        pending = []
        for anchor in anchors:
            status, _, stamps = data["runtime"].common.window_status(data["contract"]["parent"], anchor)
            found = checkpoint(output, data["signature"], anchor, stamps) if status == "ready" else None
            if status == "ready" and found is None and anchor in selected:
                pending.append(anchor)
        print(f"[M1 score] mode={mode} selected={len(selected)} expected={len(anchors)} pending={len(pending)} workers={workers}", flush=True)
        if workers == 1:
            _initialize(output, data["signature"])
            for index, anchor in enumerate(pending, 1):
                item = _score_one(anchor)
                print(f"[M1 score] {index}/{len(pending)} {anchor} seconds={item['seconds']:.1f}", flush=True)
        elif pending:
            with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                                     initializer=_initialize, initargs=(str(output), data["signature"])) as pool:
                futures = [pool.submit(_score_one, anchor) for anchor in pending]
                for index, future in enumerate(as_completed(futures), 1):
                    item = future.result()
                    print(f"[M1 score] {index}/{len(pending)} {item['anchor']} seconds={item['seconds']:.1f}", flush=True)
        summarize(output, mode, data, folder, definition)
    return folder


def check_controls(output, mode="events"):
    """Recomputed frozen controls must match archived August rankings before scaling."""
    output = Path(output).resolve()
    contract, _ = backup_models.load_contract(output)
    pointer = json.loads((output / f"m1_{mode}_latest.json").read_text())
    directory = Path(pointer["directory"])
    names = {"selected_preaug", "same_samples_c_0p001"}
    manifest = pd.read_csv(directory / "replay_manifest.csv",dtype={"anchor":str})
    anchors = sorted(set(manifest.anchor))[:2]
    require(len(anchors) >= 2, "Score at least two anchors before checking archived controls")
    new_parts=[]
    for chunk in pd.read_csv(directory/"top50.csv.gz",chunksize=100000,
                             dtype={"object_id":str,"pon_key":str,"splitter_core_id":str}):
        part=chunk[chunk.model_name.isin(names)&chunk.decision_time.astype(str).isin(anchors)]
        if len(part):new_parts.append(part)
    require(new_parts,"New smoke rankings are missing")
    new=pd.concat(new_parts,ignore_index=True)
    parts = []
    with SourceFiles(contract["parent"]) as source:
        member = source.resolve_replay("202608", "refit") + "/top50.csv.gz"
        with source.open_binary(member) as stream:
            for chunk in pd.read_csv(stream, chunksize=100000, dtype={"object_id":str,"pon_key":str,"splitter_core_id":str}):
                part = chunk[chunk.model_name.isin(names) & chunk.decision_time.astype(str).isin(anchors)]
                if len(part):
                    parts.append(part)
        old_hash = source.file_digest(member)
    require(parts, "Archived August controls missing the new smoke anchors")
    old = pd.concat(parts, ignore_index=True)
    keys = ["decision_time","model_name","board","stage","object_id"]
    old, new = old.sort_values(keys).reset_index(drop=True), new.sort_values(keys).reset_index(drop=True)
    require(not new.duplicated(keys).any() and not old.duplicated(keys).any(), "Duplicate control rankings")
    pd.testing.assert_frame_equal(old[keys],new[keys],check_dtype=False)
    for column in ("rank","universe_size","affected_observed_24h","affected_onus","control_onus"):
        np.testing.assert_array_equal(old[column].to_numpy(),new[column].to_numpy())
    np.testing.assert_allclose(old.risk_score,new.risk_score,rtol=1e-10,atol=1e-12)
    report = dict(complete=True, anchors=len(anchors), rows=len(new), names=sorted(names),
                  reference_member=member, reference_uncompressed_sha256=old_hash,
                  score_signature=pointer["signature"], new_top50_sha256=digest(directory/"top50.csv.gz"),
                  max_score_difference=float(np.max(np.abs(old.risk_score.to_numpy()-new.risk_score.to_numpy()))))
    atomic_json(output / "control_parity_audit.json",report)
    print(f"[control parity] passed {len(anchors)} anchors / {len(new)} rows",flush=True)
    return report


def summarize(output, mode="events", data=None, folder=None, definition=None):
    output = Path(output).resolve()
    data = data or context(output)
    anchors = expected_anchors(data, mode)
    definition = definition or dict(schema="splitter_next_score_v1", signature=data["signature"], kind=mode, month="202608",
                      model_hashes={"model_sets.pkl": data["fit"]["model_sha256"]},
                      anchors=anchors, primary_anchors=data["primary"],
                      model_stages={name: sorted(parts) for name, parts in data["models"].items()},
                      diagnostic_models=data["contract"]["diagnostic_models"],
                      full_network_universe=data["contract"]["full_network_universe"],
                      all_objects_primary=True, last_allowed_sample="T-15min", source_run=data["contract"]["parent"])
    folder = folder or output / "scores" / mode / value_digest(definition)[:20]
    replay, common = data["runtime"].replay, data["runtime"].common
    trajectories, manifests, windows, ties = [], [], [], []
    folder.mkdir(parents=True, exist_ok=True)
    pending_path = folder / "top50.csv.gz.pending"
    first = True
    with gzip.open(pending_path, "wt", encoding="utf-8", newline="") as stream:
        for anchor in anchors:
            status, problems, stamps = common.window_status(data["contract"]["parent"], anchor)
            proof = checkpoint(output, data["signature"], anchor, stamps) if status == "ready" else None
            windows.append(dict(anchor=anchor, primary=anchor in set(data["primary"]), status=status,
                                problems=json.dumps(problems), committed=proof is not None))
            if proof is None:
                continue
            value = checkpoint(output, data["signature"], anchor, stamps, read=True)
            value["top50"].to_csv(stream, index=False, header=first)
            first = False
            trajectories.append(value["trajectory"])
            ties.extend(value["ties"])
            manifests.append(proof)
        if first:
            pd.DataFrame(columns=replay.TOP_COLUMNS).to_csv(stream, index=False)
    pending_path.replace(folder / "top50.csv.gz")
    trajectory = pd.concat(trajectories, ignore_index=True) if trajectories else pd.DataFrame(columns=replay.TRAJECTORY_COLUMNS)
    committed = {item["anchor"] for item in manifests}
    complete = set(anchors) <= committed
    primary_complete = set(data["primary"]) <= committed
    stages = {name: sorted(parts) for name, parts in data["models"].items()}
    metrics = replay.event_metrics(trajectory, data["ledger"], data["mapped"], stages,
                                    complete and primary_complete, committed)
    summary, coverage = replay.summaries(metrics, complete and primary_complete)
    paired, intervals = replay.paired_changes(metrics,
        references=["selected_preaug", "same_samples_c_0p001", "s3_counter_lr_preaug"], complete=complete and primary_complete)
    fixed, entries = replay.trajectory_reports(trajectory, data["ledger"], data["mapped"], stages, committed,
                                               pd.Timestamp("2026-08-01"))
    for name, frame in [("event_metrics.csv",metrics), ("event_summary.csv",summary), ("stage_summary.csv",summary),
                        ("all_source_coverage.csv",coverage), ("paired_event_changes.csv",paired),
                        ("paired_confidence_intervals.csv",intervals), ("fixed_lead_metrics.csv",fixed),
                        ("earliest_entries.csv",entries), ("target_trajectories.csv.gz",trajectory),
                        ("window_audit.csv",pd.DataFrame(windows)), ("replay_manifest.csv",pd.DataFrame(manifests)),
                        ("score_ties.csv",pd.DataFrame(ties))]:
        atomic_csv(folder/name, frame)
    dispositions = data["calendar"].copy()
    dispositions["formal_eligible"] = dispositions.event_id.isin(data["ledger"].event_id)
    dispositions["exclusion_reason"] = np.where(dispositions.formal_eligible, "", "original_24h_or_cross_month_boundary")
    atomic_csv(folder / "source_cohort.csv", dispositions)
    calendar_primary = set(str(pd.Timestamp(t)) for t in data["calendar_mapped"].decision_time)
    calendar_complete = calendar_primary <= committed
    calendar_metrics = replay.event_metrics(trajectory, data["calendar"], data["calendar_mapped"], stages,
                                            calendar_complete, committed)
    _, calendar_summary = replay.summaries(calendar_metrics, calendar_complete)
    atomic_csv(folder / "calendar_event_metrics.csv", calendar_metrics)
    atomic_csv(folder / "calendar_all_source_coverage.csv", calendar_summary)
    seconds = pd.Series([m["seconds"] for m in manifests], dtype=float)
    audit = dict(schema="splitter_next_score_v1", signature=data["signature"], complete=bool(complete and primary_complete),
                 validation_complete=bool(complete and primary_complete), trajectory_complete=bool(mode=="month" and complete),
                 model_training_complete=True,
                 primary_anchors_complete=primary_complete, expected_anchors=len(anchors), committed_anchors=len(committed),
                 expected_primary_anchors=len(data["primary"]), missing_primary_anchors=sorted(set(data["primary"])-committed),
                 models=list(stages), model_hashes=definition["model_hashes"], month="202608", scoring_mode=mode,
                 full_network_universe=data["contract"]["full_network_universe"],
                 source_events=len(data["ledger"]), calendar_source_events=len(data["calendar"]),
                 calendar_primary_complete=calendar_complete, diagnostic_models=data["contract"]["diagnostic_models"],
                 per_anchor_seconds_p50=float(seconds.median()) if len(seconds) else None,
                 per_anchor_seconds_p95=float(seconds.quantile(.95)) if len(seconds) else None,
                 per_anchor_seconds_max=float(seconds.max()) if len(seconds) else None,
                 peak_worker_rss_mb=max((m["worker_peak_rss_mb"] for m in manifests), default=None),
                 meets_15m_compute_budget=bool(len(seconds) and seconds.max()<900),
                 limits=["August is development only", "Unmatched OM is not confirmed false alarm",
                         "Current topology substitutes history", "No candidate replacement is automatic",
                         "Only month replay can establish full continuous trajectories/workload",
                         "Compute timing excludes live collection/cache updates"])
    atomic_json(folder / "score_audit.json", audit)
    atomic_json(folder / "score_contract.json", definition)
    atomic_json(output / f"m1_{mode}_latest.json", dict(directory=str(folder), signature=data["signature"], month="202608"))
    if mode == "month":
        atomic_json(output / "refit_202608_latest.json", dict(directory=str(folder), signature=data["signature"], month="202608", token="M1"))
    print(f"[M1 summary] {mode} complete={audit['complete']} scored={len(committed)}/{len(anchors)}", flush=True)
    return folder
