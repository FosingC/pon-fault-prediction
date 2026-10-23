"""Resumable full-network base scoring and exact rank-fusion comparisons."""
from __future__ import annotations

import gzip
import json
import multiprocessing
import os
from pathlib import Path
import pickle
import resource
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

import models_m2
from followup_common import SourceFiles, atomic_csv, atomic_json, digest, require, value_digest, writer_lock
from rank_fusion import all_comparisons, selected_comparisons

LEADS = (0, 15, 30, 60, 90, 120, 180, 360)
WORKER = None
THREAD_LIMIT = None


def build_context(output, phase, selected=False):
    require(phase in models_m2.PHASES, "Invalid phase")
    data = models_m2.context(output)
    base, fit = models_m2.load_phase(output, phase)
    rt, c = data["runtime"], data["contract"]
    ledger, mapped, anchors = rt.common.evaluation_context(c["source_run"], phase)
    month = models_m2.MONTHS[phase]
    start = pd.Timestamp(month[:4] + "-" + month[4:] + "-01")
    end = start + pd.offsets.MonthBegin(1)
    calendar = data["ledger"][data["ledger"].detected_time.ge(start) & data["ledger"].detected_time.lt(end)].copy()
    calendar_mapped = data["mapped"][data["mapped"].event_id.isin(calendar.event_id)].copy()
    selection = load_selection(output, c) if selected else None
    if selected:
        require(selection["complete"] is True and selection["contract_sha256"] == value_digest(c), "No matching frozen M2 selection")
        names = ["selected", "s3_m2_selected", "s2_m2_selected", "combined_m2_selected"]
    else:
        names = [*base, "s3_rank_w025", "s3_rank_w050", "s3_rank_w075"]
    models = {name: {"S2": {}, "S3": {}} for name in names}
    raw_sig = value_digest(dict(contract=value_digest(c), phase=phase, model_sha256=fit["model_sha256"],
                                array_order=c["candidate_order_sha256"]))
    signature = value_digest(dict(raw_signature=raw_sig, selection=selection, models=names,
                                  mapped=calendar_mapped.to_json(orient="records", date_format="iso"),
                                  calendar=calendar.to_json(orient="records", date_format="iso"), cutoff="T-15min",
                                  tie_break="score descending/object_id ascending"))
    data.update(base_models=base, models=models, fit=fit, phase=phase, month=month,
                formal_ledger=ledger, formal_mapped=mapped, calendar=calendar, calendar_mapped=calendar_mapped,
                primary=sorted(str(pd.Timestamp(a["anchor"])) for a in anchors), selection=selection,
                raw_signature=raw_sig, signature=signature, selected=selected)
    return data


def expected_anchors(data, mode):
    require(mode in ("events", "leads", "month"), "Invalid scoring mode")
    if mode == "events":
        return data["primary"]
    if mode == "leads":
        return sorted({str((pd.Timestamp(t) - pd.Timedelta(minutes=m) - pd.Timedelta(nanoseconds=1)).floor("15min"))
                       for t in data["formal_ledger"].detected_time for m in LEADS})
    start = pd.Timestamp(data["month"][:4] + "-" + data["month"][4:] + "-01")
    return [str(t) for t in pd.date_range(start, start + pd.offsets.MonthBegin(1), freq="15min", inclusive="left")]


def _files(output, data, anchor, raw=False):
    root = Path(output) / ("full_scores" if raw else "checkpoints") / (data["raw_signature"] if raw else data["signature"])[:20]
    name = pd.Timestamp(anchor).strftime("%Y%m%dT%H%M%S")
    return root / (name + (".npz" if raw else ".pkl")), root / (name + ".json")


def _proof(output, data, anchor, stamps, raw=False):
    path, marker = _files(output, data, anchor, raw)
    if not marker.exists():
        return None
    meta = models_m2._json(marker)
    signature = data["raw_signature"] if raw else data["signature"]
    require(meta["signature"] == signature and meta["anchor"] == anchor and meta["cache_stamps"] == stamps,
            "Checkpoint inputs changed: " + anchor)
    require(path.is_file() and digest(path) == meta["sha256"], "Damaged checkpoint: " + str(path))
    return meta


def _save_raw(output, data, anchor, stamps, scores, observed, seconds):
    path, marker = _files(output, data, anchor, True)
    path.parent.mkdir(parents=True, exist_ok=True)
    s2 = np.asarray([x["stage"] == "S2" for x in data["candidates"]])
    parts = dict(selected_s2=scores["selected"][s2], selected_s3=scores["selected"][~s2],
                 counter_s3=scores["s3_counter_lr"][~s2], mlp_s3=scores["s3_mlp"][~s2],
                 hgb_s2=scores["s2_histgb"][s2], observed=observed)
    temp = path.with_name(path.name + ".pending")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **parts)
    temp.replace(path)
    meta = dict(signature=data["raw_signature"], anchor=anchor, cache_stamps=stamps,
                sha256=digest(path), original_feature_and_base_score_seconds=seconds,
                candidate_order_sha256=data["contract"]["candidate_order_sha256"], arrays_bytes=path.stat().st_size,
                score_precision="float64; complete stage universe")
    atomic_json(marker, meta)
    return meta


def _read_raw(output, data, anchor, meta):
    path, _ = _files(output, data, anchor, True)
    require(meta["candidate_order_sha256"] == data["contract"]["candidate_order_sha256"], "Full-score row order changed")
    s2 = np.asarray([x["stage"] == "S2" for x in data["candidates"]])
    with np.load(path, allow_pickle=False) as z:
        selected = np.empty(len(s2), dtype=float)
        selected[s2], selected[~s2] = z["selected_s2"], z["selected_s3"]
        result = {name:selected.copy() for name in data["base_models"]}
        result["s3_counter_lr"][~s2] = z["counter_s3"]
        result["s3_mlp"][~s2] = z["mlp_s3"]
        result["s2_histgb"][s2] = z["hgb_s2"]
        observed = z["observed"].copy()
    require(len(observed) == len(s2) and (observed >= 0).all(), "Invalid saved observation mask")
    require(all(np.isfinite(x).all() for x in result.values()), "Non-finite saved full scores")
    return result, observed


def _initialize(output, phase, selected, signature):
    global WORKER, THREAD_LIMIT
    from threadpoolctl import threadpool_limits
    THREAD_LIMIT = threadpool_limits(limits=1)
    data = build_context(output, phase, selected)
    require(data["signature"] == signature, "Worker model/data signature changed")
    WORKER = (str(output), data)


def _one(anchor):
    output, data = WORKER
    rt, parent = data["runtime"], data["contract"]["source_run"]
    status, problems, stamps = rt.common.window_status(parent, anchor)
    require(status == "ready", "Unavailable window: " + str(problems))
    old = _proof(output, data, anchor, stamps)
    if old:
        return old
    start = time.perf_counter()
    raw = _proof(output, data, anchor, stamps, True)
    raw_reused = raw is not None
    if raw:
        base_scores, observed = _read_raw(output, data, anchor, raw)
    else:
        offline, present = rt.common.read_window(parent, anchor)
        base_scores, observed = rt.replay.score_arrays(offline, present, data["candidates"], data["base_models"],
                                                     batch_size=int(data["original"].get("batch_size", 2048)))
        raw = _save_raw(output, data, anchor, stamps, base_scores, observed, time.perf_counter()-start)
    scores = (selected_comparisons(base_scores, data["candidates"], data["selection"]["choices"])
              if data["selected"] else all_comparisons(base_scores, data["candidates"]))
    targets = rt.replay.trajectory_targets(data["calendar_mapped"], anchor, 375)
    top, trajectory, ties = rt.replay.compact_rankings(anchor, data["candidates"], scores, observed, targets, data["models"])
    require(stamps == rt.common.window_status(parent, anchor)[2], "Cache changed during scoring")
    path, marker = _files(output, data, anchor)
    rt.common.atomic_pickle(path, dict(top50=top, trajectory=trajectory, ties=ties))
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    seconds = time.perf_counter()-start
    item = dict(signature=data["signature"], anchor=anchor, cache_stamps=stamps,
                sha256=digest(path), seconds=seconds, full_scores_reused=raw_reused,
                original_feature_and_base_score_seconds=raw["original_feature_and_base_score_seconds"],
                worker_peak_rss_mb=float(rss/(1024*1024) if sys.platform == "darwin" else rss/1024))
    atomic_json(marker, item)
    return item


def execute(output, phase, mode="events", workers=2, limit_anchors=0, selected=False):
    require(1 <= int(workers) <= 4 and int(limit_anchors) >= 0, "workers must be 1..4; limit must be nonnegative")
    require(mode != "month" or selected, "Month replay requires frozen selected candidates (at most two per stage)")
    require(not selected or mode != "events", "Preserve all-candidate event evidence; selected-only scoring is for leads/month")
    output = Path(output).resolve()
    data = build_context(output, phase, selected)
    anchors = expected_anchors(data, mode)
    chosen = anchors[:limit_anchors] if limit_anchors else anchors
    with writer_lock(output):
        pending = []
        for anchor in chosen:
            status, _, stamps = data["runtime"].common.window_status(data["contract"]["source_run"], anchor)
            if status == "ready" and _proof(output, data, anchor, stamps) is None:
                pending.append(anchor)
        print(f"[M2 plan] {phase}/{mode} selected={len(chosen)} expected={len(anchors)} pending={len(pending)}", flush=True)
        if workers == 1:
            _initialize(output, phase, selected, data["signature"])
            for i, anchor in enumerate(pending, 1):
                result = _one(anchor)
                print(f"[M2 score] {i}/{len(pending)} {anchor} seconds={result['seconds']:.1f}", flush=True)
        elif pending:
            with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                                     initializer=_initialize, initargs=(output, phase, selected, data["signature"])) as pool:
                jobs = [pool.submit(_one, a) for a in pending]
                for i, future in enumerate(as_completed(jobs), 1):
                    result = future.result()
                    print(f"[M2 score] {i}/{len(pending)} {result['anchor']} seconds={result['seconds']:.1f}", flush=True)
        return summarize(output, data, mode)


def summarize(output, data, mode):
    anchors = expected_anchors(data, mode)
    stages = {name:sorted(parts) for name, parts in data["models"].items()}
    definition = dict(schema="splitter_followup_score_v1", signature=data["signature"], kind=mode,
                      phase=data["phase"], month=data["month"], anchors=anchors, primary_anchors=data["primary"],
                      model_hashes={f"models/{data['phase']}/model_sets.pkl":data["fit"]["model_sha256"]},
                      model_stages=stages, model_roles={name:dict(selected="baseline",s3_mlp="mlp",s3_counter_lr="counter_lr",s2_histgb="histgb").get(name,"rank_fusion") for name in stages},
                      full_network_universe=data["contract"]["full_network_universe"], source_run=data["contract"]["source_run"],
                      all_objects_primary=True, last_allowed_sample="T-15min", selected_candidates=data["selected"],
                      fusion_definition="full S3 ranks; per-time/object_id tie-break; MLP weights .25/.5/.75; endpoints preserve raw scores")
    folder = Path(output) / "scores" / data["phase"] / mode / value_digest(definition)[:20]
    folder.mkdir(parents=True, exist_ok=True)
    rt, parent = data["runtime"], data["contract"]["source_run"]
    windows, manifests, trajectories, ties = [], [], [], []
    tmp = folder / "top50.csv.gz.pending"
    first = True
    with gzip.open(tmp, "wt", encoding="utf-8", newline="") as stream:
        for anchor in anchors:
            status, problems, stamps = rt.common.window_status(parent, anchor)
            proof = _proof(output, data, anchor, stamps) if status == "ready" else None
            windows.append(dict(anchor=anchor, primary=anchor in set(data["primary"]), status=status,
                                problems=json.dumps(problems), committed=proof is not None))
            if proof is None:
                continue
            path, _ = _files(output, data, anchor)
            with path.open("rb") as f:
                value = pickle.load(f)
            value["top50"].to_csv(stream, index=False, header=first)
            first = False
            trajectories.append(value["trajectory"])
            ties.extend(value["ties"])
            manifests.append(proof)
        if first:
            pd.DataFrame(columns=rt.replay.TOP_COLUMNS).to_csv(stream, index=False)
    tmp.replace(folder / "top50.csv.gz")
    trajectory = pd.concat(trajectories, ignore_index=True) if trajectories else pd.DataFrame(columns=rt.replay.TRAJECTORY_COLUMNS)
    committed = {m["anchor"] for m in manifests}
    complete = set(anchors) <= committed and set(data["primary"]) <= committed
    metrics = rt.replay.event_metrics(trajectory, data["formal_ledger"], data["formal_mapped"], stages, complete, committed)
    summary, coverage = rt.replay.summaries(metrics, complete)
    paired, intervals = rt.replay.paired_changes(metrics, references=["selected"], complete=complete)
    start = pd.Timestamp(data["month"][:4] + "-" + data["month"][4:] + "-01")
    fixed, entries = rt.replay.trajectory_reports(trajectory, data["formal_ledger"], data["formal_mapped"], stages, committed, start)
    for name, frame in [("event_metrics.csv",metrics), ("event_summary.csv",summary), ("stage_summary.csv",summary),
                        ("all_source_coverage.csv",coverage), ("paired_event_changes.csv",paired),
                        ("paired_confidence_intervals.csv",intervals), ("fixed_lead_metrics.csv",fixed),
                        ("earliest_entries.csv",entries), ("target_trajectories.csv.gz",trajectory),
                        ("window_audit.csv",pd.DataFrame(windows)), ("replay_manifest.csv",pd.DataFrame(manifests)),
                        ("score_ties.csv",pd.DataFrame(ties))]:
        atomic_csv(folder / name, frame)
    cohort = data["calendar"].copy()
    cohort["formal_eligible"] = cohort.event_id.isin(data["formal_ledger"].event_id)
    cohort["exclusion_reason"] = np.where(cohort.formal_eligible, "", "original_24h_or_cross_month_boundary")
    atomic_csv(folder / "source_cohort.csv", cohort)
    calendar_complete = set(str(pd.Timestamp(t)) for t in data["calendar_mapped"].decision_time) <= committed
    calendar_metrics = rt.replay.event_metrics(trajectory, data["calendar"], data["calendar_mapped"], stages, calendar_complete, committed)
    _, calendar_coverage = rt.replay.summaries(calendar_metrics, calendar_complete)
    atomic_csv(folder / "calendar_event_metrics.csv", calendar_metrics)
    atomic_csv(folder / "calendar_all_source_coverage.csv", calendar_coverage)
    seconds = pd.Series([m["seconds"] for m in manifests], dtype=float)
    original_seconds = pd.Series([m["original_feature_and_base_score_seconds"] for m in manifests], dtype=float)
    audit = dict(schema=definition["schema"], signature=data["signature"], model_hashes=definition["model_hashes"],
                 complete=complete, validation_complete=complete, model_training_complete=True,
                 primary_anchors_complete=set(data["primary"]) <= committed,
                 trajectory_complete=mode=="month" and complete, expected_anchors=len(anchors), committed_anchors=len(committed),
                 expected_primary_anchors=len(data["primary"]), missing_primary_anchors=sorted(set(data["primary"])-committed),
                 month=data["month"], scoring_mode=mode, source_events=len(data["formal_ledger"]),
                 calendar_source_events=len(data["calendar"]), calendar_primary_complete=calendar_complete,
                 models=list(stages), full_network_universe=definition["full_network_universe"],
                 per_anchor_seconds_p50=float(seconds.median()) if len(seconds) else None,
                 per_anchor_seconds_max=float(seconds.max()) if len(seconds) else None,
                 original_base_compute_seconds_max=float(original_seconds.max()) if len(original_seconds) else None,
                 meets_15m_compute_budget=None, timing_status="not assessed for deployment; base score reuse is separately recorded",
                 limitations=["development months only", "unmatched OM is not a confirmed false alarm", "current topology substitutes history",
                              "original full score computation and derived ranking timing must not be confused"])
    atomic_json(folder / "score_contract.json", definition)
    audit["export_hashes"] = {name:digest(folder/name) for name in
                             ("score_contract.json","event_metrics.csv","target_trajectories.csv.gz",
                              "top50.csv.gz","replay_manifest.csv","window_audit.csv")}
    atomic_json(folder / "score_audit.json", audit)
    pointer = dict(directory=str(folder.resolve()), signature=data["signature"], month=data["month"])
    atomic_json(Path(output) / f"m2_{data['phase']}_{mode}_latest.json", pointer)
    if mode == "month":
        atomic_json(Path(output) / f"refit_{data['month']}_latest.json", pointer)
    print(f"[M2 summary] {data['phase']}/{mode} complete={complete} scored={len(committed)}/{len(anchors)}", flush=True)
    return folder


def _event_metrics(output, phase):
    pointer = models_m2._json(Path(output) / f"m2_{phase}_events_latest.json")
    folder = Path(pointer["directory"])
    audit = models_m2._json(folder / "score_audit.json")
    definition = models_m2._json(folder / "score_contract.json")
    _, fit = models_m2.load_phase(output, phase)
    require(audit["complete"] is True and pointer["signature"] == audit["signature"] == definition["signature"], "Incomplete/mixed validation: " + phase)
    expected = {f"models/{phase}/model_sets.pkl":fit["model_sha256"]}
    require(audit["model_hashes"] == definition["model_hashes"] == expected, "Different candidate weights: " + phase)
    for name in ("event_metrics.csv","score_contract.json"):
        require(audit.get("export_hashes",{}).get(name) == digest(folder/name), "Changed scored export: " + phase + "/" + name)
    return pd.read_csv(folder / "event_metrics.csv"), dict(score_contract=digest(folder/"score_contract.json"),
                                                          event_metrics=digest(folder/"event_metrics.csv"))


def _totals(metrics, name, stage):
    d = metrics[metrics.model_name.eq(name) & metrics.stage.eq(stage) & metrics.board.eq("all_objects")]
    require(len(d) > 0 and d.event_id.is_unique, "Missing/duplicated model-stage event metrics")
    return dict(any50=int(d.any_hit_top50.sum()), all50=int(d.all_mapped_hit_top50.sum()), any10=int(d.any_hit_top10.sum()))


def _selection_report(output, c):
    """Use March/April/July only. August is not read, even to break a tie."""
    output = Path(output)
    metrics, inputs = {}, {}
    for phase in ("march", "april", "july"):
        metrics[phase], inputs[phase] = _event_metrics(output, phase)
    decision, gates = {}, []
    names = dict(S2=["selected", "s2_histgb"], S3=["selected", "s3_rank_w025", "s3_rank_w050", "s3_rank_w075", "s3_mlp"])
    for stage, candidates in names.items():
        eligible = ["selected"]
        baseline = {p:_totals(m, "selected", stage) for p,m in metrics.items()}
        for name in candidates[1:]:
            results = {p:_totals(m, name, stage) for p,m in metrics.items()}
            nondeclining = sum(results[p]["any50"] >= baseline[p]["any50"] for p in metrics)
            pooled_gain = sum(results[p]["any50"] - baseline[p]["any50"] for p in metrics)
            pooled_all_gain = sum(results[p]["all50"] - baseline[p]["all50"] for p in metrics)
            passed = nondeclining >= 2 and pooled_gain > 0 and pooled_all_gain >= 0 and \
                     results["july"]["any50"] >= baseline["july"]["any50"] and results["july"]["all50"] >= baseline["july"]["all50"]
            gates.append(dict(stage=stage, model_name=name, passed=passed, nondeclining_months=nondeclining,
                              pooled_any50_gain=pooled_gain, pooled_all50_gain=pooled_all_gain,
                              results=results, reference=baseline))
            if passed:
                eligible.append(name)
        # Stable order prefers the original model when all decision metrics tie.
        chosen = max(eligible, key=lambda name:tuple(_totals(metrics["july"], name, stage)[k] for k in ("any50", "all50", "any10")))
        if stage == "S2":
            decision[stage] = dict(model_name=chosen, use_histgb=chosen == "s2_histgb")
        else:
            weights = dict(selected=0., s3_mlp=1., s3_rank_w025=.25, s3_rank_w050=.5, s3_rank_w075=.75)
            decision[stage] = dict(model_name=chosen, weight=weights[chosen])
    report = dict(complete=True, contract_sha256=value_digest(c), selection_phases=["march", "april", "july"],
                  excluded_phases=["june", "preaug"], choices=decision, gates=gates, selection_inputs=inputs,
                  rule="two of three nondeclining, pooled gain>0, pooled all-target nondeclining, July any/all nondeclining; July lexicographic Top50/all/Top10",
                  needs_new_month_replay=decision["S2"]["use_histgb"] or decision["S3"]["weight"] > 0,
                  deployment_ready=False, august_use="confirmation only, no reselection")
    return report


def select(output):
    output = Path(output)
    c = models_m2.load_contract(output)
    report = _selection_report(output, c)
    with writer_lock(output):
        path = output / "selection_audit.json"
        if path.exists():
            require(models_m2._json(path) == report, "Selection inputs changed; preserve old output")
        else:
            atomic_json(path, report)
        atomic_json(output / "selection_commit.json", dict(selection_sha256=digest(path), contract_sha256=value_digest(c)))
    print("[M2 selection] " + json.dumps(report["choices"]), flush=True)
    return report


def load_selection(output, contract=None):
    output = Path(output)
    c = contract or models_m2.load_contract(output)
    path = output / "selection_audit.json"
    report, seal = models_m2._json(path), models_m2._json(output/"selection_commit.json")
    require(seal["selection_sha256"] == digest(path) and seal["contract_sha256"] == value_digest(c), "Selection publication changed")
    require(report == _selection_report(output, c), "Selection choices do not reproduce from frozen rolling/July scores")
    return report


def confirm_august(output):
    c = models_m2.load_contract(output)
    selection = load_selection(output, c)
    require(selection["contract_sha256"] == value_digest(c), "Selection contract mismatch")
    august, inputs = _event_metrics(output, "preaug")
    july, _ = _event_metrics(output, "july")
    checks = []
    for stage, choice in selection["choices"].items():
        name = choice["model_name"]
        before, after = _totals(august, "selected", stage), _totals(august, name, stage)
        july_gain = _totals(july, name, stage)["any50"] - _totals(july, "selected", stage)["any50"]
        gain = after["any50"] - before["any50"]
        unchanged = name == "selected"
        passed = unchanged or (gain >= 0 and after["all50"] >= before["all50"] and (gain > 0 or july_gain > 0))
        checks.append(dict(stage=stage, model_name=name, before=before, after=after, july_any50_gain=july_gain,
                           august_any50_gain=gain, unchanged_control=unchanged, development_gate_passed=passed))
    report = dict(complete=True, selection_sha256=digest(Path(output)/"selection_audit.json"), inputs=inputs,
                  checks=checks, eligible_for_selected_month_replay=bool(selection["needs_new_month_replay"] and all(x["development_gate_passed"] for x in checks)),
                  deployment_ready=False, interpretation="August development confirmation; no alpha/epoch reselection; independent month and workload evidence still required")
    with writer_lock(output):
        atomic_json(Path(output) / "august_confirmation.json", report)
    return report


def verify_controls(output, phase, anchors=2):
    """Compare actual rescored controls against the untouched archived score rows."""
    require(int(anchors) >= 2, "Control parity requires at least two actual anchors")
    c = models_m2.load_contract(output)
    p = models_m2._json(Path(output) / f"m2_{phase}_events_latest.json")
    folder = Path(p["directory"])
    manifest = pd.read_csv(folder/"replay_manifest.csv")
    selected_anchors = sorted(set(manifest.anchor.astype(str)))[:int(anchors)]
    require(len(selected_anchors) == int(anchors), "Not enough computed anchors for control parity")
    if phase == "preaug":
        reference_root = c["m1_run"]
        pointer_name = "m1_month_latest.json"
        reference_models = {(name,stage):name+"_preaug" for name in ("selected","s3_counter_lr","s3_mlp") for stage in ("S2","S3")}
    else:
        reference_root, pointer_name = c["source_run"], phase + "_latest.json"
        ch = c["choices"]
        reference_models = {("selected",s):ch["champions"][s]["name"] for s in ("S2","S3")}
        reference_models.update({("s3_mlp","S3"):ch["mlp"]["name"],
                                 ("s3_counter_lr","S3"):ch["counter_lr_name"],
                                 ("s2_histgb","S2"):ch["histgb"]["name"]})
    keys = ["decision_time","model_name","board","stage","object_id"]
    dtypes = {k:str for k in ("object_id","pon_key","splitter_core_id")}
    new = pd.read_csv(folder/"top50.csv.gz",dtype=dtypes)
    new = new[new.decision_time.isin(selected_anchors)].copy()
    new["reference_model"] = [reference_models.get((n,s)) for n,s in zip(new.model_name,new.stage)]
    new = new[new.reference_model.notna()].copy()
    new["model_name"] = new.reference_model
    # Different aliases can point to the same frozen stage artifact.
    new = new.drop(columns="reference_model").drop_duplicates(keys).sort_values(keys).reset_index(drop=True)
    with SourceFiles(reference_root) as src:
        rp = src.read_json(pointer_name)
        parts = str(rp["directory"]).replace("\\","/").strip("/").split("/")
        directories = ["/".join(parts[i:]) for i in range(len(parts)) if src.exists("/".join(parts[i:])+"/score_audit.json")]
        require(len(directories) == 1, "Archived reference pointer is ambiguous")
        member = directories[0] + "/top50.csv.gz"
        wanted = set(zip(new.model_name,new.stage))
        chunks = []
        with src.open_binary(member) as stream:
            for chunk in pd.read_csv(stream,chunksize=100000,dtype=dtypes):
                mask = chunk.decision_time.isin(selected_anchors) & pd.Series([(n,s) in wanted for n,s in zip(chunk.model_name,chunk.stage)],index=chunk.index)
                if mask.any():chunks.append(chunk[mask])
        require(bool(chunks), "Archived control score rows are missing")
        old = pd.concat(chunks,ignore_index=True).sort_values(keys).reset_index(drop=True)
        require(not old.duplicated(keys).any() and not new.duplicated(keys).any(), "Duplicate control score keys")
        pd.testing.assert_frame_equal(old[keys],new[keys],check_dtype=False)
        for col in ("rank","universe_size","affected_observed_24h","affected_onus","control_onus"):
            np.testing.assert_array_equal(old[col],new[col])
        np.testing.assert_allclose(old.risk_score,new.risk_score,rtol=1e-10,atol=1e-12)
        report = dict(complete=True, phase=phase, anchors=selected_anchors, rows=len(new),
                      source_member=member, reference_signature=rp.get("signature"),
                      new_signature=p["signature"], source_uncompressed_sha256=src.file_digest(member),
                      compared_keys_sha256=value_digest(new[keys].to_dict("records")),
                      max_absolute_score_difference=float(np.max(np.abs(old.risk_score.to_numpy()-new.risk_score.to_numpy()))),
                      scope="Only the listed anchor rows; source file digest is a snapshot, not a hash of future full exports")
    with writer_lock(output):
        atomic_json(Path(output)/f"control_parity_{phase}.json",report)
    return report
