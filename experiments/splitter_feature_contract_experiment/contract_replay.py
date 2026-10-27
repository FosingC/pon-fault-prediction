"""Shared A-D feature pass, full-network ranks and immutable replay checkpoints."""
from __future__ import annotations

import gzip
import multiprocessing
import pickle
import resource
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

import contract_io as io
import contract_training as training
from contract_features import VARIANTS
from contract_inference import score_arrays

LEADS = (0, 15, 30, 60, 90, 120, 180, 360)
WORKER = None
THREAD_LIMIT = None


def load_selection(output):
    path = Path(output) / "selection_audit.json"
    selection, seal = io.read_json(path), io.read_json(Path(output) / "selection_commit.json")
    io.require(seal["sha256"] == io.digest(path), "Frozen feature selection changed")
    io.require(selection["contract_sha256"] == io.value_digest(io.load_contract(output)), "Wrong selection contract")
    for item in selection["inputs"].values():
        io.require(io.digest(item["path"]) == item["sha256"] and io.digest(item["audit_path"]) == item["audit_sha256"], "Selection evidence changed")
    current, inputs = {}, {}
    for phase in ("march", "april", "july"):
        current[phase], inputs[phase] = read_metrics(output, phase)
    expected = selection_report(current, selection["contract_sha256"], inputs)
    io.require(io.value_digest(expected) == io.value_digest(selection), "Selection no longer reproduces from frozen scores")
    return selection


def build_context(output, phase, selected=False):
    io.require(phase in io.PHASES, "Unknown phase")
    data = io.context(output)
    base, fit = training.load_phase(output, phase)
    c, rt = data["contract"], data["runtime"]
    ledger, mapped, anchors = rt.common.evaluation_context(c["source_run"], phase)
    month = io.MONTHS[phase]
    start = pd.Timestamp(month[:4] + "-" + month[4:] + "-01")
    calendar = data["ledger"].loc[data["ledger"].detected_time.ge(start) &
                                  data["ledger"].detected_time.lt(start + pd.offsets.MonthBegin(1))].copy()
    calendar_mapped = data["mapped"][data["mapped"].event_id.isin(calendar.event_id)].copy()
    selection = load_selection(output) if selected else None
    if selected:
        # A plus the frozen per-stage winner; at most two candidates per stage.
        chosen = {s: selection["choices"][s] for s in ("S2", "S3")}
        models = {"A": base["A"], "selected": {s: base[chosen[s]][s] for s in chosen}}
    else:
        models = base
    signature = io.value_digest(dict(contract=io.value_digest(c), phase=phase, fit=fit["model_sha256"],
        selected=selection, models=list(models), calendar=calendar.to_json(orient="records", date_format="iso"),
        mapped=calendar_mapped.to_json(orient="records", date_format="iso"), tie="score descending, object_id ascending"))
    data.update(phase=phase, models=models, fit=fit, month=month, selection=selection, signature=signature,
                formal_ledger=ledger, formal_mapped=mapped, calendar=calendar, calendar_mapped=calendar_mapped,
                primary=sorted(str(pd.Timestamp(a["anchor"])) for a in anchors), selected=selected)
    return data


def expected_anchors(data, mode):
    io.require(mode in ("smoke", "events", "leads", "month"), "Unknown scoring mode")
    if mode == "events":
        return data["primary"]
    if mode == "smoke":
        ready = [a for a in data["primary"] if data["runtime"].common.window_status(data["contract"]["source_run"], a)[0] == "ready"]
        io.require(len(ready) >= 2, "Smoke requires two complete full-network anchors")
        return ready[:2]
    if mode == "leads":
        return sorted({str((pd.Timestamp(t) - pd.Timedelta(minutes=m) - pd.Timedelta(nanoseconds=1)).floor("15min"))
                       for t in data["formal_ledger"].detected_time for m in LEADS})
    start = pd.Timestamp(data["month"][:4] + "-" + data["month"][4:] + "-01")
    return [str(t) for t in pd.date_range(start, start + pd.offsets.MonthBegin(1), freq="15min", inclusive="left")]



def _paths(output, data, anchor):
    folder = Path(output) / "checkpoints" / data["signature"][:20]
    name = pd.Timestamp(anchor).strftime("%Y%m%dT%H%M%S")
    return folder / (name + ".pkl"), folder / (name + ".json")


def proof(output, data, anchor, stamps, parity=False):
    path, marker = _paths(output, data, anchor)
    if not marker.exists():
        return None
    meta = io.read_json(marker)
    io.require(meta["signature"] == data["signature"] and meta["anchor"] == anchor and meta["cache_stamps"] == stamps,
               "Checkpoint inputs/cache changed: " + anchor)
    io.require(path.is_file() and io.digest(path) == meta["sha256"], "Damaged scoring checkpoint")
    if parity and not meta.get("control_parity", {}).get("passed"):
        return None
    return meta


def _initialize(output, phase, selected, signature):
    global WORKER, THREAD_LIMIT
    from threadpoolctl import threadpool_limits
    THREAD_LIMIT = threadpool_limits(limits=1)
    data = build_context(output, phase, selected)
    io.require(data["signature"] == signature, "Worker startup contract/model signature changed")
    WORKER = (str(output), data)


def _one(task):
    anchor, parity = task
    output, data = WORKER
    rt, parent = data["runtime"], data["contract"]["source_run"]
    status, problems, stamps = rt.common.window_status(parent, anchor)
    io.require(status == "ready", "Missing window: " + str(problems))
    previous = proof(output, data, anchor, stamps, parity)
    if previous:
        return previous
    start = time.perf_counter()
    offline, present = rt.common.read_window(parent, anchor)
    scores, observed = score_arrays(offline, present, data["candidates"], data["models"], data["contract"]["batch_size"])
    pure_seconds = time.perf_counter() - start
    control = None
    if parity:
        legacy, old_observed = rt.replay.score_arrays(offline, present, data["candidates"], {"A":data["models"]["A"]},
                                                    batch_size=data["contract"]["batch_size"])
        differences, ranks_equal = {}, {}
        for stage in ("S2", "S3"):
            mask = np.asarray([g["stage"] == stage for g in data["candidates"]])
            names = np.asarray([g["object_id"] for g in data["candidates"]])[mask]
            differences[stage] = float(np.max(np.abs(legacy["A"][mask] - scores["A"][mask])))
            ranks_equal[stage] = bool(np.array_equal(rt.replay.ordered_ranks(legacy["A"][mask], names)[1],
                                                    rt.replay.ordered_ranks(scores["A"][mask], names)[1]))
        control = dict(passed=bool(np.array_equal(old_observed, observed)) and all(d <= 1e-12 for d in differences.values())
                        and all(ranks_equal.values()), max_abs_score_difference=differences, ranks_equal=ranks_equal,
                       observation_counts_equal=bool(np.array_equal(old_observed, observed)))
        io.require(control["passed"], "A differs from the actual installed original scorer: " + str(control))
    targets = rt.replay.trajectory_targets(data["calendar_mapped"], anchor, 375)
    top, trajectory, ties = rt.replay.compact_rankings(anchor, data["candidates"], scores, observed, targets, data["models"])
    io.require(stamps == rt.common.window_status(parent, anchor)[2], "Cache changed during scoring")
    path, marker = _paths(output, data, anchor)
    io.atomic_pickle(path, dict(top50=top, trajectory=trajectory, ties=ties))
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    item = dict(signature=data["signature"], anchor=anchor, cache_stamps=stamps, sha256=io.digest(path),
                seconds=time.perf_counter()-start, shared_feature_score_seconds=pure_seconds,
                worker_peak_rss_mb=float(rss / (1024 * 1024) if sys.platform == "darwin" else rss / 1024),
                control_parity=control, all_candidates_shared_one_cache_read=True)
    io.atomic_json(marker, item)
    return item


def smoke_report(output, phase):
    data = build_context(output, phase)
    expected = expected_anchors(data, "smoke")
    items = []
    for anchor in expected:
        status, _, stamps = data["runtime"].common.window_status(data["contract"]["source_run"], anchor)
        item = proof(output, data, anchor, stamps, parity=True) if status == "ready" else None
        io.require(item is not None, "Complete two-anchor parity smoke before full scoring: " + phase)
        items.append(item)
    return dict(complete=True, phase=phase, signature=data["signature"], anchors=expected,
                parity_passed=True, seconds=[m["shared_feature_score_seconds"] for m in items],
                worker_peak_rss_mb=[m["worker_peak_rss_mb"] for m in items],
                timing_is_two_anchor_screen_only=True)


def execute(output, phase, mode="events", workers=2, limit_anchors=0, selected=False):
    io.require(1 <= int(workers) <= 4 and int(limit_anchors) >= 0, "workers must be 1..4; limit nonnegative")
    io.require(mode != "month" or selected, "Month replay requires frozen per-stage selection")
    io.require(not selected or mode in ("month", "leads"), "Preserve all-variant event comparisons")
    if mode != "smoke":
        smoke_report(output, phase)
    output = Path(output).resolve()
    data = build_context(output, phase, selected)
    expected = expected_anchors(data, mode)
    chosen = expected[:limit_anchors] if limit_anchors else expected
    with io.writer_lock(output):
        pending = []
        for anchor in chosen:
            status, _, stamps = data["runtime"].common.window_status(data["contract"]["source_run"], anchor)
            if status == "ready" and proof(output, data, anchor, stamps, parity=mode == "smoke") is None:
                pending.append((anchor, mode == "smoke"))
        print(f"[contract score plan] {phase}/{mode} selected={len(chosen)} expected={len(expected)} pending={len(pending)}", flush=True)
        if workers == 1:
            _initialize(output, phase, selected, data["signature"])
            for i, task in enumerate(pending, 1):
                item = _one(task)
                print(f"[contract score] {i}/{len(pending)} {task[0]} seconds={item['seconds']:.1f}", flush=True)
        elif pending:
            with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                    initializer=_initialize, initargs=(output, phase, selected, data["signature"])) as pool:
                for i, future in enumerate(as_completed([pool.submit(_one, task) for task in pending]), 1):
                    item = future.result()
                    print(f"[contract score] {i}/{len(pending)} {item['anchor']} seconds={item['seconds']:.1f}", flush=True)
        folder = summarize(output, data, mode)
        if mode == "smoke":
            io.atomic_json(output / f"smoke_{phase}.json", smoke_report(output, phase))
        return folder


def summarize(output, data, mode):
    anchors = expected_anchors(data, mode)
    rt, parent = data["runtime"], data["contract"]["source_run"]
    stages = {name: sorted(parts) for name, parts in data["models"].items()}
    definition = dict(signature=data["signature"], phase=data["phase"], mode=mode, anchors=anchors,
                      models=stages, primary_anchors=data["primary"], model_sha256=data["fit"]["model_sha256"],
                      all_objects_primary=True, daily_hard_cap=None, last_allowed_sample="T-15min")
    folder = Path(output) / "scores" / data["phase"] / mode / io.value_digest(definition)[:20]
    folder.mkdir(parents=True, exist_ok=True)
    windows, manifests, trajectories, ties = [], [], [], []
    temporary = folder / "top50.csv.gz.pending"
    first = True
    with gzip.open(temporary, "wt", encoding="utf-8", newline="") as stream:
        for anchor in anchors:
            status, problems, stamps = rt.common.window_status(parent, anchor)
            item = proof(output, data, anchor, stamps) if status == "ready" else None
            windows.append(dict(anchor=anchor, primary=anchor in set(data["primary"]), status=status,
                                problems=str(problems), committed=item is not None))
            if item is None:
                continue
            path, _ = _paths(output, data, anchor)
            with path.open("rb") as source:
                value = pickle.load(source)
            value["top50"].to_csv(stream, index=False, header=first)
            first = False
            trajectories.append(value["trajectory"])
            ties.extend(value["ties"])
            manifests.append(item)
        if first:
            pd.DataFrame(columns=rt.replay.TOP_COLUMNS).to_csv(stream, index=False)
    temporary.replace(folder / "top50.csv.gz")
    trajectory = pd.concat(trajectories, ignore_index=True) if trajectories else pd.DataFrame(columns=rt.replay.TRAJECTORY_COLUMNS)
    committed = {item["anchor"] for item in manifests}
    anchors_complete = set(anchors) <= committed
    complete = anchors_complete and set(data["primary"]) <= committed
    metrics = rt.replay.event_metrics(trajectory, data["formal_ledger"], data["formal_mapped"], stages, complete, committed)
    summary, coverage = rt.replay.summaries(metrics, complete)
    paired, intervals = rt.replay.paired_changes(metrics, references=["A"], complete=complete)
    start = pd.Timestamp(data["month"][:4] + "-" + data["month"][4:] + "-01")
    fixed, entries = rt.replay.trajectory_reports(trajectory, data["formal_ledger"], data["formal_mapped"], stages, committed, start)
    for name, frame in (("event_metrics.csv",metrics), ("event_summary.csv",summary), ("all_source_coverage.csv",coverage),
        ("paired_event_changes.csv",paired), ("paired_confidence_intervals.csv",intervals),
        ("fixed_lead_metrics.csv",fixed), ("earliest_entries.csv",entries), ("target_trajectories.csv.gz",trajectory),
        ("window_audit.csv",pd.DataFrame(windows)), ("replay_manifest.csv",pd.DataFrame(manifests)), ("score_ties.csv",pd.DataFrame(ties))):
        io.atomic_csv(folder / name, frame)
    calendar_metrics = rt.replay.event_metrics(trajectory, data["calendar"], data["calendar_mapped"], stages,
        set(str(pd.Timestamp(t)) for t in data["calendar_mapped"].decision_time) <= committed, committed)
    io.atomic_csv(folder / "calendar_event_metrics.csv", calendar_metrics)
    cohort = data["calendar"].copy()
    cohort["formal_eligible"] = cohort.event_id.isin(data["formal_ledger"].event_id)
    io.atomic_csv(folder / "source_cohort.csv", cohort)
    if mode == "month":
        from contract_workload import report
        report(folder / "top50.csv.gz", data["mapped"], folder)
    audit = dict(complete=complete, anchors_complete=anchors_complete, signature=data["signature"], phase=data["phase"], mode=mode,
        expected_anchors=len(anchors), committed_anchors=len(committed), missing_primary_anchors=sorted(set(data["primary"])-committed),
        sensitivity_only=data["phase"] == "june", month=data["month"], model_sha256=data["fit"]["model_sha256"],
        full_network_universe=data["contract"]["full_network_universe"], all_objects_primary=True,
        per_anchor_shared_seconds_max=max((i["shared_feature_score_seconds"] for i in manifests), default=None),
        per_anchor_total_seconds_max=max((i["seconds"] for i in manifests), default=None),
        worker_peak_rss_mb=max((i["worker_peak_rss_mb"] for i in manifests), default=None),
        deployment_ready=False, limitations=["development months; not an independent test", "unknown OM is not confirmed false positive",
        "current topology substitutes history", "missing windows remain unavailable, never normal"])
    io.atomic_json(folder / "score_contract.json", definition)
    audit["export_hashes"] = {p.name: io.digest(p) for p in folder.iterdir() if p.is_file() and p.name != "score_audit.json"}
    io.atomic_json(folder / "score_audit.json", audit)
    io.atomic_json(Path(output) / f"{data['phase']}_{mode}_latest.json", dict(directory=str(folder.resolve()), signature=data["signature"]))
    print(f"[contract summary] {data['phase']}/{mode} complete={complete} scored={len(committed)}/{len(anchors)}", flush=True)
    return folder


def read_metrics(output, phase):
    data = build_context(output, phase)
    pointer = io.read_json(Path(output) / f"{phase}_events_latest.json")
    folder = Path(pointer["directory"])
    audit = io.read_json(folder / "score_audit.json")
    io.require(audit["signature"] == data["signature"] and audit["model_sha256"] == data["fit"]["model_sha256"], "Stale model scores")
    io.require(audit["complete"], "Selection requires complete full-network event anchors: " + phase)
    for name, sha in audit["export_hashes"].items():
        io.require(io.digest(folder / name) == sha, "Score export changed: " + name)
    for anchor in data["primary"]:
        status, _, stamps = data["runtime"].common.window_status(data["contract"]["source_run"], anchor)
        io.require(status == "ready" and proof(output, data, anchor, stamps) is not None,
                   "Selection cache/window is no longer valid: " + phase + "/" + anchor)
    return pd.read_csv(folder / "event_metrics.csv"), dict(path=str(folder / "event_metrics.csv"), sha256=io.digest(folder / "event_metrics.csv"),
        audit_path=str(folder / "score_audit.json"), audit_sha256=io.digest(folder / "score_audit.json"))


def selection_report(metrics, contract_sha256, inputs):
    """Only two complete rolling folds and July; June sensitivity/August excluded."""
    io.require(set(metrics) == {"march", "april", "july"}, "Do not use partial June or August for feature selection")
    choices, gates = {}, []
    def totals(phase, stage, name):
        rows = metrics[phase].loc[metrics[phase].model_name.eq(name) & metrics[phase].stage.eq(stage) & metrics[phase].board.eq("all_objects")]
        io.require(len(rows) > 0 and rows.event_id.is_unique, "Missing/duplicate paired event evidence")
        return tuple(int(rows[col].sum()) for col in ("any_hit_top50", "all_mapped_hit_top50", "any_hit_top10"))
    for stage in ("S2", "S3"):
        eligible = ["A"]
        base = {p: totals(p, stage, "A") for p in metrics}
        for name in VARIANTS[1:]:
            result = {p: totals(p, stage, name) for p in metrics}
            for phase in metrics:
                before = metrics[phase].loc[metrics[phase].model_name.eq("A") & metrics[phase].stage.eq(stage) & metrics[phase].board.eq("all_objects"), "event_id"]
                after = metrics[phase].loc[metrics[phase].model_name.eq(name) & metrics[phase].stage.eq(stage) & metrics[phase].board.eq("all_objects"), "event_id"]
                io.require(set(before) == set(after), "Model event denominators differ")
            rolling_gain = sum(result[p][0]-base[p][0] for p in ("march", "april"))
            passed = all(result[p][0] >= base[p][0] for p in ("march", "april")) and rolling_gain > 0 and \
                sum(result[p][1]-base[p][1] for p in ("march", "april")) >= 0 and \
                result["july"][0] >= base["july"][0] and result["july"][1] >= base["july"][1]
            gates.append(dict(stage=stage, variant=name, passed=passed, rolling_any50_gain=rolling_gain,
                              results=result, baseline=base))
            if passed:
                eligible.append(name)
        # A remains first on an exact tie: retain the simpler incumbent.
        choices[stage] = max(eligible, key=lambda name: totals("july", stage, name))
    return dict(complete=True, contract_sha256=contract_sha256, choices=choices, gates=gates, inputs=inputs,
                selection_phases=["march", "april", "july"], sensitivity_only=["june"], excluded=["preaug"],
                rule="both complete rolling folds Top50 nondeclining, pooled rolling gain>0 and all-target nondeclining; July any/all Top50 nondeclining; July any50/all50/any10 then A/B/C/D order",
                deployment_ready=False)


def select(output):
    c = io.load_contract(output)
    metrics, inputs = {}, {}
    for phase in ("march", "april", "july"):
        metrics[phase], inputs[phase] = read_metrics(output, phase)
    report = selection_report(metrics, io.value_digest(c), inputs)
    with io.writer_lock(output):
        path = Path(output) / "selection_audit.json"
        if path.exists():
            io.require(io.read_json(path) == report, "Selection inputs changed; preserve existing result")
        else:
            io.atomic_json(path, report)
        io.atomic_json(Path(output) / "selection_commit.json", dict(sha256=io.digest(path)))
    return report
