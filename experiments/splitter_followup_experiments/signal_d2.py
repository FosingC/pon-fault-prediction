"""D2 source-identity audit and availability-signal diagnostics.

Export mode is read-only and accepts a review ZIP or a run directory. Server
mode additionally reads frozen availability windows through runtime_bridge;
it never edits the validation source, topology, labels, or model package.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

_FOLLOWUP_DIR = str(Path(__file__).resolve().parent)
if _FOLLOWUP_DIR not in sys.path:
    sys.path.insert(0, _FOLLOWUP_DIR)
import followup_common as common
import runtime_bridge


SCHEMA = "splitter_d2_signal_v1"
FORMAL_SOURCE_SCHEMA = "splitter_followup_score_v1"
M1_SOURCE_SCHEMA = "splitter_next_score_v1"
BOARD = "all_objects"
ID_COLUMNS = ("event_id", "reference_no", "object_id", "pon_key", "splitter_core_id")
CLASSIFICATIONS = (
    "hit", "unresolved", "missing_anchor", "no_observation", "observed_missed",
    "unknown_observation", "boundary_or_not_evaluated", "not_applicable_stage",
)
RANK_BUCKETS = ("top_1_50", "51_100", "101_500", "over_500", "not_ranked")
TARGET_REQUIRED = {
    "decision_time", "model_name", "board", "stage", "object_id", "rank",
    "event_id", "is_primary_decision",
}
METRIC_REQUIRED = {
    "event_id", "detected_time", "decision_time", "model_name", "board", "stage",
    "mapped_objects", "scored_objects", "primary_anchor_committed",
    "affected_observed_objects", "event_best_rank", "any_hit_top50",
}


def _month_key(value):
    match = re.fullmatch(r"(\d{4})[-/]?(\d{2})", str(value or "").strip())
    common.require(match is not None, "month must be YYYYMM or YYYY-MM: " + str(value))
    return match.group(1) + match.group(2)


def _missing(value):
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _strict_bool(value, field, allow_missing=False):
    if _missing(value) or (isinstance(value, str) and not value.strip()):
        if allow_missing:
            return None
        raise ValueError(f"Missing boolean value in {field}")
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, (int, float, np.integer, np.floating)):
        if value == 1:
            return True
        if value == 0:
            return False
        raise ValueError(f"Invalid boolean value in {field}: {value!r}")
    normalized = str(value).strip().lower()
    if normalized in {"true", "1"}:
        return True
    if normalized in {"false", "0"}:
        return False
    raise ValueError(f"Invalid boolean value in {field}: {value!r}")


def _count(value, field, allow_missing=False):
    if _missing(value) or (isinstance(value, str) and not value.strip()):
        if allow_missing:
            return None
        raise ValueError(f"Missing count in {field}")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"Invalid count in {field}: {value!r}") from None
    if not math.isfinite(number) or not number.is_integer() or number < 0:
        if allow_missing and math.isnan(number):
            return None
        raise ValueError(f"Count must be a finite nonnegative integer in {field}: {value!r}")
    return int(number)


def _timestamp(value, field):
    result = pd.to_datetime(value, errors="coerce")
    if pd.isna(result):
        raise ValueError(f"Invalid timestamp in {field}: {value!r}")
    return pd.Timestamp(result)


def _month_of(value):
    if _missing(value):
        return None
    text = str(value).strip()
    match = re.fullmatch(r"(\d{4})[-/]?(\d{2})", text)
    if match:
        return match.group(1) + match.group(2)
    parsed = pd.to_datetime(text, errors="coerce")
    return None if pd.isna(parsed) else pd.Timestamp(parsed).strftime("%Y%m")


def _rank_bucket(value):
    if _missing(value):
        return "not_ranked"
    rank = float(value)
    if not math.isfinite(rank) or rank <= 0:
        return "not_ranked"
    if rank <= 50:
        return "top_1_50"
    if rank <= 100:
        return "51_100"
    if rank <= 500:
        return "101_500"
    return "over_500"


def _resolve_month_replay(source, month):
    """Resolve the archived month replay without extracting a ZIP member."""
    month = _month_key(month)
    pointer_name = next((name for name in (f"refit_{month}_latest.json", "m1_month_latest.json")
                         if source.exists(name)), None)
    common.require(pointer_name is not None,
                   f"Source lacks m1_month_latest.json and refit_{month}_latest.json")
    pointer = source.read_json(pointer_name)
    common.require(str(pointer.get("month", month)).replace("-", "") == month,
                   "Month pointer does not match requested month")
    raw_dir = str(pointer.get("directory", "")).replace("\\", "/").rstrip("/")
    common.require(bool(raw_dir), "Month pointer has no replay directory")
    parts = [part for part in raw_dir.split("/") if part]
    candidates = []
    for index in range(len(parts)):
        member = "/".join(parts[index:])
        if source.exists(member + "/score_audit.json") and source.exists(member + "/score_contract.json"):
            candidates.append(member)
    candidates = sorted(set(candidates), key=len, reverse=True)
    common.require(bool(candidates), "Month pointer cannot resolve to a replay in source: " + raw_dir)
    # The longest suffix is the most specific path. Multiple identical-depth
    # paths indicate an ambiguous review archive and should not be guessed.
    longest = len(candidates[0])
    best = [value for value in candidates if len(value) == longest]
    common.require(len(best) == 1, "Month replay pointer resolves ambiguously: " + raw_dir)
    return pointer_name, pointer, best[0]


def _read_source(source_review, month):
    source = common.SourceFiles(source_review)
    try:
        common.require(source.exists("source_om_ledger.csv"), "Missing source_om_ledger.csv")
        pointer_name, pointer, replay = _resolve_month_replay(source, month)
        contract_member = replay + "/score_contract.json"
        audit_member = replay + "/score_audit.json"
        target_member = replay + "/target_trajectories.csv.gz"
        metric_member = replay + "/calendar_event_metrics.csv"
        if not source.exists(metric_member):
            metric_member = replay + "/event_metrics.csv"
        cohort_member = replay + "/source_cohort.csv"
        common.require(source.exists(target_member), "Replay lacks target_trajectories.csv.gz")
        common.require(source.exists(metric_member), "Replay lacks event_metrics.csv")

        contract = source.read_json(contract_member)
        audit = source.read_json(audit_member)
        common.require(contract.get("month") in (None, _month_key(month)),
                       "Score contract month mismatch")
        pointer_signature = pointer.get("signature")
        contract_signature = contract.get("signature")
        audit_signature = audit.get("signature")
        for label, value in (("score_contract", contract_signature), ("score_audit", audit_signature)):
            if value is not None and pointer_signature is not None:
                common.require(value == pointer_signature,
                               f"{label} signature differs from month pointer")
        if contract_signature is not None and audit_signature is not None:
            common.require(contract_signature == audit_signature,
                           "score_contract and score_audit signatures differ")
        if contract.get("model_hashes") is not None and audit.get("model_hashes") is not None:
            common.require(contract["model_hashes"] == audit["model_hashes"],
                           "Score model hashes differ between contract and audit")
        schema = contract.get("schema")
        common.require(schema in (M1_SOURCE_SCHEMA, FORMAL_SOURCE_SCHEMA, None),
                       "Unsupported score contract schema: " + str(schema))
        if schema == FORMAL_SOURCE_SCHEMA:
            common.require(pointer_signature is not None and contract_signature is not None and
                           audit_signature is not None,
                           "Follow-up score exports require a contract/audit/pointer signature")
            common.require(contract.get("model_hashes") is not None,
                           "Follow-up score export is missing model_hashes")

        ledger = source.read_csv("source_om_ledger.csv", low_memory=False)
        metrics = source.read_csv(metric_member, low_memory=False)
        formal_metrics = source.read_csv(replay + "/event_metrics.csv", low_memory=False) \
            if metric_member != replay + "/event_metrics.csv" and source.exists(replay + "/event_metrics.csv") \
            else metrics
        trajectories = source.read_csv(target_member, low_memory=False)
        source_cohort = source.read_csv(cohort_member, low_memory=False) if source.exists(cohort_member) else None
        hashed_members = ["source_om_ledger.csv", pointer_name, contract_member, audit_member,
                          metric_member, target_member]
        if source.exists(cohort_member):
            hashed_members.append(cohort_member)
        formal_metric_member = replay + "/event_metrics.csv"
        if formal_metric_member != metric_member and source.exists(formal_metric_member):
            hashed_members.append(formal_metric_member)
        member_hashes = {name: source.file_digest(name) for name in dict.fromkeys(hashed_members)}
        source_path = source.path
        archive_hash = common.digest(source_path) if source.archive else None
    finally:
        source.close()
    return dict(source_path=str(source_path), replay=replay, pointer_name=pointer_name,
                pointer=pointer, score_contract=contract, score_audit=audit, schema=schema,
                ledger=ledger, metrics=metrics, formal_metrics=formal_metrics,
                trajectories=trajectories, source_cohort=source_cohort,
                input_hashes=member_hashes, archive_sha256=archive_hash)


def _validate_inputs(data, month):
    month = _month_key(month)
    ledger = data["ledger"].copy()
    needed = {"event_id", "detected_time"}
    missing = sorted(needed - set(ledger.columns))
    common.require(not missing, "source_om_ledger.csv missing columns: " + ", ".join(missing))
    common.require(ledger.event_id.notna().all(), "Missing event_id in source_om_ledger.csv")
    ledger["event_id"] = ledger.event_id.astype(str)
    common.require(ledger.event_id.str.strip().ne("").all(), "Blank event_id in source_om_ledger.csv")
    common.require(not ledger.event_id.duplicated().any(), "Duplicate source event_id in source_om_ledger.csv")
    for event_id, stamp in zip(ledger.event_id, ledger.detected_time):
        _timestamp(stamp, f"source_om_ledger event={event_id}")
    month_values = ledger["month"] if "month" in ledger else ledger.detected_time
    ledger = ledger.loc[[_month_of(m) == month for m in month_values]].copy()
    common.require(not ledger.empty, f"No source OM events for month={month}")
    common.require(not ledger.event_id.duplicated().any(), "Duplicate source event IDs in month")
    data["ledger"] = ledger.reset_index(drop=True)

    metrics = data["metrics"].copy()
    missing = sorted(METRIC_REQUIRED - set(metrics.columns))
    common.require(not missing, "event_metrics missing columns: " + ", ".join(missing))
    metrics = metrics[metrics.board.astype(str).eq(BOARD)].copy()
    metrics["event_id"] = metrics.event_id.astype(str)
    metrics["stage"] = metrics.stage.astype(str).str.strip()
    common.require(metrics.stage.isin({"S2", "S3"}).all(), "Unexpected event metric stage")
    metrics["model_name"] = metrics.model_name.astype(str)
    common.require(metrics.model_name.str.strip().ne("").all(), "Blank model name in event_metrics")
    duplicate = metrics.duplicated(["event_id", "model_name", "stage"], keep=False)
    common.require(not duplicate.any(), "Duplicate event/model/stage event_metrics rows")
    source_ids = set(data["ledger"].event_id)
    extras = sorted(set(metrics.event_id) - source_ids)
    common.require(not extras, "event_metrics includes events absent from source ledger: " +
                   ", ".join(extras[:10]))
    for field in ("mapped_objects", "scored_objects"):
        metrics["d2_" + field] = [
            _count(value, f"event_metrics.{field} event={event_id} model={model}")
            for value, event_id, model in zip(metrics[field], metrics.event_id, metrics.model_name)
        ]
    metrics["d2_observed"] = [
        _count(value, f"event_metrics.affected_observed_objects event={event_id} model={model}",
               allow_missing=True)
        for value, event_id, model in zip(metrics.affected_observed_objects,
                                          metrics.event_id, metrics.model_name)
    ]
    metrics["d2_anchor"] = [
        _strict_bool(value, f"event_metrics.primary_anchor_committed event={event_id} model={model}",
                     allow_missing=True)
        for value, event_id, model in zip(metrics.primary_anchor_committed,
                                          metrics.event_id, metrics.model_name)
    ]
    metrics["d2_hit"] = [
        _strict_bool(value, f"event_metrics.any_hit_top50 event={event_id} model={model}")
        for value, event_id, model in zip(metrics.any_hit_top50, metrics.event_id, metrics.model_name)
    ]
    metrics["d2_rank"] = pd.to_numeric(metrics.event_best_rank, errors="coerce")
    invalid_rank = metrics.event_best_rank.notna() & metrics.d2_rank.isna()
    common.require(not invalid_rank.any(), "Invalid event_best_rank in event_metrics")
    for row in metrics.itertuples(index=False):
        mapped = row.d2_mapped_objects
        scored = row.d2_scored_objects
        observed = row.d2_observed
        rank = row.d2_rank
        if scored > mapped:
            raise ValueError(f"scored_objects exceeds mapped_objects at {row.event_id}/{row.model_name}/{row.stage}")
        if observed is not None and observed > mapped:
            raise ValueError(f"affected_observed_objects exceeds mapped_objects at {row.event_id}/{row.model_name}/{row.stage}")
        if row.d2_hit:
            common.require(mapped > 0 and scored > 0 and not pd.isna(rank) and float(rank) <= 50,
                           f"Top-50 hit contradicts event metrics at {row.event_id}/{row.model_name}/{row.stage}")
        elif not pd.isna(rank):
            common.require(float(rank) > 50,
                           f"Top-50 rank contradicts any_hit_top50=False at {row.event_id}/{row.model_name}/{row.stage}")
    data["metrics"] = metrics

    trajectories = data["trajectories"].copy()
    missing = sorted(TARGET_REQUIRED - set(trajectories.columns))
    common.require(not missing, "target_trajectories missing columns: " + ", ".join(missing))
    trajectories = trajectories[trajectories.board.astype(str).eq(BOARD)].copy()
    trajectories["event_id"] = trajectories.event_id.astype(str)
    trajectories["model_name"] = trajectories.model_name.astype(str)
    trajectories["stage"] = trajectories.stage.astype(str)
    trajectories["object_id"] = trajectories.object_id.astype(str)
    trajectories["d2_primary"] = [
        _strict_bool(value, "target_trajectories.is_primary_decision")
        for value in trajectories.is_primary_decision
    ]
    trajectories["d2_rank"] = pd.to_numeric(trajectories["rank"], errors="coerce")
    invalid = trajectories["rank"].notna() & trajectories.d2_rank.isna()
    common.require(not invalid.any(), "Invalid target trajectory rank")
    duplicate_trajectory = trajectories.duplicated(
        ["event_id", "decision_time", "model_name", "stage", "object_id"], keep=False)
    common.require(not duplicate_trajectory.any(), "Duplicate target trajectory identity/time rows")
    data["trajectories"] = trajectories
    primary = trajectories[trajectories.d2_primary].copy()
    duplicate = primary.duplicated(["event_id", "model_name", "stage", "object_id"], keep=False)
    common.require(not duplicate.any(), "Duplicate primary target trajectories")
    data["primary_targets"] = primary.reset_index(drop=True)

    metric_hits = (metrics.groupby(["event_id", "model_name"], sort=False).d2_hit.any().to_dict())
    trajectory_hits = {}
    for (event_id, model_name), group in primary.groupby(["event_id", "model_name"], sort=False):
        ranks = pd.to_numeric(group.d2_rank, errors="coerce")
        trajectory_hits[(str(event_id), str(model_name))] = bool(ranks.le(50).any())
    for key, hit in metric_hits.items():
        common.require(bool(hit) == bool(trajectory_hits.get((str(key[0]), str(key[1])), False)),
                       f"Event metric Top-50 hit disagrees with primary target ranks: {key[0]}/{key[1]}")

    formal = data["source_cohort"]
    if formal is not None and "formal_eligible" in formal.columns:
        common.require("event_id" in formal, "source_cohort lacks event_id")
        formal = formal.copy()
        formal.event_id = formal.event_id.astype(str)
        common.require(not formal.event_id.duplicated().any(), "Duplicate source_cohort event IDs")
        formal = formal[formal.event_id.isin(source_ids)].copy()
        eligible = {
            str(event): _strict_bool(value, f"source_cohort.formal_eligible event={event}")
            for event, value in zip(formal.event_id, formal.formal_eligible)
        }
        missing_cohort = source_ids - set(eligible)
        common.require(not missing_cohort,
                       "source_cohort missing source events: " + ", ".join(sorted(missing_cohort)[:10]))
    else:
        formal_ids = set(data["formal_metrics"].loc[
            data["formal_metrics"].board.astype(str).eq(BOARD), "event_id"].astype(str))
        eligible = {event: event in formal_ids for event in source_ids}
    common.require(set(event for event, ok in eligible.items() if ok) <= source_ids,
                   "Formal event identity outside source ledger")
    data["formal"] = eligible

    calendar = data["ledger"]
    if month == "202608":
        common.require(len(calendar) == 85, f"August calendar denominator changed: {len(calendar)} (expected 85)")
        common.require(sum(bool(eligible.get(event, False)) for event in calendar.event_id) == 84,
                       "August formal denominator changed (expected 84)")
    formal_ids = {event for event, ok in eligible.items() if ok}
    metric_formal_ids = set(metrics.event_id) & formal_ids
    model_names = _model_names(data["score_contract"], data["score_audit"], metrics)
    for event in formal_ids:
        for model in model_names:
            common.require(not metrics[(metrics.event_id == event) & (metrics.model_name == model)].empty,
                           f"Formal event lacks model metrics: {event}/{model}")
    data["model_names"] = model_names
    data["formal_metric_event_ids"] = sorted(metric_formal_ids)
    return data


def _model_names(contract, audit, metrics):
    names = []
    for value in (contract.get("model_stages"), audit.get("models"), audit.get("model_names")):
        if isinstance(value, dict):
            names = list(value)
            if names:
                break
        if isinstance(value, (list, tuple)):
            names = [str(item) for item in value]
            if names:
                break
    found = sorted(set(metrics.model_name.astype(str)))
    if names:
        common.require(set(names) == set(found), "Model list differs between score contract and event_metrics")
        return names
    return found


def _metric_classification(rows):
    if rows is None or rows.empty:
        return dict(classification="boundary_or_not_evaluated", has_top50_hit=False,
                    mapped_objects_total=0, scored_objects_total=0,
                    affected_observed_objects_total=None, anchors_complete=None,
                    score_coverage_complete=False, target_stage_count=0, best_rank=None)
    targets = rows[rows.d2_mapped_objects.gt(0)]
    mapped = int(rows.d2_mapped_objects.sum())
    scored = int(rows.d2_scored_objects.sum())
    hit = bool(rows.d2_hit.any())
    common.require(not hit or mapped > 0, "Hit event has no mapped target")
    observed_values = list(targets.d2_observed)
    observed_complete = all(value is not None for value in observed_values)
    observed_total = sum(value for value in observed_values if value is not None) \
        if observed_complete else None
    anchors = list(targets.d2_anchor)
    anchors_complete = True if anchors and all(value is True for value in anchors) else (
        False if any(value is False for value in anchors) else None)
    score_complete = all(int(row.d2_scored_objects) == int(row.d2_mapped_objects)
                         for row in targets.itertuples(index=False))
    rank_values = [float(value) for value in rows.d2_rank if not pd.isna(value)]
    best_rank = min(rank_values) if rank_values else None
    if hit:
        classification = "hit"
    elif mapped == 0:
        classification = "unresolved"
    elif anchors_complete is not True:
        classification = "missing_anchor"
    elif not score_complete or not observed_complete:
        classification = "unknown_observation"
    elif observed_total == 0:
        classification = "no_observation"
    else:
        classification = "observed_missed"
    return dict(classification=classification, has_top50_hit=hit,
                mapped_objects_total=mapped, scored_objects_total=scored,
                affected_observed_objects_total=observed_total,
                anchors_complete=anchors_complete,
                score_coverage_complete=score_complete,
                target_stage_count=int(len(targets)), best_rank=best_rank)


def _event_tables(data):
    ledger = data["ledger"].copy()
    metrics = data["metrics"]
    source_stages = metrics.loc[metrics.d2_mapped_objects.gt(0)].groupby("event_id").stage.agg(set).to_dict()
    model_stages = data["score_contract"].get("model_stages", {})
    rows = []
    metric_by_key = {(event, model): part for (event, model), part in
                     metrics.groupby(["event_id", "model_name"], sort=False)}
    trajectory_hits = {}
    for (event_id, model), group in data["primary_targets"].groupby(
            ["event_id", "model_name"], sort=False):
        trajectory_hits[(str(event_id), str(model))] = bool(pd.to_numeric(
            group.d2_rank, errors="coerce").le(50).any())
    for source_row in ledger.to_dict("records"):
        event_id = str(source_row["event_id"])
        formal = bool(data["formal"].get(event_id, False))
        for model in data["model_names"]:
            facts = _metric_classification(metric_by_key.get((event_id, model)))
            supported = set(model_stages.get(model, metrics.loc[metrics.model_name.eq(model),"stage"].unique()))
            known = source_stages.get(event_id,set())
            if facts["classification"] == "unresolved" and known and not known.intersection(supported):
                facts["classification"] = "not_applicable_stage"
            facts["model_stages_supported"] = ",".join(sorted(supported))
            facts["source_mapped_stages"] = ",".join(sorted(known))
            facts["model_covers_all_mapped_stages"] = bool(known and known <= supported)
            if not formal and (event_id, model) not in metric_by_key:
                facts["has_top50_hit"] = trajectory_hits.get((event_id, model), False)
            if not formal:
                published_class = "boundary_or_not_evaluated"
            else:
                common.require((event_id, model) in metric_by_key,
                               f"Formal event missing model metrics: {event_id}/{model}")
                published_class = facts["classification"]
            row = dict(source_row)
            row.update(model_name=model, formal_eligible=formal,
                       classification=published_class,
                       calendar_model_classification=facts["classification"],
                       **{"d2_" + key: value for key, value in facts.items()})
            rows.append(row)
    event_audit = pd.DataFrame(rows)
    summary_rows = []
    for model, frame in event_audit.groupby("model_name", sort=False):
        formal_frame = frame[frame.formal_eligible]
        summary = dict(model_name=model, calendar_events=int(len(frame)),
                       formal_events=int(len(formal_frame)),
                       calendar_hits=int(frame.d2_has_top50_hit.fillna(False).sum()),
                       formal_hits=int(formal_frame.d2_has_top50_hit.fillna(False).sum()))
        for cls in CLASSIFICATIONS:
            summary["formal_" + cls] = int((formal_frame.classification == cls).sum())
            summary["calendar_" + cls] = int((frame.classification == cls).sum())
        summary_rows.append(summary)
    return event_audit, pd.DataFrame(summary_rows)


def _source_targets(data):
    primary = data["primary_targets"].copy()
    ledger = data["ledger"]
    known_events = set(ledger.event_id.astype(str))
    primary = primary[primary.event_id.isin(known_events)].copy()
    if primary.empty:
        primary["d2_rank_bucket"] = pd.Series(dtype=str)
        return primary
    primary["decision_time"] = [
        _timestamp(value, "target_trajectories.decision_time") for value in primary.decision_time
    ]
    if "event_decision_time" in primary.columns:
        primary["event_decision_time"] = primary.event_decision_time.map(
            lambda value: _timestamp(value, "target_trajectories.event_decision_time"))
        common.require(primary.decision_time.eq(primary.event_decision_time).all(),
                       "Primary target decision_time differs from event_decision_time")
    primary["d2_rank_bucket"] = primary.d2_rank.map(_rank_bucket)
    return primary


def _target_ledger(data, event_audit):
    target = _source_targets(data)
    if target.empty:
        return target
    source = data["ledger"].copy()
    target = target.merge(source, on="event_id", how="left", suffixes=("", "_source"),
                          validate="many_to_one")
    target["formal_eligible"] = target.event_id.map(data["formal"]).fillna(False).astype(bool)
    model_classes = event_audit[["event_id", "model_name", "classification", "formal_eligible"]]
    target = target.merge(model_classes, on=["event_id", "model_name", "formal_eligible"],
                          how="left", validate="many_to_one", suffixes=("", "_event"))
    return target


def _rank_bucket_counts(target):
    if target.empty:
        return pd.DataFrame(columns=["model_name", "stage", "formal_eligible", "rank_bucket", "target_objects"])
    return (target.groupby(["model_name", "stage", "formal_eligible", "d2_rank_bucket"],
                           dropna=False, sort=True).size().rename("target_objects").reset_index()
            .rename(columns={"d2_rank_bucket": "rank_bucket"}))


def _resolve_roles(contract, audit, model_names):
    explicit = contract.get("model_roles", {})
    if not isinstance(explicit, dict):
        explicit = {}
    roles = {}
    for name in model_names:
        value = explicit.get(name)
        if isinstance(value, dict):
            value = value.get("role")
        if value:
            role = str(value).strip().lower()
        else:
            lowered = name.lower()
            if lowered in {"selected_preaug", "selected", "selected_champion", "champion"}:
                role = "baseline"
            elif "counter_lr" in lowered or "logistic" in lowered or lowered.endswith("_lr"):
                role = "counter_lr"
            elif "mlp" in lowered:
                role = "mlp"
            elif "histgb" in lowered or "hist_gradient" in lowered:
                role = "histgb"
            else:
                role = "other"
        roles[name] = role
    baseline = None
    for key in ("baseline_model", "reference_model", "selected_model", "champion_model"):
        candidate = contract.get(key)
        if candidate in model_names:
            baseline = candidate
            roles[candidate] = "baseline"
            break
    if baseline is None:
        baseline = next((name for name in model_names if roles[name] == "baseline"), None)
    return roles, baseline


def _role_artifacts(data, event_audit, target):
    roles, baseline = _resolve_roles(data["score_contract"], data["score_audit"], data["model_names"])
    model_rows = []
    stages = data["score_contract"].get("model_stages", {})
    model_hashes = data["score_contract"].get("model_hashes", {})
    for name in data["model_names"]:
        model_rows.append(dict(model_name=name, model_role=roles[name],
                               stages="|".join(stages.get(name, [])) if isinstance(stages, dict) else "",
                               model_artifact_hash=json.dumps(model_hashes, sort_keys=True)))
    model_roles = pd.DataFrame(model_rows)

    changes = []
    if baseline is not None:
        baseline_hits = (event_audit[event_audit.model_name.eq(baseline)]
                         .set_index("event_id").d2_has_top50_hit.fillna(False).astype(bool))
        for name in data["model_names"]:
            if name == baseline:
                continue
            candidate = (event_audit[event_audit.model_name.eq(name)]
                         .set_index("event_id").d2_has_top50_hit.fillna(False).astype(bool))
            joined = pd.concat([baseline_hits.rename("baseline_hit"), candidate.rename("candidate_hit")], axis=1)
            for event_id, row in joined.iterrows():
                source_row = data["ledger"].loc[data["ledger"].event_id.astype(str).eq(str(event_id))].iloc[0]
                baseline_hit, candidate_hit = bool(row.baseline_hit), bool(row.candidate_hit)
                status = ("new_hit" if candidate_hit and not baseline_hit else
                          "lost_hit" if baseline_hit and not candidate_hit else
                          "shared_hit" if candidate_hit else "shared_miss")
                changes.append(dict(event_id=str(event_id), reference_no=source_row.get("reference_no", None),
                                    detected_time=source_row.get("detected_time", None),
                                    formal_eligible=bool(data["formal"].get(str(event_id), False)),
                                    baseline_model=baseline, model_name=name,
                                    baseline_hit=baseline_hit, candidate_hit=candidate_hit,
                                    change=status))
    changes = pd.DataFrame(changes)

    def primary_role_model(role):
        names = [name for name in data["model_names"] if roles[name] == role]
        if not names:
            return None
        return next((name for name in names
                     if not re.search(r"(?:seed|replica)", str(name), re.IGNORECASE)), names[0])

    counter_lr = primary_role_model("counter_lr")
    mlp = primary_role_model("mlp")
    complement = pd.DataFrame()
    complement_summary = pd.DataFrame()
    comparisons = []
    if baseline is not None and mlp is not None and baseline != mlp:
        # In the M1 source, the frozen selected champion is the availability
        # LR. Keep the explicit label alongside the exact source model name.
        comparisons.append(("champion_availability_lr_vs_mlp", baseline))
    if counter_lr is not None and mlp is not None and counter_lr != baseline:
        comparisons.append(("counter_lr_vs_mlp", counter_lr))
    if comparisons and mlp is not None and not target.empty:
        subset = target[(target.stage == "S3") & target.formal_eligible].copy()
        keys = ["event_id", "object_id", "stage"]
        right = subset[subset.model_name.eq(mlp)][keys + ["d2_rank", "d2_rank_bucket"]].rename(
            columns={"d2_rank": "mlp_rank", "d2_rank_bucket": "mlp_bucket"})
        parts = []
        for comparison_kind, reference_model in comparisons:
            left = subset[subset.model_name.eq(reference_model)][keys + [
                "d2_rank", "d2_rank_bucket"]].rename(
                    columns={"d2_rank": "lr_rank", "d2_rank_bucket": "lr_bucket"})
            part = left.merge(right, on=keys, how="outer", validate="one_to_one")
            part["comparison_kind"] = comparison_kind
            part["lr_model"] = reference_model
            part["mlp_model"] = mlp
            part["rank_delta_mlp_minus_lr"] = part.mlp_rank - part.lr_rank
            parts.append(part)
        complement = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        if len(complement):
            complement_summary = (complement.groupby(["comparison_kind", "lr_bucket", "mlp_bucket"],
                                                      dropna=False, sort=True).size()
                                 .rename("target_objects").reset_index())
    return model_roles, baseline, changes, complement, complement_summary


def _repair_template(data, target):
    source = data["ledger"].copy()
    if target.empty:
        target_rows = pd.DataFrame(columns=["event_id", "object_id", "stage", "pon_key",
                                            "affected_onus", "control_onus", "affected_observed_24h"])
    else:
        target_rows = target[[column for column in
                              ("event_id", "object_id", "stage", "pon_key", "splitter_core_id",
                               "affected_onus", "control_onus", "affected_observed_24h")
                              if column in target.columns]].drop_duplicates(["event_id", "object_id", "stage"])
    repair = source.merge(target_rows, on="event_id", how="left", validate="one_to_many",
                          suffixes=("", "_trajectory"))
    old_id_column = "object_id_trajectory" if "object_id_trajectory" in repair.columns else "object_id"
    repair["old_id"] = repair[old_id_column] if old_id_column in repair else ""
    repair["proposed_new_id"] = ""
    repair["evidence"] = ""
    repair["status"] = "待人工核查"
    repair["identity_resolution"] = np.where(
        repair.old_id.notna() & repair.old_id.astype(str).str.strip().ne(""),
        "current_mapping_present; not independently confirmed", "no_current_target_mapping")
    if "affected_observed_24h" in repair:
        no_observation = pd.to_numeric(repair.affected_observed_24h, errors="coerce").fillna(0).eq(0)
    else:
        no_observation = pd.Series(False, index=repair.index)
    repair["observation_review"] = np.where(
        no_observation, "zero_or_missing_affected_observation; verify telemetry key/window", "")
    return repair


def _build_export(data, output, month, *, partial=False, selected_event_ids=None):
    data = _validate_inputs(data, month)
    event_audit, model_summary = _event_tables(data)
    target = _target_ledger(data, event_audit)
    rank_counts = _rank_bucket_counts(target)
    roles, baseline, changes, complement, complement_summary = _role_artifacts(data, event_audit, target)
    repair = _repair_template(data, target)
    if partial:
        selected = set(str(value) for value in (selected_event_ids or []))
        event_audit["d2_selected_for_server_diagnostic"] = event_audit.event_id.astype(str).isin(selected)
        repair["d2_selected_for_server_diagnostic"] = repair.event_id.astype(str).isin(selected)
    return dict(data=data, event_audit=event_audit, model_summary=model_summary,
                target_ledger=target, rank_counts=rank_counts, model_roles=roles,
                baseline_model=baseline, model_changes=changes,
                lr_mlp_complementarity=complement,
                lr_mlp_complementarity_summary=complement_summary,
                identity_repair_template=repair)


def _file_contract(data, *, month, controls_per_target, seed, limit_events, workers,
                   server=False, source_run=None, legacy_dir=None, m1_run=None, next_dir=None):
    code_hashes = {"signal_d2.py": common.digest(Path(__file__).resolve())}
    code_hashes["followup_common.py"] = common.digest(Path(common.__file__).resolve())
    code_hashes["runtime_bridge.py"] = common.digest(Path(runtime_bridge.__file__).resolve())
    return dict(schema=SCHEMA, month=_month_key(month), source_path=data["source_path"],
                replay=data["replay"], pointer_name=data["pointer_name"],
                pointer_signature=data["pointer"].get("signature"), score_schema=data["schema"],
                source_hashes=data["input_hashes"], source_archive_sha256=data["archive_sha256"],
                model_names=data["model_names"], controls_per_target=int(controls_per_target),
                deterministic_seed=int(seed), limit_events=int(limit_events), workers=int(workers),
                partial=bool(limit_events), server_mode=bool(server), code_hashes=code_hashes,
                server_inputs=(dict(source_run=str(Path(source_run).resolve()),
                                    legacy_dir=str(Path(legacy_dir).resolve()),
                                    m1_run=str(Path(m1_run).resolve()),
                                    next_dir=str(Path(next_dir).resolve()) if next_dir else None)
                               if server else None))


def _write_export(output, exported, contract):
    output = Path(output).resolve()
    common.freeze_output(output, contract, filename="d2_input_contract.json")
    for filename, frame in (
        ("source_event_model_audit.csv", exported["event_audit"]),
        ("model_classification_summary.csv", exported["model_summary"]),
        ("target_rank_ledger.csv.gz", exported["target_ledger"]),
        ("target_rank_bucket_counts.csv", exported["rank_counts"]),
        ("model_roles.csv", exported["model_roles"]),
        ("model_new_lost_events.csv", exported["model_changes"]),
        ("lr_mlp_complementarity.csv", exported["lr_mlp_complementarity"]),
        ("lr_mlp_complementarity_summary.csv", exported["lr_mlp_complementarity_summary"]),
        ("identity_repair_template.csv", exported["identity_repair_template"]),
    ):
        common.atomic_csv(output / filename, frame)
    formal_count = int(sum(bool(v) for v in exported["data"]["formal"].values()))
    common.atomic_json(output / "d2_audit.json", dict(
        schema=SCHEMA, month=contract["month"], source_events=int(len(exported["data"]["ledger"])),
        calendar_events=int(len(exported["data"]["ledger"])), formal_events=formal_count,
        model_names=exported["data"]["model_names"],
        baseline_model=exported["baseline_model"], partial=contract["partial"],
        class_counts={model: exported["event_audit"].loc[
            exported["event_audit"].model_name.eq(model) &
            exported["event_audit"].formal_eligible, "classification"].value_counts().to_dict()
            for model in exported["data"]["model_names"]},
        interpretation="Unmapped and no-observation records remain in the ledger; no identity repair is applied."))
    return output


def _deterministic_hash(seed, event_id, target_id, object_id):
    payload = f"{int(seed)}|{event_id}|{target_id}|{object_id}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _candidate_map(data):
    candidates = data["candidates"]
    result = {}
    for row in candidates:
        object_id = str(row["object_id"])
        common.require(object_id not in result, "Duplicate candidate object_id: " + object_id)
        result[object_id] = row
    return result


def _neighbor_targets(mapped, candidates, event_id, event_time, target_id):
    """Objects tied to an OM in the fixed +/-24h same-PON exclusion window."""
    if mapped is None or mapped.empty or "event_id" not in mapped:
        return {str(target_id)}
    by_id = {str(row["object_id"]): row for row in candidates}
    if "detected_time" not in mapped:
        return {str(target_id)}
    time = pd.Timestamp(event_time)
    close_events = set(mapped.loc[
        pd.to_datetime(mapped.detected_time, errors="coerce").between(
            time - pd.Timedelta(hours=24), time + pd.Timedelta(hours=24)), "event_id"].astype(str))
    close_events.add(str(event_id))
    affected = set(mapped.loc[mapped.event_id.astype(str).isin(close_events), "object_id"].astype(str))
    return affected | {str(target_id)}


def _choose_background(event_id, target, event_time, candidates, mapped, count, seed):
    if int(count) <= 0:
        return []
    target_id = str(target["object_id"])
    stage = str(target["stage"])
    pon = str(target["pon_key"])
    excluded = _neighbor_targets(mapped, candidates, event_id, event_time, target_id)
    pool = [candidate for candidate in candidates if str(candidate["stage"]) == stage and
            str(candidate["pon_key"]) == pon and str(candidate["object_id"]) not in excluded]
    pool.sort(key=lambda item: (_deterministic_hash(seed, event_id, target_id,
                                                   str(item["object_id"])),
                                str(item["object_id"])))
    return [str(item["object_id"]) for item in pool[:int(count)]]


def _anchor_plan(detected_time, decision_time):
    detected = _timestamp(detected_time, "detected_time")
    decision = _timestamp(decision_time, "decision_time")
    common.require(decision < detected, "Decision anchor must be strictly before OM detected_time")
    common.require(decision.minute % 15 == 0 and decision.second == 0 and decision.microsecond == 0,
                   "Decision anchor is not aligned to 15 minutes")
    start = detected - pd.Timedelta(hours=6)
    first = start.ceil("15min")
    anchors = list(pd.date_range(first, decision, freq="15min")) if first <= decision else []
    common.require(bool(anchors) and len(anchors) <= 25, "Invalid 6-hour decision curve")
    common.require(all(anchor < detected for anchor in anchors), "Decision curve includes an OM/post-OM anchor")
    return anchors


def _score_cohort_rows(frame, models):
    """Score unique actual availability rows; do not create a cohort ranking."""
    result = frame.copy()
    for model_name, stages in models.items():
        scores = pd.Series(np.nan, index=result.index, dtype=float)
        for stage, spec in stages.items():
            mask = result.stage.astype(str).eq(str(stage))
            if not mask.any():
                continue
            columns = list(spec.get("columns", []))
            common.require(bool(columns) and set(columns) <= set(result.columns),
                           f"Feature rows lack fitted columns for {model_name}/{stage}")
            pipeline = spec["pipeline"]
            classes = getattr(pipeline, "classes_", None)
            common.require(classes is not None,
                           f"Fitted pipeline has no classes_ for {model_name}/{stage}")
            positive_indices = [index for index, label in enumerate(classes)
                                if label == 1 or str(label).strip() == "1"]
            common.require(len(positive_indices) == 1,
                           f"Fitted pipeline lacks one unambiguous positive class 1 for {model_name}/{stage}")
            positive_index = positive_indices[0]
            x = result.loc[mask, columns].replace([np.inf, -np.inf], np.nan)
            proba = np.asarray(pipeline.predict_proba(x))
            common.require(proba.ndim == 2 and proba.shape[0] == int(mask.sum()) and proba.shape[1] >= 2,
                           f"Invalid risk scores from {model_name}/{stage}")
            common.require(positive_index < proba.shape[1],
                           f"Pipeline class index is outside predict_proba output: {model_name}/{stage}")
            positive_scores = proba[:, positive_index]
            common.require(np.isfinite(positive_scores).all(),
                           f"Non-finite cohort risk score: {model_name}/{stage}")
            scores.loc[mask] = positive_scores
        result["cohort_score__" + str(model_name)] = scores
    return result


def _checkpoint_paths(output, anchor):
    slug = pd.Timestamp(anchor).strftime("%Y%m%dT%H%M%S")
    folder = Path(output) / "checkpoints"
    return folder / (slug + ".csv.gz"), folder / (slug + ".json")


def _read_checkpoint(output, signature, anchor, stamps):
    path, marker = _checkpoint_paths(output, anchor)
    if not marker.exists():
        return None
    proof = json.loads(marker.read_text(encoding="utf-8"))
    common.require(proof.get("signature") == signature and proof.get("anchor") == str(pd.Timestamp(anchor)),
                   "D2 feature checkpoint signature/anchor mismatch")
    common.require(proof.get("cache_stamps") == stamps,
                   "Availability cache changed since D2 checkpoint: " + str(anchor))
    common.require(path.is_file() and common.digest(path) == proof.get("sha256"),
                   "Corrupt D2 feature checkpoint: " + str(path))
    return pd.read_csv(path, low_memory=False)


def _write_checkpoint(output, signature, anchor, stamps, frame):
    path, marker = _checkpoint_paths(output, anchor)
    common.atomic_csv(path, frame)
    common.atomic_json(marker, dict(signature=signature, anchor=str(pd.Timestamp(anchor)),
                                    cache_stamps=stamps, sha256=common.digest(path),
                                    rows=int(len(frame))))


def _protect_server_output_paths(output, server_data, *, source_run, legacy_dir, m1_run, next_dir):
    """Keep diagnostics outside both the frozen run and its underlying caches."""
    output = Path(output).resolve()
    protected = [source_run, legacy_dir, m1_run, next_dir]
    original = server_data.get("original", {}) if isinstance(server_data, dict) else {}
    source = original.get("source") if isinstance(original, dict) else None
    if source:
        source = Path(source).expanduser().resolve()
        protected.extend((source, source / "cache"))
    if source_run:
        run = Path(source_run).expanduser().resolve()
        # The installed reader uses the run-local overlay first, then the
        # source/cache tree. Protect both roots before any output is created.
        protected.extend((run / "overlay_cache", run / "overlay_cache" / "cache",
                          run / "cache"))
    seen = set()
    for candidate in protected:
        if candidate is None:
            continue
        path = Path(candidate).expanduser().resolve()
        if path in seen:
            continue
        seen.add(path)
        common.protect_output(path, output)


def _validate_server_model_binding(input_data, server):
    common.require(input_data["schema"] == M1_SOURCE_SCHEMA,
                   "D2 server cohort scoring currently requires an M1 review export")
    common.require(server.get("models"), "M1 model package contains no fitted models")
    score_contract = input_data["score_contract"]
    input_model_hashes = score_contract.get("model_hashes")
    common.require(isinstance(input_model_hashes, dict) and bool(input_model_hashes),
                   "Frozen M1 score contract is missing model hashes")
    fit = server.get("fit") or {}
    fit_hash = fit.get("model_sha256")
    known_hashes = set(str(value) for value in input_model_hashes.values())
    model_hash_match = bool(fit_hash and fit_hash in known_hashes)
    common.require(model_hash_match,
                   "M1 fit model hash does not match the frozen source score contract; refusing mixed-model ranks")
    return fit_hash


def _server_diagnostics(exported, output, *, source_run, legacy_dir, m1_run,
                        next_dir, controls_per_target, seed, limit_events, workers,
                        server_data):
    output = Path(output).resolve()
    input_data = exported["data"]
    server = server_data
    common.require(server is not None, "Server context must be loaded before creating D2 outputs")
    models = server["models"]
    fit_hash = _validate_server_model_binding(input_data, server)
    model_hash_match = True
    mapped = server["mapped"].copy()
    formal_ids = {event for event, eligible in input_data["formal"].items() if eligible}
    mapped["event_id"] = mapped.event_id.astype(str)
    mapped = mapped[mapped.event_id.isin(formal_ids)].copy()
    common.require({"event_id", "object_id", "stage", "detected_time", "decision_time"} <= set(mapped.columns),
                   "Frozen mapped targets lack event/time identity columns")
    candidates = _candidate_map(server)
    review_targets = input_data["primary_targets"]
    review_targets = review_targets[review_targets.event_id.astype(str).isin(formal_ids)]
    review_target_keys = set(zip(review_targets.event_id.astype(str), review_targets.stage.astype(str),
                                 review_targets.object_id.astype(str)))
    server_target_keys = set(zip(mapped.event_id.astype(str), mapped.stage.astype(str),
                                 mapped.object_id.astype(str)))
    common.require(review_target_keys == server_target_keys,
                   "Frozen server source target identities differ from the review trajectory targets")

    model_rows = []
    for name, stages in models.items():
        for stage, spec in stages.items():
            model_rows.append(dict(model_name=str(name), stage=str(stage),
                                   columns=list(spec.get("columns", [])),
                                   kind=spec.get("kind"), feature_group=spec.get("feature_group")))
    all_feature_columns = sorted({column for item in model_rows for column in item["columns"]})
    server_contract = dict(
        schema=SCHEMA, base_contract=exported["data"]["input_hashes"],
        source_run=str(Path(source_run).resolve()), source_run_contract_sha256=common.value_digest(server["original"]),
        m1_contract_sha256=common.value_digest(server.get("m1_contract", {})),
        model_package_sha256=fit_hash, model_hash_match_to_source_trajectories=model_hash_match,
        server_model_names={name: sorted(stages) for name, stages in models.items()},
        model_columns_hash=common.value_digest(model_rows),
        requested_control_objects_per_target=int(controls_per_target), random_seed=int(seed),
        neighbor_exclusion_hours=24, sample_policy="stable SHA256 of seed/event/target/object; no model score in selection",
        curve_policy="ceil(detected_time - 6h, 15m) through the strictly pre-OM decision anchor, every 15m",
        label_policy="same-stage/same-PON targets and controls are unlabelled; never call sampled background normal",
        features_saved="all columns returned by runtime_bridge.feature_rows; values are preserved, including negative deltas",
        output_scope="cohort-only model scores; full-network ranks are joined only from the frozen source target trajectories",
        limit_events=int(limit_events), partial=bool(limit_events), workers=int(workers),
        code_hashes={"signal_d2.py": common.digest(Path(__file__).resolve()),
                     "runtime_bridge.py": common.digest(Path(runtime_bridge.__file__).resolve()),
                     "followup_common.py": common.digest(Path(common.__file__).resolve())})
    signature = common.value_digest(server_contract)
    server_contract["signature"] = signature
    common.freeze_output(output, server_contract, filename="d2_server_contract.json")

    source_events = input_data["ledger"].copy()
    formal_events = source_events[source_events.event_id.astype(str).isin(formal_ids)].copy()
    mapped_event_ids = set(mapped.event_id.astype(str))
    formal_order = formal_events.event_id.astype(str).drop_duplicates().tolist()
    available_formal_ids = [event_id for event_id in formal_order if event_id in mapped_event_ids]
    if limit_events:
        selected_ids = set(available_formal_ids[:int(limit_events)])
    else:
        selected_ids = set(available_formal_ids)
    selected_map = mapped[mapped.event_id.isin(selected_ids)].copy()
    target_rows = []
    target_member_rows = []
    control_audit = []
    anchor_plan_by_event = {}
    for event_id in formal_events.event_id.astype(str):
        if event_id not in selected_ids:
            anchor_plan_by_event[event_id] = []
            continue
        event_targets = selected_map[selected_map.event_id.eq(event_id)].drop_duplicates(
            ["event_id", "stage", "object_id"])
        if event_targets.empty:
            anchor_plan_by_event[event_id] = []
            continue
        detected_values = {_timestamp(value, f"mapped target detected_time event={event_id}")
                           for value in event_targets.detected_time}
        decision_values = {_timestamp(value, f"mapped target decision_time event={event_id}")
                           for value in event_targets.decision_time}
        common.require(len(detected_values) == len(decision_values) == 1,
                       f"Inconsistent target timestamps for event={event_id}")
        detected, decision = next(iter(detected_values)), next(iter(decision_values))
        anchors = _anchor_plan(detected, decision)
        anchor_plan_by_event[event_id] = anchors
        source_row = source_events[source_events.event_id.astype(str).eq(event_id)].iloc[0]
        for target in event_targets.to_dict("records"):
            object_id = str(target["object_id"])
            if object_id not in candidates:
                target_rows.append(dict(event_id=event_id, target_object_id=object_id,
                                        object_id=object_id, stage=str(target["stage"]),
                                        role="target", identity_status="target_missing_from_frozen_candidates"))
                continue
            candidate = candidates[object_id]
            affected_indices = [int(value) for value in candidate["affected"]]
            control_indices = [int(value) for value in candidate["controls"]]

            def key_values(indices):
                key_table = server["keys"]
                values = []
                for index in indices:
                    if isinstance(key_table, pd.DataFrame):
                        values.append(key_table.iloc[index].to_dict())
                    elif isinstance(key_table, pd.Series):
                        values.append(key_table.iloc[index])
                    else:
                        values.append(key_table[index])
                return json.dumps(values, ensure_ascii=False, default=str)

            member_row = dict(source_row)
            member_row.update(event_id=event_id, object_id=object_id,
                              stage=str(target["stage"]), pon_key=str(target.get("pon_key", candidate["pon_key"])),
                              splitter_core_id=str(target.get("splitter_core_id", candidate.get("splitter_core_id", ""))),
                              affected_cache_indices_json=json.dumps(affected_indices),
                              control_cache_indices_json=json.dumps(control_indices),
                              affected_cache_keys_json=key_values(affected_indices),
                              control_cache_keys_json=key_values(control_indices))
            target_member_rows.append(member_row)
            target_rows.append(dict(event_id=event_id, reference_no=source_row.get("reference_no"),
                                    detected_time=str(detected), decision_time=str(decision),
                                    target_object_id=object_id, object_id=object_id,
                                    stage=str(target["stage"]), pon_key=str(target.get("pon_key", candidate["pon_key"])),
                                    role="target", identity_status="mapped"))
            backgrounds = _choose_background(event_id, candidate, detected, server["candidates"],
                                             server["mapped"], controls_per_target, seed)
            control_audit.append(dict(event_id=event_id, target_object_id=object_id,
                                      stage=str(target["stage"]), pon_key=str(target.get("pon_key", candidate["pon_key"])),
                                      requested=int(controls_per_target), sampled=len(backgrounds),
                                      policy="unlabelled_background", selected_object_ids=json.dumps(backgrounds)))
            for background in backgrounds:
                bg_candidate = candidates[background]
                target_rows.append(dict(event_id=event_id, reference_no=source_row.get("reference_no"),
                                        detected_time=str(detected), decision_time=str(decision),
                                        target_object_id=object_id, object_id=background,
                                        stage=str(bg_candidate["stage"]), pon_key=str(bg_candidate["pon_key"]),
                                        role="unlabelled_background", identity_status="sampled_unlabelled"))
    links = pd.DataFrame(target_rows)
    common.require(not links.empty or not selected_ids,
                   "Selected formal events have no cohort rows; source mappings may be unavailable")

    links_by_anchor = {}
    for event_id, anchors in anchor_plan_by_event.items():
        event_links = links[links.event_id.astype(str).eq(event_id)] if not links.empty else links
        for anchor in anchors:
            part = event_links.copy()
            part["anchor"] = str(anchor)
            part["latest_allowed_sample_time"] = str(anchor - pd.Timedelta(minutes=15))
            links_by_anchor.setdefault(str(anchor), []).append(part)
    links_by_anchor = {anchor: pd.concat(parts, ignore_index=True)
                       for anchor, parts in links_by_anchor.items()}
    all_anchors = sorted((pd.Timestamp(value) for value in links_by_anchor))
    expanded_link_columns = list(dict.fromkeys(
        [*links.columns, "anchor", "latest_allowed_sample_time"]))
    expanded_links = (pd.concat(links_by_anchor.values(), ignore_index=True)
                      if links_by_anchor else pd.DataFrame(columns=expanded_link_columns))

    window_rows = []
    features_by_anchor = {}
    feature_columns = None
    for event_id in formal_events.event_id.astype(str):
        anchors = anchor_plan_by_event[event_id]
        if event_id not in mapped_event_ids:
            window_rows.append(dict(event_id=event_id, selected=False, anchor=None,
                                    status="no_mapped_target", problems="[]"))
        elif event_id not in selected_ids:
            window_rows.append(dict(event_id=event_id, selected=False, anchor=None,
                                    status="omitted_by_limit_events", problems="[]"))
        elif not anchors:
            window_rows.append(dict(event_id=event_id, selected=True, anchor=None,
                                    status="no_mapped_target", problems="[]"))
        else:
            for anchor in anchors:
                window_rows.append(dict(event_id=event_id, selected=True, anchor=str(anchor),
                                        status="pending", problems="[]"))

    def run_anchor(anchor):
        stamp_text = str(pd.Timestamp(anchor))
        anchor_links = links_by_anchor[stamp_text]
        groups_by_id = {}
        for object_id in anchor_links.object_id.astype(str).drop_duplicates():
            if object_id not in candidates:
                continue
            candidate = candidates[object_id]
            group = dict(candidate)
            group["object_id"] = object_id
            groups_by_id[object_id] = group
        if not groups_by_id:
            return stamp_text, None, None, "no_candidate_groups", []
        common_runtime = server["runtime"].common
        status, problems, stamps = common_runtime.window_status(str(Path(source_run).resolve()), anchor)
        if status != "ready":
            return stamp_text, None, stamps, status, problems
        existing = _read_checkpoint(output, signature, anchor, stamps)
        if existing is not None:
            return stamp_text, existing, stamps, "resumed", []
        frame, read_stamps = runtime_bridge.feature_rows(server, anchor,
                                                         list(groups_by_id.values()),
                                                         batch_size=int(server["original"].get("batch_size", 2048)))
        common.require(read_stamps == stamps, "Availability cache stamps changed during feature read")
        scored = _score_cohort_rows(frame, models)
        scored["anchor"] = stamp_text
        scored["latest_allowed_sample_time"] = str(pd.Timestamp(anchor) - pd.Timedelta(minutes=15))
        # Keep every emitted availability feature exactly as produced. In
        # particular, do not clip negative self-baseline counter deviations.
        _write_checkpoint(output, signature, anchor, stamps, scored)
        return stamp_text, scored, stamps, "ready", []

    if all_anchors:
        if workers == 1:
            results = [run_anchor(anchor) for anchor in all_anchors]
        else:
            results = []
            with ThreadPoolExecutor(max_workers=int(workers)) as pool:
                futures = [pool.submit(run_anchor, anchor) for anchor in all_anchors]
                for future in as_completed(futures):
                    results.append(future.result())
            results.sort(key=lambda item: item[0])
    else:
        results = []
    for stamp_text, frame, stamps, status, problems in results:
        if frame is not None:
            features_by_anchor[stamp_text] = frame
        part_links = links_by_anchor.get(stamp_text)
        event_ids = set(part_links.event_id.astype(str)) if part_links is not None else set()
        for index, row in enumerate(window_rows):
            if str(row.get("anchor")) == stamp_text and str(row.get("event_id")) in event_ids:
                row["status"] = status
                row["cache_stamps"] = json.dumps(stamps, ensure_ascii=False, sort_keys=True)
                row["problems"] = json.dumps(problems, ensure_ascii=False)

    feature_frames = [features_by_anchor[key] for key in sorted(features_by_anchor)]
    features = pd.concat(feature_frames, ignore_index=True) if feature_frames else pd.DataFrame()
    feature_column_names = []
    if not features.empty:
        common.require(not features.duplicated(["anchor", "object_id"]).any(),
                       "D2 cohort feature rows must be unique by anchor/object")
        reserved = {"anchor", "latest_allowed_sample_time"}
        reserved.update("cohort_score__" + str(name) for name in models)
        reserved |= {"object_id", "pon_key", "stage", "splitter_core_id", "affected_onus",
                     "control_onus", "affected_observed_24h"}
        feature_column_names = [column for column in features.columns if column not in reserved]

    expanded = expanded_links
    if not expanded.empty and not features.empty:
        expanded = expanded.merge(features, on=["anchor", "object_id"], how="left",
                                  validate="many_to_one", suffixes=("", "_feature"))
    target_trajectory = input_data["trajectories"].copy()
    if "d2_rank_bucket" not in target_trajectory:
        target_trajectory["d2_rank_bucket"] = target_trajectory.d2_rank.map(_rank_bucket)
    if not expanded.empty and not target_trajectory.empty:
        target_trajectory = target_trajectory[
            target_trajectory.event_id.astype(str).isin(formal_ids)].copy()
        target_trajectory["decision_time"] = pd.to_datetime(target_trajectory.decision_time)
        expanded["anchor"] = pd.to_datetime(expanded.anchor)
        model_score_columns = {name: "cohort_score__" + str(name) for name in models}
        summary_rows = []
        for model_name in models:
            rank_map = target_trajectory[target_trajectory.model_name.astype(str).eq(str(model_name))][
                ["event_id", "decision_time", "stage", "object_id", "d2_rank", "d2_rank_bucket"]
            ].rename(columns={"decision_time": "anchor", "d2_rank": "full_network_rank",
                              "d2_rank_bucket": "full_network_rank_bucket"})
            part = expanded.merge(rank_map, on=["event_id", "anchor", "stage", "object_id"],
                                  how="left", validate="many_to_one")
            score_column = model_score_columns[model_name]
            if score_column in part:
                part["model_name"] = model_name
                part["cohort_risk_score"] = part[score_column]
            else:
                part["model_name"] = model_name
                part["cohort_risk_score"] = np.nan
            part["full_network_rank_model"] = model_name
            summary_rows.append(part)
        curve_summary = pd.concat(summary_rows, ignore_index=True) if summary_rows else pd.DataFrame()
    else:
        curve_summary = expanded.copy()

    # Feature metadata is explicit, but no postprocessed counter is invented.
    feature_manifest = dict(schema=SCHEMA, row_feature_columns=feature_column_names,
                            counter_deviation_columns=[column for column in feature_column_names
                                                       if re.search(r"(counter|delta|deviation|diff|cumneg|negative)",
                                                                    column, re.IGNORECASE)],
                            observation_coverage_mask_columns=[column for column in feature_column_names
                                                               if re.search(r"(coverage|observed|present|mask)",
                                                                            column, re.IGNORECASE)],
                            row_metadata_columns=[column for column in
                                ("object_id", "pon_key", "stage", "splitter_core_id",
                                 "affected_onus", "control_onus", "affected_observed_24h")
                                if column in features.columns] if not features.empty else [],
                            model_columns={name: {stage: list(spec.get("columns", []))
                                                  for stage, spec in stages.items()}
                                           for name, stages in models.items()},
                            negative_values_preserved=True,
                            rank_note="full_network_rank is copied from source target_trajectories; cohort scores have no within-cohort rank")
    common.atomic_csv(output / "d2_server_window_audit.csv", pd.DataFrame(window_rows))
    common.atomic_csv(output / "d2_control_sample_audit.csv", pd.DataFrame(control_audit))
    common.atomic_csv(output / "d2_cohort_links.csv.gz", links)
    common.atomic_csv(output / "d2_cohort_features.csv.gz", features)
    common.atomic_csv(output / "d2_server_target_members.csv.gz", pd.DataFrame(target_member_rows))
    common.atomic_csv(output / "d2_availability_curve_summary.csv.gz", curve_summary)
    common.atomic_json(output / "d2_availability_feature_manifest.json", feature_manifest)
    common.atomic_json(output / "d2_server_run.json", dict(
        schema=SCHEMA, signature=signature, source_model_hash_match=model_hash_match,
        target_events=int(len(selected_ids)), all_formal_events=int(len(formal_ids)),
        partial=bool(limit_events), limit_events=int(limit_events), worker_count=int(workers),
        windows=len(window_rows), ready_windows=sum(row["status"] in {"ready", "resumed"}
                                                       for row in window_rows),
        missing_windows=sum(row["status"] not in {"ready", "resumed", "omitted_by_limit_events",
                                                     "no_mapped_target"} for row in window_rows),
        unique_anchors=len(all_anchors), feature_rows=int(len(features)),
        feature_column_count=int(len(feature_column_names)),
        model_names=list(models),
        rank_join_source=input_data["replay"] + "/target_trajectories.csv.gz",
        risk_score_scope="cohort rows only; not a whole-network ranking"))


def run_audit(source_review, output, source_run=None, legacy_dir=None, m1_run=None,
              next_dir=None, month="202608", controls_per_target=2,
              seed=20261023, limit_events=0, workers=2):
    """Run D2 export audit and, when server paths are present, cohort diagnostics.

    Args follow the root-owned CLI contract. The review input is always read-only;
    server mode writes only beneath ``output`` and reads windows via the existing
    runtime bridge. ``limit_events`` is an explicit partial precheck marker.
    """
    common.require(int(controls_per_target) >= 0, "controls_per_target must be nonnegative")
    common.require(0 <= int(limit_events), "limit_events must be nonnegative")
    common.require(1 <= int(workers) <= 4, "workers must be in 1..4")
    month = _month_key(month)
    source_data = _read_source(source_review, month)
    data = _validate_inputs(source_data, month)
    server_mode = any(value is not None for value in (source_run, legacy_dir, m1_run, next_dir))
    if server_mode:
        common.require(source_run is not None and legacy_dir is not None and m1_run is not None,
                       "Server mode requires source_run, legacy_dir, and m1_run")
    output = Path(output).expanduser().resolve()
    common.protect_output(source_data["source_path"], output)
    server_data = None
    if server_mode:
        # Load the read-only server contract first so output protection also
        # covers the original raw-cache source, which may differ from source_run.
        server_data = runtime_bridge.server_context(source_run, legacy_dir,
                                                    m1_run=m1_run, next_dir=next_dir)
        _protect_server_output_paths(output, server_data, source_run=source_run,
                                     legacy_dir=legacy_dir, m1_run=m1_run,
                                     next_dir=next_dir)
        _validate_server_model_binding(data, server_data)
    selected_event_ids = None
    if int(limit_events):
        formal = data["ledger"][data["ledger"].event_id.astype(str).map(data["formal"]).fillna(False)]
        formal_order = formal.event_id.astype(str).drop_duplicates().tolist()
        if server_mode:
            server_mapped = server_data["mapped"]
            mapped_ids = set(server_mapped.event_id.astype(str))
            selected_event_ids = [event_id for event_id in formal_order if event_id in mapped_ids][
                :int(limit_events)]
        else:
            selected_event_ids = formal_order[:int(limit_events)]
    exported = _build_export(data, output, month, partial=bool(limit_events),
                             selected_event_ids=selected_event_ids)
    contract = _file_contract(data, month=month, controls_per_target=controls_per_target,
                              seed=seed, limit_events=limit_events, workers=workers,
                              server=server_mode, source_run=source_run,
                              legacy_dir=legacy_dir, m1_run=m1_run, next_dir=next_dir)
    with common.writer_lock(output):
        _write_export(output, exported, contract)
        if server_mode:
            _server_diagnostics(exported, output, source_run=source_run, legacy_dir=legacy_dir,
                                m1_run=m1_run, next_dir=next_dir,
                                controls_per_target=controls_per_target, seed=seed,
                                limit_events=limit_events, workers=workers,
                                server_data=server_data)
    return output
