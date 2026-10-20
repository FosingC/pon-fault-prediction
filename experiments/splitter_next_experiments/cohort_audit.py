"""Read-only cohort evaluability ledger for a selected splitter replay."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pandas as pd

try:  # Supports both ``import splitter_next_experiments.cohort_audit`` and flat imports.
    from . import support
except ImportError:  # pragma: no cover - exercised by direct script-style imports.
    import support


BOARD = "all_objects"
CLASSIFICATIONS = (
    "hit",
    "unresolved",
    "missing_anchor",
    "no_observation",
    "observed_missed",
    "unknown_observation",
    "boundary_or_not_evaluated",
)
_COUNT_FIELDS = ("mapped_objects", "scored_objects", "affected_observed_objects")


class _ReplaySourceFiles(support.SourceFiles):
    """Avoid passing a remote absolute pointer candidate to SourceFiles._name.

    Older support.py versions try the leading-slash candidate before trying path
    suffixes inside the ZIP. It is never a valid ZIP member, so skip it and let
    the inherited resolve_replay locate the unique relative suffix.
    """

    def exists(self, name):
        if str(name).startswith("/"):
            return False
        return super().exists(name)


def _month_key(value):
    text = "" if value is None else str(value).strip()
    match = re.fullmatch(r"(\d{4})[-/]?(\d{2})", text)
    if not match:
        raise ValueError("month must be YYYYMM or YYYY-MM: " + text)
    return match.group(1) + match.group(2)


def _month_from_value(value):
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    match = re.fullmatch(r"(\d{4})[-/]?(\d{2})", text)
    if match:
        return match.group(1) + match.group(2)
    parsed = pd.to_datetime(text, errors="coerce")
    return None if pd.isna(parsed) else parsed.strftime("%Y%m")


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
    if isinstance(value, bool):
        return value
    if hasattr(value, "item"):
        scalar = value.item()
        if isinstance(scalar, bool):
            return scalar
        value = scalar
    if isinstance(value, (int, float)) and not isinstance(value, bool):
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
        numeric = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"Invalid count in {field}: {value!r}") from None
    if not math.isfinite(numeric) or not numeric.is_integer():
        if allow_missing and math.isnan(numeric):
            return None
        raise ValueError(f"Count must be a finite integer in {field}: {value!r}")
    count = int(numeric)
    if count < 0:
        raise ValueError(f"Negative count in {field}: {count}")
    return count


def _timestamp(value, field):
    parsed = pd.to_datetime(value, errors="coerce")
    if pd.isna(parsed):
        raise ValueError(f"Invalid detected_time in {field}: {value!r}")
    return pd.Timestamp(parsed)


def _text_present(value):
    return not _missing(value) and bool(str(value).strip())


def _json_values(values):
    return json.dumps(sorted({str(value) for value in values if _text_present(value)}),
                      ensure_ascii=False)


def _metric_members(replay):
    return f"{replay}/event_metrics.csv" if replay else "event_metrics.csv"


def _selected_metrics(raw_metrics, model):
    required = {"event_id", "detected_time", "model_name", "board", "stage",
                "mapped_objects", "scored_objects", "affected_observed_objects",
                "primary_anchor_committed", "validation_complete", "any_hit_top50",
                "event_best_rank"}
    missing = sorted(required - set(raw_metrics.columns))
    support.require(not missing, "event_metrics.csv is missing columns: " + ", ".join(missing))
    selected = raw_metrics[(raw_metrics["model_name"].astype(str) == str(model)) &
                           (raw_metrics["board"].astype(str) == BOARD)].copy()
    support.require(not selected.empty,
                    f"No event_metrics rows for model={model!r}, board={BOARD!r}")
    support.require(selected.event_id.notna().all(), "Missing event_id in event_metrics.csv")
    selected["event_id"] = selected["event_id"].astype(str)
    selected["stage"] = selected["stage"].astype(str).str.strip()
    support.require(selected["event_id"].ne("").all(), "Blank event_id in event_metrics.csv")
    support.require(selected["stage"].isin(["S2", "S3"]).all(),
                    "Unexpected stage in selected event_metrics rows")
    duplicate = selected.duplicated(["event_id", "stage"], keep=False)
    support.require(not duplicate.any(), "Duplicate event_id/stage rows in selected event_metrics")

    for field in _COUNT_FIELDS:
        parsed = [
            _count(value, f"event_metrics.{field} event={event_id} stage={stage}",
                   allow_missing=(field == "affected_observed_objects"))
            for event_id, stage, value in zip(selected.event_id, selected.stage, selected[field])
        ]
        selected["audit_" + field] = pd.Series(parsed, index=selected.index, dtype=object)
    selected["audit_hit"] = [
        _strict_bool(value, f"event_metrics.any_hit_top50 event={event_id} stage={stage}")
        for event_id, stage, value in zip(selected.event_id, selected.stage,
                                          selected.any_hit_top50)
    ]
    selected["audit_anchor"] = [
        _strict_bool(value, f"event_metrics.primary_anchor_committed event={event_id} stage={stage}",
                     allow_missing=True)
        for event_id, stage, value in zip(selected.event_id, selected.stage,
                                          selected.primary_anchor_committed)
    ]
    selected["audit_validation"] = [
        _strict_bool(value, f"event_metrics.validation_complete event={event_id} stage={stage}",
                     allow_missing=True)
        for event_id, stage, value in zip(selected.event_id, selected.stage,
                                          selected.validation_complete)
    ]
    selected["audit_rank"] = pd.to_numeric(selected.event_best_rank, errors="coerce")
    invalid_rank = selected.event_best_rank.notna() & selected["audit_rank"].isna()
    support.require(not invalid_rank.any(), "Invalid event_best_rank in selected event_metrics")
    for row in selected.itertuples(index=False):
        mapped = getattr(row, "audit_mapped_objects")
        scored = getattr(row, "audit_scored_objects")
        observed = getattr(row, "audit_affected_observed_objects")
        hit = getattr(row, "audit_hit")
        rank = getattr(row, "audit_rank")
        support.require(scored <= mapped,
                        f"scored_objects exceeds mapped_objects for event={row.event_id} "
                        f"stage={row.stage}")
        support.require(_missing(observed) or observed <= mapped,
                        f"affected_observed_objects exceeds mapped_objects for "
                        f"event={row.event_id} stage={row.stage}")
        if mapped == 0:
            support.require(scored == 0 and (_missing(observed) or observed == 0),
                            f"Nonzero counts for zero-target event={row.event_id} "
                            f"stage={row.stage}")
        if rank is not None and not pd.isna(rank):
            support.require(math.isfinite(float(rank)) and float(rank) > 0 and
                            float(rank).is_integer(),
                            f"Invalid event_best_rank for event={row.event_id} stage={row.stage}")
        if hit:
            support.require(mapped > 0 and scored > 0 and rank is not None and
                            not pd.isna(rank) and float(rank) <= 50,
                            f"Hit without a scored rank for event={row.event_id} stage={row.stage}")
        elif rank is not None and not pd.isna(rank):
            support.require(float(rank) > 50,
                            f"Top-50 rank contradicts any_hit_top50=False for "
                            f"event={row.event_id} stage={row.stage}")

    # Compare timestamps across model layers before event-level aggregation.
    for event_id, rows in selected.groupby("event_id", sort=False):
        detected = {_timestamp(value, f"event_metrics event={event_id}")
                    for value in rows.detected_time}
        support.require(len(detected) == 1,
                        f"Inconsistent detected_time across layers for event={event_id}")
    return selected


def _classify(rows):
    layers = list(rows.itertuples(index=False))
    target_layers = [row for row in layers if getattr(row, "audit_mapped_objects") > 0]
    mapped_total = sum(getattr(row, "audit_mapped_objects") for row in layers)
    hit = any(getattr(row, "audit_hit") for row in layers)
    scored_total = sum(getattr(row, "audit_scored_objects") for row in layers)
    observed_values = [
        None if _missing(getattr(row, "audit_affected_observed_objects")) else
        int(getattr(row, "audit_affected_observed_objects"))
        for row in target_layers
    ]
    observed_complete = all(value is not None for value in observed_values)
    observed_total = sum(value for value in observed_values if value is not None) \
        if observed_complete else None

    def all_true_state(values):
        if not values:
            return None
        if any(value is False for value in values):
            return False
        return True if all(value is True for value in values) else None

    # primary_anchor_committed is event-local. validation_complete describes
    # the full replay and is kept as a separate field, never used as a proxy
    # for a particular event's committed anchor.
    anchors_complete = all_true_state([getattr(row, "audit_anchor") for row in target_layers])
    event_validation_complete = all_true_state(
        [getattr(row, "audit_validation") for row in target_layers])
    score_complete = all(getattr(row, "audit_scored_objects") ==
                         getattr(row, "audit_mapped_objects")
                         for row in target_layers)

    if hit:
        classification = "hit"
    elif mapped_total == 0:
        classification = "unresolved"
    elif anchors_complete is not True:
        classification = "missing_anchor"
    elif not score_complete or not observed_complete:
        classification = "unknown_observation"
    elif observed_total == 0:
        classification = "no_observation"
    else:
        classification = "observed_missed"

    return {
        "classification": classification,
        "mapped_objects_total": mapped_total,
        "scored_objects_total": scored_total,
        "affected_observed_objects_total": observed_total,
        "affected_observed_count_complete": observed_complete,
        "has_top50_hit": hit,
        "has_mapped_targets": mapped_total > 0,
        "anchors_complete": anchors_complete,
        "event_validation_complete": event_validation_complete,
        "score_coverage_complete": score_complete,
        "formal_layers": "|".join(sorted({getattr(row, "stage") for row in layers})),
        "evaluation_statuses": _json_values(getattr(row, "evaluation_status", None)
                                             for row in layers),
        "event_metrics_ledger_statuses": _json_values(getattr(row, "ledger_status", None)
                                                       for row in layers),
    }


def _mapping_review_reason(source_row, facts):
    reasons = []
    if facts["classification"] == "unresolved":
        reasons.append("no_mapped_target_objects_in_selected_event_metrics")
    if "complete_stage_mapping" in source_row.index:
        complete = _strict_bool(source_row["complete_stage_mapping"],
                                "source_om_ledger.complete_stage_mapping",
                                allow_missing=True)
        if complete is not True:
            reasons.append("source_mapping_not_marked_complete")
    for column, code in (("review_reasons", "source_review_reasons_present"),
                         ("unmatched_tokens_json", "unmatched_tokens_present"),
                         ("ambiguous_tokens_json", "ambiguous_tokens_present"),
                         ("unresolved_fragments_json", "unresolved_fragments_present")):
        if column in source_row.index and _text_present(source_row[column]):
            raw = str(source_row[column]).strip()
            if raw not in {"[]", "null", "None"}:
                reasons.append(code)
    for column in ("status", "mapping_status"):
        if column in source_row.index and _text_present(source_row[column]):
            normalized = str(source_row[column]).strip().lower()
            if normalized in {"unresolved_label_or_topology", "unmapped", "unresolved",
                              "incomplete", "mapping_incomplete"}:
                reasons.append("source_" + column + "_unresolved")
    return ";".join(dict.fromkeys(reasons))


def run_audit(source_run, output, month="202608", model="selected_preaug", token="refit") -> Path:
    """Build a read-only, event-level evaluability cohort ledger.

    ``source_run`` is a replay bundle directory or its review ZIP. Input members
    are only read. Results are frozen by their input hashes and written beneath
    ``output``; changing any used input requires a fresh output directory.
    """
    month_key = _month_key(month)
    output = Path(output).expanduser().resolve()
    source_run = Path(source_run).expanduser().resolve()
    support.protect_output(source_run, output)

    with _ReplaySourceFiles(source_run) as source:
        ledger_member = "source_om_ledger.csv"
        pointer_member = f"{token}_{month_key}_latest.json"
        support.require(source.exists(ledger_member),
                        "Source is missing source_om_ledger.csv")
        if source.exists(pointer_member):
            pointer = source.read_json(pointer_member)
            replay_member = source.resolve_replay(month_key, token)
            pointer_hash = source.file_digest(pointer_member)
        elif source.exists("event_metrics.csv"):
            pointer = {}
            replay_member = ""
            pointer_hash = None
        else:
            raise ValueError("Source is missing the replay pointer and root event_metrics.csv")

        metrics_member = _metric_members(replay_member)
        support.require(source.exists(metrics_member),
                        "Resolved replay is missing event_metrics.csv: " + metrics_member)
        ledger = source.read_csv(ledger_member)
        raw_metrics = source.read_csv(metrics_member)
        ledger_hash = source.file_digest(ledger_member)
        metrics_hash = source.file_digest(metrics_member)

    support.require("event_id" in ledger.columns and "detected_time" in ledger.columns,
                    "source_om_ledger.csv requires event_id and detected_time")
    ledger = ledger.copy()
    support.require(ledger.event_id.notna().all(), "Missing event_id in source_om_ledger.csv")
    ledger["event_id"] = ledger.event_id.astype(str)
    support.require(ledger.event_id.ne("").all(), "Blank event_id in source_om_ledger.csv")
    # Invalid dates must not disappear during month filtering.
    for event_id, detected_time in zip(ledger.event_id, ledger.detected_time):
        _timestamp(detected_time, f"source_om_ledger event={event_id}")
    month_values = ledger["month"] if "month" in ledger.columns else ledger["detected_time"]
    ledger["_month_key"] = [
        _month_from_value(month_value) or _month_from_value(detected_time)
        for month_value, detected_time in zip(month_values, ledger.detected_time)
    ]
    cohort = ledger[ledger._month_key == month_key].copy().drop(columns=["_month_key"])
    support.require(not cohort.empty, f"No source ledger events for month={month_key}")
    duplicate_source = cohort.event_id.duplicated(keep=False)
    support.require(not duplicate_source.any(),
                    "Duplicate source ledger event_id in requested month")
    cohort_times = {row.event_id: _timestamp(row.detected_time,
                                             f"source_om_ledger event={row.event_id}")
                    for row in cohort.itertuples(index=False)}

    selected = _selected_metrics(raw_metrics, str(model))
    source_ids = set(cohort.event_id)
    metric_ids = set(selected.event_id)
    extra_metrics = sorted(metric_ids - source_ids)
    support.require(not extra_metrics,
                    "Selected event_metrics contain events absent from source ledger: " +
                    ", ".join(extra_metrics[:10]))
    for event_id, rows in selected.groupby("event_id", sort=False):
        metric_time = _timestamp(rows.detected_time.iloc[0],
                                 f"event_metrics event={event_id}")
        support.require(metric_time == cohort_times[event_id],
                        f"Inconsistent detected_time between source ledger and event_metrics "
                        f"for event={event_id}")

    event_facts = {}
    for event_id, rows in selected.groupby("event_id", sort=False):
        facts = _classify(rows)
        event_facts[event_id] = facts
        source_row = cohort.loc[cohort.event_id == event_id].iloc[0]
        if "mapped_target_objects" in cohort.columns:
            ledger_mapped = _count(source_row["mapped_target_objects"],
                                   f"source_om_ledger.mapped_target_objects event={event_id}",
                                   allow_missing=True)
            if ledger_mapped is not None:
                support.require(ledger_mapped == facts["mapped_objects_total"],
                                f"Mapped target count mismatch for event={event_id}: "
                                f"ledger={ledger_mapped}, event_metrics="
                                f"{facts['mapped_objects_total']}")

    cohort["formal_evaluated"] = cohort.event_id.isin(metric_ids)
    cohort["selected_model"] = str(model)
    cohort["selected_board"] = BOARD
    cohort["cohort_classification"] = [
        event_facts[event_id]["classification"] if event_id in event_facts
        else "boundary_or_not_evaluated" for event_id in cohort.event_id
    ]
    cohort["review_status"] = "待核查"
    fact_fields = ["mapped_objects_total", "scored_objects_total",
                   "affected_observed_objects_total", "affected_observed_count_complete",
                   "has_top50_hit", "anchors_complete",
                   "event_validation_complete", "score_coverage_complete", "formal_layers",
                   "evaluation_statuses",
                   "event_metrics_ledger_statuses"]
    for field in fact_fields:
        cohort[field] = [event_facts.get(event_id, {}).get(field)
                         for event_id in cohort.event_id]
    if "mapped_target_objects" in cohort.columns:
        source_mapped = [
            _count(value, "source_om_ledger.mapped_target_objects", allow_missing=True)
            for value in cohort.mapped_target_objects
        ]
        cohort["has_mapped_targets"] = [
            (count > 0) if count is not None else
            event_facts.get(event_id, {}).get("has_mapped_targets")
            for event_id, count in zip(cohort.event_id, source_mapped)
        ]
    else:
        cohort["has_mapped_targets"] = [
            event_facts.get(event_id, {}).get("has_mapped_targets")
            for event_id in cohort.event_id
        ]
    cohort["boundary_reason"] = [
        "event_absent_from_selected_model_all_objects_event_metrics" if event_id not in metric_ids
        else "" for event_id in cohort.event_id
    ]
    cohort["mapping_review_reason"] = [
        _mapping_review_reason(cohort.loc[index], event_facts.get(event_id, {
            "classification": "boundary_or_not_evaluated"}))
        for index, event_id in zip(cohort.index, cohort.event_id)
    ]

    detail = selected.drop(columns=[column for column in selected.columns
                                    if column.startswith("audit_")]).copy()
    detail["event_classification"] = detail.event_id.map(
        lambda event_id: event_facts[event_id]["classification"])
    detail["event_validation_complete"] = detail.event_id.map(
        lambda event_id: event_facts[event_id]["event_validation_complete"])
    detail["review_status"] = "待核查"

    mapping_mask = cohort.mapping_review_reason.astype(str).str.strip().ne("")
    mapping_queue = cohort[mapping_mask].copy()
    mapping_queue["review_reason"] = mapping_queue.mapping_review_reason
    noobs_queue = cohort[cohort.cohort_classification == "no_observation"].copy()
    noobs_queue["review_reason"] = (
        "all_mapped_targets_have_zero_affected_observation_count_with_complete_score_coverage")
    boundary_queue = cohort[cohort.cohort_classification ==
                            "boundary_or_not_evaluated"].copy()
    boundary_queue["review_reason"] = boundary_queue.boundary_reason

    full_counts = cohort.cohort_classification.value_counts().to_dict()
    formal_cohort = cohort[cohort.formal_evaluated]
    formal_counts = formal_cohort.cohort_classification.value_counts().to_dict()
    support.require(sum(int(value) for value in full_counts.values()) == len(cohort),
                    "Classification counts do not sum to full denominator")
    support.require(sum(int(value) for value in formal_counts.values()) == len(formal_cohort),
                    "Classification counts do not sum to formal denominator")

    def _mapped_event_count(frame):
        return int(frame.has_mapped_targets.fillna(False).astype(bool).sum())

    def _mapped_target_count(frame):
        if "mapped_target_objects" in frame:
            parsed = [_count(value, "source_om_ledger.mapped_target_objects", allow_missing=True)
                      for value in frame.mapped_target_objects]
            return int(sum(value for value in parsed if value is not None))
        return None

    mapped_full = _mapped_event_count(cohort)
    mapped_formal = _mapped_event_count(formal_cohort)
    noobs_full = int((cohort.cohort_classification == "no_observation").sum())
    noobs_formal = int((formal_cohort.cohort_classification == "no_observation").sum())
    audit = {
        "schema": "splitter_cohort_evaluability_audit_v1",
        "month": month_key,
        "model": str(model),
        "board": BOARD,
        "token": str(token),
        "replay_member": replay_member,
        "replay_signature": pointer.get("signature"),
        "input_hashes": {
            ledger_member: ledger_hash,
            metrics_member: metrics_hash,
            **({pointer_member: pointer_hash} if pointer_hash else {}),
        },
        "denominators": {"full": int(len(cohort)), "formal": int(len(formal_cohort))},
        "mapped_counts": {
            "full_mapped_events": mapped_full,
            "formal_mapped_events": mapped_formal,
            "full_mapped_target_objects": _mapped_target_count(cohort),
            "formal_mapped_target_objects": _mapped_target_count(formal_cohort),
        },
        "no_observation_counts": {
            "full_events": noobs_full,
            "formal_events": noobs_formal,
            "full_mapped_target_objects": int(cohort.loc[
                cohort.cohort_classification == "no_observation",
                "mapped_objects_total"].fillna(0).sum()),
            "formal_mapped_target_objects": int(formal_cohort.loc[
                formal_cohort.cohort_classification == "no_observation",
                "mapped_objects_total"].fillna(0).sum()),
        },
        "classification_counts": {
            "full": {name: int(full_counts.get(name, 0)) for name in CLASSIFICATIONS},
            "formal": {name: int(formal_counts.get(name, 0)) for name in CLASSIFICATIONS
                       if name != "boundary_or_not_evaluated"},
        },
        "review_queue_counts": {
            "mapping": int(len(mapping_queue)),
            "no_observation": int(len(noobs_queue)),
            "boundary": int(len(boundary_queue)),
        },
        "classification_priority": list(CLASSIFICATIONS),
        "observation_evidence": {
            "count_field": "affected_observed_objects",
            "complete_when": "all mapped layers have committed primary anchors, completed validation, "
                             "scored_objects equal mapped_objects, and nonmissing observation counts",
            "no_observation_when": "all mapped targets have zero affected_observed_objects",
        },
    }
    contract = {
        "schema": "splitter_cohort_evaluability_contract_v1",
        "month": month_key,
        "model": str(model),
        "board": BOARD,
        "token": str(token),
        "replay_member": replay_member,
        "replay_signature": pointer.get("signature"),
        "input_hashes": audit["input_hashes"],
        "classification_priority": list(CLASSIFICATIONS),
        "rules": audit["observation_evidence"],
    }

    with support.writer_lock(output):
        support.freeze_output(output, contract)
        support.atomic_csv(output / "source_event_cohort.csv", cohort)
        support.atomic_csv(output / "formal_event_details.csv", detail)
        support.atomic_csv(output / "mapping_review_queue.csv", mapping_queue)
        support.atomic_csv(output / "no_observation_review_queue.csv", noobs_queue)
        support.atomic_csv(output / "boundary_review_queue.csv", boundary_queue)
        support.atomic_json(output / "cohort_audit.json", audit)
    return output
