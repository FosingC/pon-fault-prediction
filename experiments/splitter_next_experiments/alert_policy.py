"""Causal single-point and two-consecutive-point policy evaluation.

The evaluator consumes frozen Top-50 rankings and event reports. It never
loads the full ranking table into memory and never re-scores a model.
"""
from __future__ import annotations

import csv
from decimal import Decimal, InvalidOperation
import gzip
import hashlib
import io
import json
import math
import os
import time
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from splitter_next_experiments import support
except ModuleNotFoundError:  # Running this file directly from its folder.
    import support


POLICIES = ("single", "two_consecutive")
TOP_K = (10, 20, 50)
STAGES = ("S2", "S3")
RANKING_CHUNK_SIZE = 100_000
RANKING_REQUIRED = ("decision_time", "latest_allowed_sample_time", "model_name",
                    "board", "stage", "object_id", "risk_score", "rank",
                    "universe_size")
EPISODE_COLUMNS = ("episode_id", "first_time", "confirmation_time", "last_time",
                   "left_censored", "right_censored", "left_censor_reason",
                   "right_censor_reason", "object_id", "model_name", "stage", "K",
                   "policy", "episode_points", "is_confirmed", "confirmation_lag_minutes",
                   "partial_replay")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _truth(value, label="boolean"):
    """Parse CSV/JSON booleans without treating the string 'False' as true."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        raise ValueError("Missing " + label)
    normalized = str(value).strip().lower()
    if normalized in ("true", "1"):
        return True
    if normalized in ("false", "0"):
        return False
    raise ValueError("Invalid " + label + ": " + str(value))


def _timestamp(value, label="timestamp"):
    result = pd.to_datetime(value, errors="coerce")
    _require(not pd.isna(result), "Invalid " + label + ": " + str(value))
    result = pd.Timestamp(result)
    _require(result.tzinfo is None, "Timezone-aware " + label + " is unsupported")
    return result


def _add_reason(reasons, value):
    if value not in reasons:
        reasons.append(value)


def _month_anchors(month):
    month = str(month)
    _require(len(month) == 6 and month.isdigit(), "month must be YYYYMM")
    start = pd.Timestamp(month[:4] + "-" + month[4:] + "-01")
    end = start + pd.offsets.MonthBegin(1)
    anchors = list(pd.date_range(start, end, freq="15min", inclusive="left"))
    return start, end, anchors


def _resolve_replay(files, month, token):
    pointer_name = f"{token}_{month}_latest.json"
    _require(files.exists(pointer_name), "Replay pointer not found: " + pointer_name)
    pointer = files.read_json(pointer_name)
    directory = str(pointer["directory"]).replace("\\", "/").rstrip("/")
    parts = [part for part in directory.split("/") if part]
    candidates = []
    for index in range(len(parts)):
        suffix = "/".join(parts[index:])
        if suffix and files.exists(suffix + "/score_audit.json"):
            candidates.append(suffix)
    candidates = sorted(set(candidates), key=lambda item: (len(item), item))
    _require(len(candidates) == 1,
             "Replay pointer cannot resolve uniquely inside source: " + directory)
    return pointer_name, pointer, candidates[0]


def _ranking_member(files, replay_dir):
    candidates = [replay_dir + "/" + name for name in
                  ("top50_rankings.csv.gz", "top50.csv.gz", "top50_rankings.csv")
                  if files.exists(replay_dir + "/" + name)]
    _require(len(candidates) == 1,
             "Expected one Top-50 rankings member; found " + repr(candidates))
    return candidates[0]


def _hash_inputs(files, names):
    return {name: files.file_digest(name) for name in sorted(set(names))}


def _read_small_csv(files, name):
    _require(files.exists(name), "Required replay member not found: " + name)
    return files.read_csv(name, dtype=str, keep_default_na=False, low_memory=False)


def _audit_bool(audit, key, reasons):
    if key not in audit:
        _add_reason(reasons, "score_audit_missing_" + key)
        return False
    try:
        value = _truth(audit[key], "score_audit." + key)
    except ValueError:
        _add_reason(reasons, "score_audit_invalid_" + key)
        return False
    if not value:
        _add_reason(reasons, "score_audit_false_" + key)
    return value


def _verify_score_binding(pointer, contract, score_audit):
    schema=contract.get("schema")
    if schema in ("splitter_validation_streaming_v1", "splitter_next_score_v1"):
        expected_signature=(support.value_digest(contract) if schema=="splitter_validation_streaming_v1"
                            else contract.get("signature"))
        _require(expected_signature and score_audit.get("signature")==expected_signature and
                 pointer.get("signature")==expected_signature,
                 "Replay pointer, score contract and score audit belong to different versions")
        _require(contract.get("model_hashes")==score_audit.get("model_hashes"),
                 "Score contract and score audit refer to different model weights")


def _prepare_audits(month, contract, score_audit, window, event_metrics, trajectories,
                    requested_models, reasons):
    start, end, expected_anchors = _month_anchors(month)
    contract_anchors = [_timestamp(value, "score_contract anchor")
                        for value in contract.get("anchors", [])]
    if contract_anchors != expected_anchors:
        _add_reason(reasons, "score_contract_anchor_schedule_mismatch")
    expected_models = contract.get("model_stages", {})
    _require(isinstance(expected_models, dict) and bool(expected_models),
             "score_contract.model_stages is missing")
    for model in requested_models:
        _require(model in expected_models, "Requested model absent from contract: " + model)
    expected_groups = {(str(model), str(stage))
                       for model, stages in expected_models.items() for stage in stages}
    _require(all(stage in STAGES for _, stage in expected_groups),
             "score_contract contains an unsupported stage")
    if len(contract_anchors) != int(score_audit.get("expected_anchors", -1)):
        _add_reason(reasons, "score_audit_contract_anchor_count_mismatch")
    if int(score_audit.get("expected_anchors", -1)) != len(expected_anchors):
        _add_reason(reasons, "score_audit_expected_anchor_count_mismatch")
    if int(score_audit.get("committed_anchors", -1)) != len(expected_anchors):
        _add_reason(reasons, "score_audit_committed_anchor_count_mismatch")
    for key in ("complete", "validation_complete", "model_training_complete",
                "primary_anchors_complete", "trajectory_complete"):
        _audit_bool(score_audit, key, reasons)

    required_window = {"anchor", "status", "problems", "committed"}
    _require(required_window.issubset(window.columns), "window_audit schema is incomplete")
    window_stamps = []
    for value in window.anchor:
        window_stamps.append(_timestamp(value, "window_audit anchor"))
    if len(window_stamps) != len(set(window_stamps)):
        _add_reason(reasons, "window_audit_duplicate_anchors")
    if set(window_stamps) != set(expected_anchors) or len(window_stamps) != len(expected_anchors):
        _add_reason(reasons, "window_audit_anchor_coverage_mismatch")
    window_by_time = {}
    for index, row in window.iterrows():
        stamp = window_stamps[index]
        if stamp in window_by_time:
            continue
        try:
            committed = _truth(row.committed, "window_audit.committed")
        except ValueError:
            committed = False
            _add_reason(reasons, "window_audit_invalid_committed")
        problems = str(row.problems).strip()
        try:
            decoded = json.loads(problems) if problems else []
        except (TypeError, json.JSONDecodeError):
            decoded = [problems]
        if str(row.status).strip().lower() != "ready" or not committed or decoded:
            _add_reason(reasons, "window_audit_not_ready_or_committed")
        window_by_time[stamp] = (str(row.status), committed, decoded)

    required_event = {"event_id", "reference_no", "detected_time", "decision_time",
                      "model_name", "board", "scope", "stage", "mapped_objects",
                      "validation_complete", "all_source_event", "any_hit_top10",
                      "any_hit_top20", "any_hit_top50", "all_mapped_hit_top10",
                      "all_mapped_hit_top20", "all_mapped_hit_top50"}
    _require(required_event.issubset(event_metrics.columns), "event_metrics schema is incomplete")
    for column in ("validation_complete", "all_source_event", "primary_anchor_committed"):
        if column in event_metrics:
            parsed = []
            for value in event_metrics[column]:
                try:
                    parsed.append(_truth(value, "event_metrics." + column))
                except ValueError:
                    parsed.append(False)
                    _add_reason(reasons, "event_metrics_invalid_" + column)
            event_metrics[column + "_parsed"] = parsed
    formal = event_metrics[event_metrics.all_source_event_parsed]
    formal_ids = set(formal.event_id.astype(str))
    source_count = int(score_audit.get("source_events", len(formal_ids)))
    if len(formal_ids) != source_count:
        _add_reason(reasons, "formal_source_event_count_mismatch")
    if not event_metrics.validation_complete_parsed.all():
        _add_reason(reasons, "event_metrics_validation_incomplete")
    if "primary_anchor_committed_parsed" in event_metrics and not event_metrics.primary_anchor_committed_parsed.all():
        _add_reason(reasons, "event_primary_anchor_not_committed")
    if event_metrics.duplicated(["event_id", "model_name", "board", "stage"]).any():
        raise ValueError("Duplicate event_metrics event/model/board/stage row")

    all_board = formal[formal.board.eq("all_objects")].copy()
    base_expected = len(formal_ids) * sum(len(stages) for stages in expected_models.values())
    if len(all_board) != base_expected:
        _add_reason(reasons, "formal_all_objects_event_rows_incomplete")
    primary_times = {}
    for event_id, part in all_board.groupby("event_id", sort=False):
        detected = {_timestamp(item, "event detected_time") for item in part.detected_time}
        decisions = {_timestamp(item, "event decision_time") for item in part.decision_time}
        if len(detected) != 1 or len(decisions) != 1:
            _add_reason(reasons, "event_metadata_inconsistent")
            continue
        detected_time, decision_time = next(iter(detected)), next(iter(decisions))
        if not (decision_time < detected_time):
            _add_reason(reasons, "event_primary_not_strictly_before_OM")
        if decision_time not in set(expected_anchors):
            _add_reason(reasons, "event_primary_outside_scoring_month")
        primary_times[str(event_id)] = (detected_time, decision_time)

    required_traj = {"decision_time", "model_name", "board", "stage", "object_id",
                     "event_id", "detected_time", "event_decision_time", "is_primary_decision"}
    _require(required_traj.issubset(trajectories.columns),
             "target_trajectories schema is incomplete")
    trajectory_bool = []
    for value in trajectories.is_primary_decision:
        try:
            trajectory_bool.append(_truth(value, "target_trajectories.is_primary_decision"))
        except ValueError:
            trajectory_bool.append(False)
            _add_reason(reasons, "target_trajectories_invalid_primary_flag")
    trajectories["is_primary_decision_parsed"] = trajectory_bool
    top_traj = trajectories[(trajectories.board == "all_objects") &
                            trajectories.model_name.isin(requested_models) &
                            trajectories.event_id.isin(formal_ids)].copy()
    target_sets = {}
    for key, part in top_traj.groupby(["model_name", "event_id", "stage"], sort=False):
        model, event_id, stage = map(str, key)
        target_sets[(model, event_id, stage)] = set(part.object_id.astype(str))
        if stage not in STAGES:
            _add_reason(reasons, "target_trajectories_unsupported_stage")
        if event_id in primary_times:
            om, primary = primary_times[event_id]
            if {_timestamp(x, "trajectory detected_time") for x in part.detected_time} != {om}:
                _add_reason(reasons, "target_trajectory_OM_mismatch")
            if {_timestamp(x, "trajectory event_decision_time") for x in part.event_decision_time} != {primary}:
                _add_reason(reasons, "target_trajectory_primary_time_mismatch")

    for model in requested_models:
        for event_id in formal_ids:
            for stage in STAGES:
                metric = all_board[(all_board.model_name == model) &
                                   (all_board.event_id.astype(str) == event_id) &
                                   (all_board.stage == stage)]
                if len(metric) != 1:
                    _add_reason(reasons, "formal_event_metric_missing_for_requested_model")
                    continue
                expected_count = pd.to_numeric(metric.iloc[0].mapped_objects, errors="coerce")
                actual = target_sets.get((model, event_id, stage), set())
                if pd.isna(expected_count) or int(expected_count) != len(actual):
                    _add_reason(reasons, "target_mapping_count_mismatch")
                elif int(expected_count) > 0 and not actual:
                    _add_reason(reasons, "target_mapping_missing_from_trajectories")

    for event_id in formal_ids:
        for stage in STAGES:
            target_sets_by_model = [target_sets.get((model, event_id, stage), set())
                                    for model in requested_models]
            if target_sets_by_model and any(value != target_sets_by_model[0]
                                            for value in target_sets_by_model[1:]):
                _add_reason(reasons, "target_identity_differs_between_models")

    return {
        "start": start, "end": end, "anchors": expected_anchors,
        "expected_models": expected_models, "expected_groups": expected_groups,
        "formal_ids": formal_ids, "formal_event_count": source_count,
        "primary_times": primary_times, "target_sets": target_sets,
        "all_board_metrics": all_board,
        "window_ready_count": sum(1 for value in window_by_time.values()
                                   if value[0].strip().lower() == "ready" and value[1] and not value[2]),
    }


class _AtomicGzipCSV:
    """Deterministic gzip CSV writer that publishes only a completed file."""

    def __init__(self, path, columns):
        self.path = Path(path)
        self.pending = self.path.with_name(self.path.name + ".pending")
        self.columns = list(columns)

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.raw = self.pending.open("wb")
        self.compressed = gzip.GzipFile(fileobj=self.raw, mode="wb", filename="", mtime=0)
        self.text = io.TextIOWrapper(self.compressed, encoding="utf-8", newline="")
        self.writer = csv.DictWriter(self.text, fieldnames=self.columns, extrasaction="ignore")
        self.writer.writeheader()
        return self

    def writerow(self, row):
        normalized = {key: _csv_value(row.get(key, "")) for key in self.columns}
        self.writer.writerow(normalized)

    def __exit__(self, error_type, error, traceback):
        try:
            self.text.flush()
            self.text.close()
            self.raw.close()
            if error_type is None:
                self.pending.replace(self.path)
            elif self.pending.exists():
                self.pending.unlink()
        except Exception:
            if self.pending.exists():
                self.pending.unlink()
            raise


def _csv_value(value):
    if value is None or value is pd.NA:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return "true" if bool(value) else "false"
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return pd.Timestamp(value).strftime("%Y-%m-%d %H:%M:%S")
    if isinstance(value, (float, np.floating)) and not math.isfinite(float(value)):
        return ""
    return value


def _episode_id(model, stage, k, object_id, first_time):
    raw = "\0".join((model, stage, str(k), object_id, str(first_time)))
    return "ep_" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]


def _first_quarter_at_or_after(value):
    value = pd.Timestamp(value)
    floor = value.floor("15min")
    return floor if floor == value else floor + pd.Timedelta(minutes=15)


def _has_quarter_in_range(start, end):
    if start > end:
        return False
    return _first_quarter_at_or_after(start) <= end


class _EpisodeProcessor:
    """Incremental episode state; a missing scored slot breaks continuity."""

    def __init__(self, models, month_start, month_end, writer, target_index,
                 partial_replay=False):
        self.models = tuple(models)
        self.month_start = month_start
        self.month_end = month_end
        self.writer = writer
        self.target_index = target_index
        self.partial_replay = partial_replay
        self.groups = [(model, stage, k) for model in self.models
                       for stage in STAGES for k in TOP_K]
        self.active = {group: {} for group in self.groups}
        self.force_left = {group: True for group in self.groups}
        self.daily = defaultdict(lambda: {
            "confirmations": 0, "confirmed_episode_objects": set(),
            "active_episode_count": 0, "active_objects": set(),
        })
        self.episode_counts = defaultdict(lambda: {"episodes": 0, "single_confirmations": 0,
                                                    "two_consecutive_confirmations": 0})
        self.event_matches = {}

    def process_slot(self, anchor, groups):
        """groups maps (model, stage) to {K: set(object_id)}; absent means unknown."""
        anchor = pd.Timestamp(anchor)
        for model in self.models:
            for stage in STAGES:
                per_k = groups.get((model, stage))
                for k in TOP_K:
                    group = (model, stage, k)
                    active = self.active[group]
                    if per_k is None or k not in per_k:
                        for object_id in sorted(active):
                            self._close(group, object_id, active[object_id], True,
                                        "missing_scoring_slot")
                        self.active[group] = {}
                        self.force_left[group] = True
                        continue
                    present = set(per_k[k])
                    for object_id in sorted(set(active) - present):
                        self._close(group, object_id, active[object_id], False, "")
                        del active[object_id]
                    for object_id in sorted(present):
                        if object_id in active:
                            active[object_id]["last_time"] = anchor
                            active[object_id]["episode_points"] += 1
                        else:
                            left = self.force_left[group] or anchor == self.month_start
                            if anchor == self.month_start:
                                left_reason = "month_start"
                            elif self.force_left[group]:
                                left_reason = "preceding_scoring_gap"
                            else:
                                left_reason = ""
                            active[object_id] = {
                                "first_time": anchor, "last_time": anchor,
                                "episode_points": 1, "left_censored": bool(left),
                                "left_censor_reason": left_reason,
                            }
                    self.force_left[group] = False

    def finish(self):
        for group in self.groups:
            active = self.active[group]
            for object_id in sorted(active):
                self._close(group, object_id, active[object_id], True, "month_end")
            self.active[group] = {}

    def _close(self, group, object_id, episode, right_censored, right_reason):
        model, stage, k = group
        first_time = episode["first_time"]
        last_time = episode["last_time"]
        points = int(episode["episode_points"])
        episode_id = _episode_id(model, stage, k, object_id, first_time)
        self.episode_counts[group]["episodes"] += 1
        for policy in POLICIES:
            confirmed = policy == "single" or points >= 2
            confirmation_time = first_time if policy == "single" else (
                first_time + pd.Timedelta(minutes=15) if confirmed else None)
            if confirmed:
                self.episode_counts[group][policy + "_confirmations"] += 1
                day = confirmation_time.strftime("%Y-%m-%d")
                record = self.daily[(day, model, stage, k, policy)]
                record["confirmations"] += 1
                record["confirmed_episode_objects"].add(object_id)
                first_active_day = confirmation_time.strftime("%Y-%m-%d")
                last_active_day = last_time.strftime("%Y-%m-%d")
                if first_active_day == last_active_day:
                    active_days = (first_active_day,)
                else:
                    active_days = (day.strftime("%Y-%m-%d") for day in pd.date_range(
                        confirmation_time.normalize(), last_time.normalize(), freq="D"))
                for active_day in active_days:
                    key = (active_day, model, stage, k, policy)
                    active_record = self.daily[key]
                    active_record["active_episode_count"] += 1
                    active_record["active_objects"].add(object_id)
            row = {
                "episode_id": episode_id,
                "first_time": first_time,
                "confirmation_time": confirmation_time,
                "last_time": last_time,
                "left_censored": episode["left_censored"],
                "right_censored": bool(right_censored),
                "left_censor_reason": episode["left_censor_reason"],
                "right_censor_reason": right_reason,
                "object_id": object_id, "model_name": model, "stage": stage,
                "K": k, "policy": policy, "episode_points": points,
                "is_confirmed": confirmed,
                "confirmation_lag_minutes": 0 if policy == "single" else (15 if confirmed else ""),
                "partial_replay": self.partial_replay,
            }
            self.writer.writerow(row)
            if confirmed:
                self._match_event_targets(group, object_id, episode, policy, confirmation_time)

    def _match_event_targets(self, group, object_id, episode, policy, confirmation_time):
        model, stage, k = group
        key = (model, stage, object_id)
        for target in self.target_index.get(key, []):
            event_id = target["event_id"]
            detected = target["detected_time"]
            primary = target["primary_time"]
            lower = target["window_start"]
            metric_key = (event_id, model, stage, k, policy)
            state = self.event_matches.setdefault(metric_key, {
                "confirmed": set(), "active": set(), "confirmed_60m": set(),
                "confirmed_120m": set(), "earliest": None,
            })
            if lower <= confirmation_time < detected and confirmation_time <= primary:
                state["confirmed"].add(object_id)
                if state["earliest"] is None or confirmation_time < state["earliest"]:
                    state["earliest"] = confirmation_time
                lead = (detected - confirmation_time).total_seconds() / 60
                if lead >= 60:
                    state["confirmed_60m"].add(object_id)
                if lead >= 120:
                    state["confirmed_120m"].add(object_id)
            if confirmation_time <= primary:
                active_start = max(episode["first_time"], lower, confirmation_time)
                active_end = min(episode["last_time"], primary)
                if _has_quarter_in_range(active_start, active_end):
                    state["active"].add(object_id)


def _validate_rank_group(part, anchor, model, stage, reasons):
    if len(part) > 50:
        raise ValueError(f"More than 50 rows at {anchor}, {model}, {stage}")
    if part.object_id.astype(str).eq("").any():
        raise ValueError(f"Blank object_id at {anchor}, {model}, {stage}")
    if part.object_id.astype(str).duplicated().any():
        raise ValueError(f"Duplicate object_id at {anchor}, {model}, {stage}")
    ranks = pd.to_numeric(part["rank"], errors="coerce")
    if ranks.isna().any() or not np.equal(ranks.to_numpy(), np.floor(ranks.to_numpy())).all():
        raise ValueError(f"Invalid rank at {anchor}, {model}, {stage}")
    rank_values = ranks.astype(int)
    if rank_values.duplicated().any():
        raise ValueError(f"Duplicate rank at {anchor}, {model}, {stage}")
    if ((rank_values < 1) | (rank_values > 50)).any():
        raise ValueError(f"Rank outside Top-50 at {anchor}, {model}, {stage}")
    if len(part) != 50 or set(rank_values) != set(range(1, 51)):
        _add_reason(reasons, "ranking_group_incomplete")
        return None
    score_values = []
    for value in part.risk_score.astype(str):
        try:
            score = Decimal(value)
        except InvalidOperation as error:
            raise ValueError(f"Invalid risk_score at {anchor}, {model}, {stage}") from error
        if not score.is_finite():
            raise ValueError(f"Invalid risk_score at {anchor}, {model}, {stage}")
        score_values.append(score)
    sizes = pd.to_numeric(part.universe_size, errors="coerce")
    if sizes.isna().any() or sizes.nunique() != 1 or int(sizes.iloc[0]) < 50:
        raise ValueError(f"Invalid universe_size at {anchor}, {model}, {stage}")
    ordered = part.assign(_rank=rank_values.to_numpy(), _risk=score_values).sort_values("_rank")
    risk = ordered._risk.tolist()
    ids = ordered.object_id.astype(str).to_numpy()
    if any(risk[index] < risk[index + 1] for index in range(len(risk) - 1)):
        raise ValueError(f"Score order conflicts with rank at {anchor}, {model}, {stage}")
    for index in range(49):
        if risk[index] == risk[index + 1] and ids[index] > ids[index + 1]:
            raise ValueError(f"Tie order conflicts with object_id at {anchor}, {model}, {stage}")
    return {k: set(ids[:k]) for k in TOP_K}


def _process_anchor_rows(rows, anchor, expected_groups, processor, reasons, stats):
    if rows.decision_time.astype(str).nunique() != 1:
        raise ValueError("Non-uniform decision_time inside a timestamp group")
    stamp = _timestamp(rows.decision_time.iloc[0], "ranking decision_time")
    if stamp != anchor:
        raise ValueError("Ranking group timestamp mismatch")
    latest = pd.to_datetime(rows.latest_allowed_sample_time, errors="coerce")
    expected_latest = anchor - pd.Timedelta(minutes=15)
    if latest.isna().any() or not latest.eq(expected_latest).all():
        raise ValueError("latest_allowed_sample_time must equal decision_time minus 15 minutes")
    if not rows.board.isin(("all_objects", "observed_main")).all():
        raise ValueError("Unexpected board in Top-50 rankings")
    rows = rows[rows.board.eq("all_objects")].copy()
    if rows.empty:
        _add_reason(reasons, "ranking_all_objects_board_missing_at_anchor")
        processor.process_slot(anchor, {})
        return
    if not rows.stage.isin(STAGES).all():
        raise ValueError("Unsupported stage in Top-50 rankings")
    models_seen = set(rows.model_name.astype(str))
    known_models = {model for model, _ in expected_groups}
    if not models_seen.issubset(known_models):
        raise ValueError("Unexpected model_name in Top-50 rankings")
    groups = {}
    actual_groups = set()
    for (model, stage), part in rows.groupby(["model_name", "stage"], sort=True):
        key = (str(model), str(stage))
        if key not in expected_groups:
            raise ValueError("Unexpected model/stage group: " + repr(key))
        actual_groups.add(key)
        groups[key] = _validate_rank_group(part, anchor, *key, reasons)
    missing = expected_groups - actual_groups
    if missing:
        _add_reason(reasons, "ranking_model_stage_missing_at_anchor")
    slot_groups = {key: groups.get(key) for key in expected_groups}
    stats["ranking_group_slots"] += len(actual_groups)
    stats["incomplete_or_missing_groups"] += len(missing) + sum(
        value is None for value in groups.values())
    stats["observed_anchors"].add(anchor)
    processor.process_slot(anchor, slot_groups)


def _stream_rankings(files, rankings_name, contract, anchors, processor, reasons, stats,
                     chunk_size=None):
    chunk_size = int(chunk_size or RANKING_CHUNK_SIZE)
    expected_groups = {(str(model), str(stage))
                       for model, stages in contract["model_stages"].items() for stage in stages}
    with files.open_binary(rankings_name) as stream:
        header = pd.read_csv(stream, nrows=0)
        _require(set(RANKING_REQUIRED).issubset(header.columns),
                 "Top-50 rankings schema is incomplete")
    carry = None
    last_record_time = None
    last_progress = time.perf_counter()
    anchor_lookup = set(anchors)

    def consume(rows):
        nonlocal stats
        if rows is None or rows.empty:
            return
        anchor = _timestamp(rows.decision_time.iloc[0], "ranking decision_time")
        _require(anchor in anchor_lookup, "Ranking timestamp outside the expected month: " + str(anchor))
        next_expected = stats["next_anchor_index"]
        while next_expected < len(anchors) and anchors[next_expected] < anchor:
            _add_reason(reasons, "ranking_scored_anchor_missing")
            processor.process_slot(anchors[next_expected], {})
            next_expected += 1
        _require(next_expected < len(anchors) and anchors[next_expected] == anchor,
                 "Ranking timestamp is out of expected order: " + str(anchor))
        _process_anchor_rows(rows, anchor, expected_groups, processor, reasons, stats)
        stats["next_anchor_index"] = next_expected + 1

    dtypes = {column: str for column in ("decision_time", "latest_allowed_sample_time",
                                        "model_name", "board", "stage", "object_id",
                                        "risk_score", "rank", "universe_size")}
    with files.open_binary(rankings_name) as stream:
        for chunk in pd.read_csv(stream, chunksize=chunk_size, dtype=dtypes,
                                 keep_default_na=False, usecols=list(RANKING_REQUIRED)):
            times = pd.to_datetime(chunk.decision_time, errors="coerce")
            if times.isna().any():
                raise ValueError("Invalid decision_time in Top-50 rankings")
            if not times.is_monotonic_increasing:
                raise ValueError("Top-50 decision_time moved backward inside a CSV chunk")
            if last_record_time is not None and times.iloc[0] < last_record_time:
                raise ValueError("Top-50 decision_time moved backward across CSV chunks")
            chunk["_parsed_time"] = times
            frame = pd.concat([carry, chunk], ignore_index=True) if carry is not None else chunk
            frame_times = frame._parsed_time
            unique_times = frame_times.drop_duplicates().tolist()
            if len(unique_times) > 1:
                for value in unique_times[:-1]:
                    consume(frame[frame._parsed_time == value].drop(columns="_parsed_time"))
                carry = frame[frame._parsed_time == unique_times[-1]].copy()
            else:
                carry = frame.copy()
            last_record_time = pd.Timestamp(times.iloc[-1])
            stats["ranking_rows"] += len(chunk)
            if time.perf_counter()-last_progress >= 30:
                print(f"[policy] rows={stats['ranking_rows']} anchors={len(stats['observed_anchors'])}/{len(anchors)}",flush=True)
                last_progress=time.perf_counter()
    if carry is not None and not carry.empty:
        consume(carry.drop(columns="_parsed_time"))
    next_expected = stats["next_anchor_index"]
    while next_expected < len(anchors):
        _add_reason(reasons, "ranking_scored_anchor_missing")
        processor.process_slot(anchors[next_expected], {})
        next_expected += 1
    stats["next_anchor_index"] = next_expected
    if len(stats["observed_anchors"]) != len(anchors):
        _add_reason(reasons, "ranking_scored_timestamp_count_mismatch")
    expected_slots = len(anchors) * len(expected_groups)
    if stats["ranking_group_slots"] != expected_slots:
        _add_reason(reasons, "ranking_model_stage_anchor_count_mismatch")


def _make_target_index(models, event_meta, target_sets):
    index = defaultdict(list)
    for model in models:
        for event_id, meta in event_meta.items():
            for stage in STAGES:
                for object_id in target_sets.get((model, event_id, stage), set()):
                    index[(model, stage, object_id)].append({
                        "event_id": event_id,
                        "detected_time": meta["detected_time"],
                        "primary_time": meta["primary_time"],
                        "window_start": meta["detected_time"] - pd.Timedelta(hours=6),
                    })
    return index


def _mapped_count(row):
    value = pd.to_numeric(row.get("mapped_objects", 0), errors="coerce")
    return 0 if pd.isna(value) else int(value)


def _raw_value(row, metric, k):
    column = metric + "_top" + str(k)
    if row is None or column not in row:
        return None
    try:
        return _truth(row[column], "event_metrics." + column)
    except ValueError:
        return None


def _event_metric_rows(models, event_info, audits, processor, complete, reasons):
    event_metrics = audits["all_board_metrics"]
    formal_ids = audits["formal_ids"]
    target_sets = audits["target_sets"]
    rows = []
    sorted_events = sorted(formal_ids, key=lambda event_id: (
        event_info.get(event_id, {}).get("detected_time", pd.Timestamp.max), event_id))
    for model in models:
        for event_id in sorted_events:
            info = event_info.get(event_id, {})
            stage_sources = {}
            for stage in STAGES:
                part = event_metrics[(event_metrics.event_id.astype(str) == event_id) &
                                     (event_metrics.model_name == model) &
                                     (event_metrics.stage == stage)]
                if len(part) == 1:
                    stage_sources[stage] = part.iloc[0].to_dict()
                else:
                    stage_sources[stage] = None
                    _add_reason(reasons, "formal_event_metric_missing_for_requested_model")
            for k in TOP_K:
                for policy in POLICIES:
                    stage_values = {}
                    for stage in STAGES:
                        source = stage_sources[stage]
                        mapped = _mapped_count(source) if source else 0
                        objects = target_sets.get((model, event_id, stage), set())
                        mapping_ok = bool(mapped > 0 and mapped == len(objects))
                        metric_key = (event_id, model, stage, k, policy)
                        state = processor.event_matches.get(metric_key, {})
                        confirmed = set(state.get("confirmed", set()))
                        active = set(state.get("active", set()))
                        confirmed60 = set(state.get("confirmed_60m", set()))
                        confirmed120 = set(state.get("confirmed_120m", set()))
                        stage_values[stage] = {
                            "source": source, "mapped": mapped, "objects": objects,
                            "mapping_ok": mapping_ok, "confirmed": confirmed,
                            "active": active, "confirmed60": confirmed60,
                            "confirmed120": confirmed120, "earliest": state.get("earliest"),
                        }
                        rows.append(_one_event_metric_row(
                            event_id, model, stage, k, policy, info, source, mapped, objects,
                            mapping_ok, confirmed, active, confirmed60, confirmed120,
                            state.get("earliest"), complete, reasons))
                    mapped_total = sum(stage_values[stage]["mapped"] for stage in STAGES)
                    objects_total = set().union(*(stage_values[stage]["objects"] for stage in STAGES))
                    mapping_ok = bool(mapped_total > 0 and mapped_total == len(objects_total))
                    confirmed = set().union(*(stage_values[stage]["confirmed"] for stage in STAGES))
                    active = set().union(*(stage_values[stage]["active"] for stage in STAGES))
                    confirmed60 = set().union(*(stage_values[stage]["confirmed60"] for stage in STAGES))
                    confirmed120 = set().union(*(stage_values[stage]["confirmed120"] for stage in STAGES))
                    earliest_times = [stage_values[stage]["earliest"] for stage in STAGES
                                      if stage_values[stage]["earliest"] is not None]
                    earliest = min(earliest_times) if earliest_times else None
                    source_rows = [stage_values[stage]["source"] for stage in STAGES]
                    rows.append(_one_event_metric_row(
                        event_id, model, "either", k, policy, info, source_rows,
                        mapped_total, objects_total, mapping_ok, confirmed, active,
                        confirmed60, confirmed120, earliest, complete, reasons))
    return pd.DataFrame.from_records(rows)


def _one_event_metric_row(event_id, model, stage, k, policy, info, source, mapped,
                          objects, mapping_ok, confirmed, active, confirmed60,
                          confirmed120, earliest, complete, reasons):
    detected = info.get("detected_time")
    primary = info.get("primary_time")
    if stage == "either":
        source_rows = [item for item in source if item is not None]
        source_status = ";".join(f"{row['stage']}={row.get('evaluation_status', '')}"
                                  for row in source_rows)
        raw_any_values = [_raw_value(row, "any_hit", k) for row in source_rows]
        raw_all_values = [_raw_value(row, "all_mapped_hit", k) for row in source_rows]
        raw_any = any(value is True for value in raw_any_values) if source_rows else None
        mapped_stages = [index for index, row in enumerate(source_rows)
                         if _mapped_count(row) > 0]
        raw_all = (bool(mapped_stages) and all(raw_all_values[index] is True
                                               for index in mapped_stages))
        if not source_rows:
            raw_all = None
        source_evaluation_status = source_status
        source_validation = all(_truth(row.get("validation_complete_parsed", False))
                                for row in source_rows) if source_rows else None
        source_event_best_rank = min((_number(row.get("event_best_rank")) for row in source_rows
                                      if _number(row.get("event_best_rank")) is not None), default=None)
        source_event_worst_rank = max((_number(row.get("event_worst_rank")) for row in source_rows
                                       if _number(row.get("event_worst_rank")) is not None), default=None)
        reference_no = source_rows[0].get("reference_no", "") if source_rows else ""
        ledger_status = ";".join(sorted({str(row.get("ledger_status", "")) for row in source_rows}))
        fault_cluster_id = ";".join(sorted({str(row.get("fault_cluster_id", "")) for row in source_rows}))
    else:
        row = source
        raw_any = _raw_value(row, "any_hit", k) if row else None
        raw_all = _raw_value(row, "all_mapped_hit", k) if row else None
        source_evaluation_status = row.get("evaluation_status", "") if row else ""
        source_validation = row.get("validation_complete_parsed") if row else None
        source_event_best_rank = _number(row.get("event_best_rank")) if row else None
        source_event_worst_rank = _number(row.get("event_worst_rank")) if row else None
        reference_no = row.get("reference_no", "") if row else ""
        ledger_status = row.get("ledger_status", "") if row else ""
        fault_cluster_id = row.get("fault_cluster_id", "") if row else ""
    result = {
        "event_id": event_id, "reference_no": reference_no,
        "model_name": model, "board": "all_objects", "scope": "all_objects",
        "stage": stage, "K": k, "policy": policy,
        "detected_time": detected, "event_strictprimary_time": primary,
        "confirmation_window_start": detected - pd.Timedelta(hours=6) if detected is not None else None,
        "source_evaluation_status": source_evaluation_status,
        "source_mapped_objects": mapped,
        "source_event_best_rank": source_event_best_rank,
        "source_event_worst_rank": source_event_worst_rank,
        "source_validation_complete": source_validation,
        "source_ledger_status": ledger_status,
        "source_fault_cluster_id": fault_cluster_id,
        "formal84_source_event": True,
        "target_count_from_trajectories": len(objects),
        "mapping_available": bool(len(objects) > 0 and mapping_ok),
        "mapping_count_consistent": bool(mapping_ok) if mapped > 0 else False,
        "raw_nearest_any_hit": raw_any,
        "raw_nearest_all_mapped_hit": raw_all,
        "confirmed_target_count_in_OM_6h_window": len(confirmed) if mapping_ok else None,
        "actual_confirmation_any_hit": bool(confirmed) if mapping_ok else None,
        "actual_confirmation_all_mapped_hit": bool(len(objects) > 0 and len(confirmed) == len(objects)) if mapping_ok else None,
        "confirmed_active_target_count_in_window": len(active) if mapping_ok else None,
        "confirmed_active_any_in_window": bool(active) if mapping_ok else None,
        "confirmed_active_all_mapped_in_window": bool(len(objects) > 0 and len(active) == len(objects)) if mapping_ok else None,
        "confirmed_target_count_at_least_60m": len(confirmed60) if mapping_ok else None,
        "actual_confirmation_any_at_least_60m": bool(confirmed60) if mapping_ok else None,
        "actual_confirmation_all_mapped_at_least_60m": bool(len(objects) > 0 and len(confirmed60) == len(objects)) if mapping_ok else None,
        "confirmed_target_count_at_least_120m": len(confirmed120) if mapping_ok else None,
        "actual_confirmation_any_at_least_120m": bool(confirmed120) if mapping_ok else None,
        "actual_confirmation_all_mapped_at_least_120m": bool(len(objects) > 0 and len(confirmed120) == len(objects)) if mapping_ok else None,
        "earliest_actual_confirmation_time": earliest if mapping_ok else None,
        "earliest_actual_confirmation_lead_minutes": ((detected - earliest).total_seconds() / 60)
            if mapping_ok and detected is not None and earliest is not None else None,
        "actual_metrics_suppressed": not complete,
        "replay_complete": complete,
    }
    if not complete or not mapping_ok:
        for column in (
            "confirmed_target_count_in_OM_6h_window", "actual_confirmation_any_hit",
            "actual_confirmation_all_mapped_hit", "confirmed_active_target_count_in_window",
            "confirmed_active_any_in_window", "confirmed_active_all_mapped_in_window",
            "confirmed_target_count_at_least_60m", "actual_confirmation_any_at_least_60m",
            "actual_confirmation_all_mapped_at_least_60m", "confirmed_target_count_at_least_120m",
            "actual_confirmation_any_at_least_120m", "actual_confirmation_all_mapped_at_least_120m",
            "earliest_actual_confirmation_time", "earliest_actual_confirmation_lead_minutes"):
            result[column] = None
    return result


def _number(value):
    number = pd.to_numeric(value, errors="coerce")
    return None if pd.isna(number) else float(number)


def _summary_table(event_frame, processor, models, complete, source_event_count):
    summaries = []
    for model in models:
        for stage in (*STAGES, "either"):
            for k in TOP_K:
                for policy in POLICIES:
                    part = event_frame[(event_frame.model_name == model) &
                                       (event_frame.stage == stage) &
                                       (event_frame.K == k) &
                                       (event_frame.policy == policy)]
                    mapped = part[part.mapping_available]
                    episodes = 0
                    confirmed_episodes = 0
                    if stage != "either":
                        counts = processor.episode_counts.get((model, stage, k), {})
                        episodes = counts.get("episodes", 0)
                        confirmed_episodes = counts.get(policy + "_confirmations", 0)
                    else:
                        for layer in STAGES:
                            counts = processor.episode_counts.get((model, layer, k), {})
                            episodes += counts.get("episodes", 0)
                            confirmed_episodes += counts.get(policy + "_confirmations", 0)
                    raw_any = int(part.raw_nearest_any_hit.fillna(False).astype(bool).sum())
                    raw_all = int(part.raw_nearest_all_mapped_hit.fillna(False).astype(bool).sum())
                    actual_any = (int(part.actual_confirmation_any_hit.fillna(False).astype(bool).sum())
                                  if complete else None)
                    actual_all = (int(part.actual_confirmation_all_mapped_hit.fillna(False).astype(bool).sum())
                                  if complete else None)
                    active_any = (int(part.confirmed_active_any_in_window.fillna(False).astype(bool).sum())
                                  if complete else None)
                    hit60 = (int(part.actual_confirmation_any_at_least_60m.fillna(False).astype(bool).sum())
                             if complete else None)
                    hit120 = (int(part.actual_confirmation_any_at_least_120m.fillna(False).astype(bool).sum())
                              if complete else None)
                    leads = pd.to_numeric(part.earliest_actual_confirmation_lead_minutes, errors="coerce").dropna()
                    if not complete:
                        leads = pd.Series(dtype=float)
                    source_mapped_count = int((pd.to_numeric(part.source_mapped_objects, errors="coerce") > 0).sum())
                    summaries.append({
                        "model_name": model, "stage": stage, "K": k, "policy": policy,
                        "formal84_source_events": source_event_count,
                        "raw_nearest_any_hit_events": raw_any,
                        "raw_nearest_any_hit_rate_formal84": raw_any / source_event_count if complete and source_event_count else None,
                        "raw_nearest_all_mapped_hit_events": raw_all,
                        "raw_nearest_all_mapped_denominator_mapped_stage_events": source_mapped_count,
                        "raw_nearest_all_mapped_rate_mapped_stage_events": raw_all / source_mapped_count if complete and source_mapped_count else None,
                        "mapped_events_available_for_policy": int(len(mapped)),
                        "actual_confirmation_any_hit_events": actual_any,
                        "actual_confirmation_rate_formal84": actual_any / source_event_count if actual_any is not None and source_event_count else None,
                        "actual_confirmation_all_mapped_hit_events": actual_all,
                        "actual_confirmation_all_mapped_rate_mapped_events": actual_all / len(mapped) if actual_all is not None and len(mapped) else None,
                        "confirmed_active_in_window_events": active_any,
                        "actual_confirmation_any_at_least_60m_events": hit60,
                        "actual_confirmation_any_at_least_120m_events": hit120,
                        "mean_earliest_actual_confirmation_lead_minutes": float(leads.mean()) if len(leads) else None,
                        "episodes": episodes, "confirmed_episodes": confirmed_episodes,
                        "replay_complete": complete,
                        "policy_coverage_suppressed": not complete,
                    })
    return pd.DataFrame.from_records(summaries)


def _paired_changes(event_frame, models, complete):
    records = []

    def make_record(comparison_type, row, model_a, model_b, policy_a, policy_b,
                    suffix_a="_a", suffix_b="_b"):
        return {
            "comparison_type": comparison_type,
            "event_id": row.get("event_id"),
            "stage": row.get("stage"),
            "K": row.get("K"),
            "policy": policy_a if comparison_type == "model" else "single_vs_two_consecutive",
            "policy_a": policy_a,
            "policy_b": policy_b,
            "model_a": model_a,
            "model_b": model_b,
            "formal84_source_event": True,
            "raw_nearest_any_hit_a": row.get("raw_nearest_any_hit" + suffix_a),
            "raw_nearest_any_hit_b": row.get("raw_nearest_any_hit" + suffix_b),
            "raw_nearest_any_hit_change_a_minus_b": _bool_delta(
                row.get("raw_nearest_any_hit" + suffix_a),
                row.get("raw_nearest_any_hit" + suffix_b)),
            "raw_nearest_all_mapped_hit_a": row.get("raw_nearest_all_mapped_hit" + suffix_a),
            "raw_nearest_all_mapped_hit_b": row.get("raw_nearest_all_mapped_hit" + suffix_b),
            "raw_nearest_all_mapped_hit_change_a_minus_b": _bool_delta(
                row.get("raw_nearest_all_mapped_hit" + suffix_a),
                row.get("raw_nearest_all_mapped_hit" + suffix_b)),
            "actual_confirmation_any_hit_a": row.get("actual_confirmation_any_hit" + suffix_a) if complete else None,
            "actual_confirmation_any_hit_b": row.get("actual_confirmation_any_hit" + suffix_b) if complete else None,
            "actual_confirmation_any_hit_change_a_minus_b": _bool_delta(
                row.get("actual_confirmation_any_hit" + suffix_a),
                row.get("actual_confirmation_any_hit" + suffix_b)) if complete else None,
            "confirmed_active_in_window_a": row.get("confirmed_active_any_in_window" + suffix_a) if complete else None,
            "confirmed_active_in_window_b": row.get("confirmed_active_any_in_window" + suffix_b) if complete else None,
            "confirmed_active_change_a_minus_b": _bool_delta(
                row.get("confirmed_active_any_in_window" + suffix_a),
                row.get("confirmed_active_any_in_window" + suffix_b)) if complete else None,
            "actual_confirmation_at_least_60m_a": row.get("actual_confirmation_any_at_least_60m" + suffix_a) if complete else None,
            "actual_confirmation_at_least_60m_b": row.get("actual_confirmation_any_at_least_60m" + suffix_b) if complete else None,
            "actual_confirmation_at_least_120m_a": row.get("actual_confirmation_any_at_least_120m" + suffix_a) if complete else None,
            "actual_confirmation_at_least_120m_b": row.get("actual_confirmation_any_at_least_120m" + suffix_b) if complete else None,
            "replay_complete": complete,
        }

    for model_a, model_b in combinations(models, 2):
        left = event_frame[event_frame.model_name == model_a]
        right = event_frame[event_frame.model_name == model_b]
        join_cols = ["event_id", "stage", "K", "policy"]
        merged = left.merge(right, on=join_cols, suffixes=("_a", "_b"), how="outer",
                            validate="one_to_one")
        for row in merged.to_dict("records"):
            records.append(make_record("model", row, model_a, model_b,
                                       row.get("policy"), row.get("policy")))

    event_keys = ["event_id", "stage", "K"]
    for model in models:
        model_rows = event_frame[event_frame.model_name == model]
        left = model_rows[model_rows.policy == "single"]
        right = model_rows[model_rows.policy == "two_consecutive"]
        merged = left.merge(right, on=event_keys, suffixes=("_single", "_two"), how="outer",
                            validate="one_to_one")
        for row in merged.to_dict("records"):
            records.append(make_record("policy", row, model, model,
                                       "single", "two_consecutive",
                                       "_single", "_two"))
    return pd.DataFrame.from_records(records)


def _bool_delta(value_a, value_b):
    if value_a is None or value_b is None or pd.isna(value_a) or pd.isna(value_b):
        return None
    return int(bool(value_a)) - int(bool(value_b))


def _daily_table(processor, complete):
    rows = []
    for (day, model, stage, k, policy), record in sorted(processor.daily.items()):
        rows.append({
            "day": day, "model_name": model, "stage": stage, "K": k,
            "policy": policy,
            "confirmations": record["confirmations"],
            "distinct_confirmed_objects": len(record["confirmed_episode_objects"]),
            "confirmed_active_episodes": record["active_episode_count"],
            "confirmed_active_objects": len(record["active_objects"]),
            "replay_complete": complete,
            "definition": "confirmations count newly confirmed episodes on this date; distinct_confirmed_objects deduplicates those confirmations by object; confirmed_active_objects counts distinct objects with a confirmed episode present in at least one scored slot on this date",
        })
    columns = ["day", "model_name", "stage", "K", "policy", "confirmations",
               "distinct_confirmed_objects", "confirmed_active_episodes",
               "confirmed_active_objects", "replay_complete", "definition"]
    return pd.DataFrame.from_records(rows, columns=columns)


def _write_plain_csv(path, frame):
    path = Path(path)
    frame.to_csv(path.with_name(path.name + ".pending"), index=False)
    path.with_name(path.name + ".pending").replace(path)


def run_policy(source_run, output, month="202608",
               models=("selected_preaug", "same_samples_c_0p001"), token="refit") -> Path:
    """Evaluate single and two-consecutive confirmation on a frozen replay.

    `source_run` is a SourceFiles-compatible run directory or ZIP. `output`
    must be outside the read-only source tree. A complete replay is required
    before actual confirmation coverage rates are emitted.
    """
    source_run = Path(source_run).resolve()
    output = support.protect_output(source_run, output)
    models = tuple(str(value) for value in models)
    _require(models and len(set(models)) == len(models), "models must be unique and non-empty")
    reasons = []
    with support.SourceFiles(source_run) as files:
        pointer_name, pointer, replay_dir = _resolve_replay(files, month, token)
        rankings_name = _ranking_member(files, replay_dir)
        contract_name = replay_dir + "/score_contract.json"
        audit_name = replay_dir + "/score_audit.json"
        window_name = replay_dir + "/window_audit.csv"
        event_name = replay_dir + "/event_metrics.csv"
        trajectory_name = replay_dir + "/target_trajectories.csv.gz"
        for name in (contract_name, audit_name, window_name, event_name, trajectory_name):
            _require(files.exists(name), "Required replay member not found: " + name)
        contract = files.read_json(contract_name)
        score_audit = files.read_json(audit_name)
        _verify_score_binding(pointer,contract,score_audit)
        window = _read_small_csv(files, window_name)
        event_metrics = _read_small_csv(files, event_name)
        trajectories = _read_small_csv(files, trajectory_name)
        audits = _prepare_audits(month, contract, score_audit, window, event_metrics,
                                 trajectories, models, reasons)
        input_hashes = _hash_inputs(files, (pointer_name, contract_name, audit_name,
                                            rankings_name, window_name, event_name,
                                            trajectory_name))
        input_contract = {
            "schema": "splitter_alert_policy_v1",
            "month": str(month), "token": str(token),
            "replay_signature": score_audit.get("signature", ""),
            "score_contract_sha256": support.value_digest(contract),
            "input_sha256_uncompressed_members": input_hashes,
            "replay_relative_directory": replay_dir,
            "rankings_member": rankings_name.rsplit("/", 1)[-1],
            "models": list(models), "board": "all_objects",
            "stages": list(STAGES), "K": list(TOP_K), "policies": list(POLICIES),
            "episode_rule": "same model/stage/object/K in adjacent scored 15-minute slots; an absent or incomplete scored group breaks continuity",
            "single_rule": "confirm on the first point of an episode",
            "two_consecutive_rule": "confirm on the second point only; at most one confirmation per episode",
            "event_window_rule": "OM minus 6 hours <= confirmation < OM and confirmation <= the event strictprimary decision time",
            "board_limit": "Top-50 rows cannot establish rank beyond 50",
        }
        lock_context = support.writer_lock(output)
        lock_context.__enter__()
        try:
            support.freeze_output(output, input_contract)
            event_info = {}
            for event_id, (detected, primary) in audits["primary_times"].items():
                event_info[event_id] = {"detected_time": detected, "primary_time": primary}
            target_index = _make_target_index(models, event_info, audits["target_sets"])
            _, _, anchors = _month_anchors(month)
            stats = {"ranking_rows": 0, "ranking_group_slots": 0,
                     "incomplete_or_missing_groups": 0, "observed_anchors": set(),
                     "next_anchor_index": 0}
            with _AtomicGzipCSV(output / "policy_confirmations.csv.gz", EPISODE_COLUMNS) as writer:
                processor = _EpisodeProcessor(models, anchors[0], anchors[-1] + pd.Timedelta(minutes=15),
                                              writer, target_index, partial_replay=False)
                _stream_rankings(files, rankings_name, contract, anchors, processor,
                                 reasons, stats)
                processor.partial_replay = bool(reasons)
                # If the run has become partial, existing buffered episode rows
                # carry a false partial flag; those rows were written during
                # finalization only, after this assignment below.
                processor.finish()
            # The source audit itself may declare partial even when every visible
            # ranking group is present; repair the row flag for a consistent file.
            complete = not reasons
            event_frame = _event_metric_rows(models, event_info, audits, processor,
                                             complete, reasons)
            # Mapping inconsistencies discovered during event-row assembly also
            # suppress formal coverage. Rebuild the completion flags accordingly.
            complete = not reasons
            if not complete and not event_frame.empty:
                event_frame["actual_metrics_suppressed"] = True
                event_frame["replay_complete"] = False
                actual_columns = [column for column in event_frame.columns
                                  if (column.startswith("actual_") and column != "actual_metrics_suppressed") or
                                  column.startswith("confirmed_") or
                                  column.startswith("earliest_actual_")]
                event_frame.loc[:, actual_columns] = None
            else:
                event_frame["actual_metrics_suppressed"] = False
                event_frame["replay_complete"] = True
            # The gzipped episode rows are deterministic but may have been
            # finalized before all input audit checks were known. Ensure the
            # completeness bit reflects the final audit state.
            if not complete:
                _rewrite_episode_partial_flag(output / "policy_confirmations.csv.gz", True)
            summary = _summary_table(event_frame, processor, models, complete,
                                     audits["formal_event_count"])
            paired = _paired_changes(event_frame, models, complete)
            daily = _daily_table(processor, complete)
            _write_plain_csv(output / "daily_policy_workload.csv", daily)
            _write_plain_csv(output / "policy_event_metrics.csv", event_frame)
            _write_plain_csv(output / "policy_summary.csv", summary)
            _write_plain_csv(output / "paired_policy_event_changes.csv", paired)
            expected_slots = len(anchors) * len(audits["expected_groups"])
            audit_result = {
                "schema": "splitter_alert_policy_audit_v1",
                "month": str(month), "token": str(token),
                "replay_signature": score_audit.get("signature", ""),
                "formal_source_event_count": audits["formal_event_count"],
                "source_event_ids_present": len(audits["formal_ids"]),
                "replay_complete": complete,
                "policy_coverage_suppressed": not complete,
                "partial_reasons": sorted(set(reasons)),
                "expected_scoring_anchors": len(anchors),
                "observed_scoring_anchors": len(stats["observed_anchors"]),
                "window_audit_rows": len(window),
                "window_audit_ready_committed_rows": audits["window_ready_count"],
                "ranking_rows_streamed": stats["ranking_rows"],
                "expected_model_stage_anchor_slots": expected_slots,
                "complete_ranking_group_slots": stats["ranking_group_slots"] - stats["incomplete_or_missing_groups"],
                "ranking_groups_missing_or_incomplete": stats["incomplete_or_missing_groups"],
                "requested_models": list(models), "board": "all_objects",
                "episode_count_by_model_stage_K": {
                    "|".join(map(str, key)): value for key, value in sorted(processor.episode_counts.items())},
                "event_policy_window": "[detected_time - 6 hours, detected_time), confirmation_time <= event strictprimary decision_time",
                "confirmed_active_in_window_definition": "A mapped target has an episode confirmation at or before the event strictprimary time and at least one same-episode scored slot in the 6-hour window; this is reported separately from a new confirmation inside the window.",
                "daily_workload_definitions": {
                    "confirmations": "newly confirmed episodes whose confirmation_time falls on the date",
                    "distinct_confirmed_objects": "distinct object_id values among those newly confirmed episodes on the date",
                    "confirmed_active_objects": "distinct objects with a confirmed episode present in at least one scored slot on the date",
                },
                "censoring": {
                    "left": "episode starts at month boundary or after an unknown/missing scoring slot",
                    "right": "episode ends at a missing/incomplete scoring slot or the month boundary",
                },
                "raw_vs_policy_metrics": "raw_nearest_* fields are copied/combined from frozen event_metrics; actual_confirmation_* use causal episode confirmation time and target object identity. They are distinct measures.",
                "top50_limit": "Ranks after 50 are unknown and are never inferred.",
                "input_sha256_uncompressed_members": input_hashes,
                "input_contract_sha256": support.value_digest(input_contract),
            }
            support.atomic_json(output / "policy_audit.json", audit_result)
            print(f"[policy summary] complete={complete} anchors={len(stats['observed_anchors'])}/{len(anchors)} source_events={audits['formal_event_count']}",flush=True)
            return output
        finally:
            lock_context.__exit__(None, None, None)


def _rewrite_episode_partial_flag(path, partial):
    """Rewrite only the metadata flag after the final audit status is known."""
    path = Path(path)
    temporary = path.with_name(path.name + ".rewrite")
    with gzip.open(path, "rt", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        columns = reader.fieldnames
        with _AtomicGzipCSV(temporary, columns) as writer:
            for row in reader:
                row["partial_replay"] = "true" if partial else "false"
                writer.writerow(row)
    temporary.replace(path)

