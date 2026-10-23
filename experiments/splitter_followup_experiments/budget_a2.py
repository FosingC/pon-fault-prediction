"""Causal daily-budget evaluation for frozen month-long Top-50 replays.

Each model, layer, K, policy and budget value is an independent replay cell.
Daily capacity is B per layer, so a two-layer model has a nominal 2B daily
capacity. Candidates are considered only at their causal confirmation time;
suppressed candidates are never queued for a later slot.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import math
from collections import defaultdict
from pathlib import Path

import pandas as pd

try:
    from . import followup_common as common
except ImportError:  # Running this file directly from its folder.
    import followup_common as common

try:
    from splitter_next_experiments import alert_policy as base_policy
except ModuleNotFoundError:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from splitter_next_experiments import alert_policy as base_policy


STAGES = ("S2", "S3")
DEFAULT_MODELS = ("selected_preaug", "s3_mlp_preaug")
DEFAULT_BUDGETS = (20, 50, 100, 200)
DEFAULT_COOLDOWNS = (0, 60, 120)
DEFAULT_TOP_K = (10, 20, 50)
CHUNK_SIZE = 100_000

DECISION_COLUMNS = (
    "candidate_id", "decision_time", "model_name", "board", "stage", "K",
    "policy", "cooldown_minutes", "daily_budget_per_layer",
    "two_layer_daily_capacity", "object_id", "rank", "episode_first_time",
    "episode_points", "decision_status", "suppression_reason",
    "daily_sent_before", "daily_sent_after", "replay_signature",
)
SENT_COLUMNS = DECISION_COLUMNS + ("sent_time",)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _stable_id(*parts):
    return "a2_" + hashlib.sha256("\0".join(map(str, parts)).encode("utf-8")).hexdigest()[:24]


def _verify_score_binding(pointer, contract, score_audit):
    """Bind this run to an explicitly supported score-contract version."""
    schema = contract.get("schema")
    _require(schema in ("splitter_validation_streaming_v1", "splitter_next_score_v1",
                        "splitter_followup_score_v1"),
             "Unsupported score_contract schema: " + str(schema))
    if schema == "splitter_validation_streaming_v1":
        expected = common.value_digest(contract)
    else:
        expected = contract.get("signature")
    _require(bool(expected) and score_audit.get("signature") == expected and
             pointer.get("signature") == expected,
             "Replay pointer, score contract and score audit signatures do not match")
    _require(bool(contract.get("model_hashes")) and
             contract.get("model_hashes") == score_audit.get("model_hashes"),
             "Score contract and score audit refer to different model weights")


def _validate_configuration(values, name, minimum=1, maximum=None):
    parsed = []
    for value in values:
        try:
            number = int(value)
        except (TypeError, ValueError) as error:
            raise ValueError(name + " must contain integers") from error
        _require(number == value or str(number) == str(value), name + " must contain integers")
        _require(number >= minimum and (maximum is None or number <= maximum),
                 name + " values are out of range")
        parsed.append(number)
    _require(bool(parsed) and len(set(parsed)) == len(parsed), name + " must be non-empty and unique")
    return tuple(parsed)


def _validate_budgets(values):
    parsed = []
    for value in values:
        if value is None or str(value).strip().lower() == "unlimited":
            parsed.append("unlimited")
            continue
        try:
            number = int(value)
        except (TypeError, ValueError) as error:
            raise ValueError("budgets must contain positive integers or 'unlimited'") from error
        _require(number == value or str(number) == str(value),
                 "budgets must contain positive integers or 'unlimited'")
        _require(number > 0, "budgets must be positive")
        parsed.append(number)
    _require(bool(parsed) and len(set(parsed)) == len(parsed),
             "budgets must be non-empty and unique")
    return tuple(parsed)


def _two_layer_capacity(budget):
    return "unlimited" if budget == "unlimited" else 2 * int(budget)


def _read_csv(files, name):
    _require(files.exists(name), "Required replay member not found: " + name)
    return files.read_csv(name, dtype=str, keep_default_na=False, low_memory=False)


def _validate_calendar(month, score_audit, calendar, formal_audits, contract, models, reasons):
    required = {"event_id", "reference_no", "detected_time", "decision_time", "model_name",
                "board", "scope", "stage", "mapped_objects", "validation_complete",
                "all_source_event", "any_hit_top10", "any_hit_top20", "any_hit_top50",
                "all_mapped_hit_top10", "all_mapped_hit_top20", "all_mapped_hit_top50"}
    _require(required.issubset(calendar.columns), "calendar_event_metrics schema is incomplete")
    if calendar.duplicated(["event_id", "model_name", "board", "stage"]).any():
        raise ValueError("Duplicate calendar_event_metrics event/model/board/stage row")
    for column in ("validation_complete", "all_source_event", "primary_anchor_committed"):
        if column not in calendar:
            continue
        values = []
        for value in calendar[column]:
            try:
                values.append(base_policy._truth(value, "calendar_event_metrics." + column))
            except ValueError:
                values.append(False)
                base_policy._add_reason(reasons, "calendar_event_metrics_invalid_" + column)
        calendar[column + "_parsed"] = values
        if column == "validation_complete" and not all(values):
            base_policy._add_reason(reasons, "calendar_event_metrics_validation_incomplete")
        if column == "all_source_event" and not all(values):
            base_policy._add_reason(reasons, "calendar_event_not_from_full_source")
        if column == "primary_anchor_committed" and not all(values):
            base_policy._add_reason(reasons, "calendar_event_primary_anchor_not_committed")
    ids = set(calendar.event_id.astype(str))
    formal_ids = formal_audits["formal_ids"]
    expected_count = int(score_audit.get("calendar_source_events", -1))
    if expected_count >= 0 and len(ids) != expected_count:
        base_policy._add_reason(reasons, "calendar_source_event_count_mismatch")
    if not formal_ids.issubset(ids):
        base_policy._add_reason(reasons, "formal_source_events_missing_from_calendar")
    if not base_policy._audit_bool(score_audit, "calendar_primary_complete", reasons):
        pass

    start, end, anchors = base_policy._month_anchors(month)
    all_board = calendar[calendar.board.eq("all_objects")].copy()
    expected_groups = {(str(model), str(stage))
                      for model, stages in contract.get("model_stages", {}).items()
                      for stage in stages}
    expected_rows = len(ids) * len(expected_groups)
    if len(all_board) != expected_rows:
        base_policy._add_reason(reasons, "calendar_all_objects_event_rows_incomplete")
    meta = {}
    for event_id, part in all_board.groupby("event_id", sort=False):
        detected = {_base_timestamp(item, "calendar event detected_time") for item in part.detected_time}
        decisions = {_base_timestamp(item, "calendar event decision_time") for item in part.decision_time}
        if len(detected) != 1 or len(decisions) != 1:
            base_policy._add_reason(reasons, "calendar_event_metadata_inconsistent")
            continue
        detected_time, primary_time = next(iter(detected)), next(iter(decisions))
        if not primary_time < detected_time:
            base_policy._add_reason(reasons, "calendar_event_primary_not_strictly_before_OM")
        if primary_time not in set(anchors):
            base_policy._add_reason(reasons, "calendar_event_primary_outside_scoring_month")
        meta[str(event_id)] = {"detected_time": detected_time,
                               "primary_time": primary_time,
                               "window_start": detected_time - pd.Timedelta(hours=6)}
    return {"ids": ids, "all_board": all_board, "event_meta": meta,
            "source_event_count": len(ids), "formal_ids": formal_ids,
            "start": start, "end": end, "anchors": anchors}


def _base_timestamp(value, label):
    return base_policy._timestamp(value, label)


def _target_sets_for_calendar(calendar_audits, trajectories, models, reasons):
    ids = calendar_audits["ids"]
    top = trajectories[(trajectories.board == "all_objects") &
                       trajectories.model_name.isin(models) &
                       trajectories.event_id.isin(ids)].copy()
    targets = {}
    for key, part in top.groupby(["model_name", "event_id", "stage"], sort=False):
        model, event_id, stage = map(str, key)
        targets[(model, event_id, stage)] = set(part.object_id.astype(str))
        if stage not in STAGES:
            base_policy._add_reason(reasons, "calendar_target_trajectory_unsupported_stage")
    source = calendar_audits["all_board"]
    for model in models:
        for event_id in ids:
            for stage in STAGES:
                metric = source[(source.model_name == model) &
                                (source.event_id.astype(str) == str(event_id)) &
                                (source.stage == stage)]
                if len(metric) != 1:
                    base_policy._add_reason(reasons, "calendar_event_metric_missing_for_requested_model")
                    continue
                expected = pd.to_numeric(metric.iloc[0].mapped_objects, errors="coerce")
                actual = targets.get((model, str(event_id), stage), set())
                if pd.isna(expected) or int(expected) != len(actual):
                    base_policy._add_reason(reasons, "calendar_target_mapping_count_mismatch")
    for event_id in ids:
        for stage in STAGES:
            values = [targets.get((model, str(event_id), stage), set()) for model in models]
            if values and any(value != values[0] for value in values[1:]):
                base_policy._add_reason(reasons, "calendar_target_identity_differs_between_models")
    return targets


class _AtomicGzipCSV:
    """Publish a deterministic gzip CSV only after the stream closes cleanly."""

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
        self.writer.writerow({column: _csv_value(row.get(column, "")) for column in self.columns})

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
    if isinstance(value, (bool,)):
        return "true" if value else "false"
    if isinstance(value, (pd.Timestamp,)):
        return value.strftime("%Y-%m-%d %H:%M:%S")
    if isinstance(value, float) and not math.isfinite(value):
        return ""
    return value


def _strategy_definitions(cooldowns):
    result = [{"policy": "single", "cooldown_minutes": 0,
               "confirmation_rule": "first point of each contiguous Top-K episode"},
              {"policy": "two_consecutive", "cooldown_minutes": 0,
               "confirmation_rule": "second adjacent scored point only"}]
    for minutes in cooldowns:
        if minutes == 0:
            continue  # The single policy is the zero-cooldown baseline.
        result.append({"policy": f"single_cooldown_{minutes}m",
                       "cooldown_minutes": minutes,
                       "confirmation_rule": "first point of each contiguous Top-K episode"})
    return result


def _config_key(model, stage, k, strategy, budget):
    return (model, stage, int(k), strategy["policy"],
            int(strategy["cooldown_minutes"]),
            budget if budget == "unlimited" else int(budget))


class _CausalBudgetReplay:
    def __init__(self, models, stage_pairs, top_ks, budgets, strategies,
                 event_meta, targets, signature, decision_writer, sent_writer):
        self.models = tuple(models)
        self.stage_pairs = tuple(stage_pairs)
        self.top_ks = tuple(top_ks)
        self.budgets = tuple(budgets)
        self.strategies = tuple(strategies)
        self.event_meta = event_meta
        self.targets = targets
        self.signature = signature
        self.decision_writer = decision_writer
        self.sent_writer = sent_writer
        self.groups = [(model, stage, k) for model, stage in self.stage_pairs
                       for k in self.top_ks]
        self.active = {group: {} for group in self.groups}
        self.configurations = []
        self.state = {}
        self.targets_by_object = defaultdict(list)
        for (model, event_id, stage), objects in targets.items():
            meta = event_meta.get(str(event_id))
            if not meta:
                continue
            for object_id in objects:
                self.targets_by_object[(model, stage, object_id)].append((str(event_id), meta))
        for model, stage in self.stage_pairs:
            for k in self.top_ks:
                for strategy in self.strategies:
                    for budget in self.budgets:
                        key = _config_key(model, stage, k, strategy, budget)
                        self.configurations.append(key)
                        self.state[key] = {
                            "last_sent": {}, "sent_episode_first": {},
                            "daily": defaultdict(lambda: {"candidate_confirmations": 0,
                                                           "sent_alerts": 0,
                                                           "sent_objects": set(),
                                                           "budget_suppressed": 0,
                                                           "cooldown_suppressed": 0,
                                                           "sent_before_or_after": 0}),
                            "events": defaultdict(lambda: {"sent": set(), "sent_times": {},
                                                           "active": set()}),
                            "monthly_sent_objects": set(),
                            "totals": defaultdict(int),
                        }

    def process_slot(self, anchor, ranked_groups):
        anchor = pd.Timestamp(anchor)
        first_candidates = defaultdict(list)
        second_candidates = defaultdict(list)
        for model, stage in self.stage_pairs:
            rank_map = ranked_groups.get((model, stage))
            for k in self.top_ks:
                group = (model, stage, k)
                previous = self.active[group]
                if rank_map is None:
                    self._close_episodes(group, previous)
                    self.active[group] = {}
                    continue
                current = {object_id: rank for object_id, rank in rank_map.items() if rank <= k}
                next_active = {}
                for object_id, rank in current.items():
                    old = previous.get(object_id)
                    if old is None:
                        episode = {"first_time": anchor, "points": 1}
                        first_candidates[group].append({"object_id": object_id, "rank": rank,
                                                        "first_time": anchor, "points": 1})
                    else:
                        episode = {"first_time": old["first_time"], "points": old["points"] + 1}
                        if old["points"] == 1:
                            second_candidates[group].append({"object_id": object_id, "rank": rank,
                                                             "first_time": old["first_time"], "points": 2})
                    next_active[object_id] = episode
                self._close_episodes(group, {obj: value for obj, value in previous.items()
                                             if obj not in current})
                self.active[group] = next_active

        # Each model/stage has a separate B. Within a cell, simultaneous
        # candidates are ordered by frozen rank and then stable object ID.
        for model, stage in self.stage_pairs:
            for k in self.top_ks:
                group = (model, stage, k)
                for strategy in self.strategies:
                    candidates = (second_candidates[group]
                                  if strategy["policy"] == "two_consecutive"
                                  else first_candidates[group])
                    if not candidates:
                        continue
                    ordered = sorted(candidates, key=lambda item: (item["rank"], item["object_id"]))
                    for budget in self.budgets:
                        key = _config_key(model, stage, k, strategy, budget)
                        self._decide(anchor, key, strategy, budget, ordered)

        self._mark_active(anchor)

    def _close_episodes(self, group, ended):
        if not ended:
            return
        model, stage, k = group
        object_ids = set(ended)
        for strategy in self.strategies:
            for budget in self.budgets:
                state = self.state[_config_key(model, stage, k, strategy, budget)]
                for object_id in object_ids:
                    state["sent_episode_first"].pop(object_id, None)

    def _decide(self, anchor, key, strategy, budget, candidates):
        model, stage, k, policy, cooldown, _ = key
        state = self.state[key]
        day = anchor.strftime("%Y-%m-%d")
        daily = state["daily"][day]
        for candidate in candidates:
            object_id = candidate["object_id"]
            daily["candidate_confirmations"] += 1
            state["totals"]["candidate_confirmations"] += 1
            last_sent = state["last_sent"].get(object_id)
            before = int(daily["sent_alerts"])
            if cooldown and last_sent is not None and anchor - last_sent < pd.Timedelta(minutes=cooldown):
                status, reason = "cooldown_suppressed", "same_object_cooldown_from_last_actual_send"
                daily["cooldown_suppressed"] += 1
                state["totals"]["cooldown_suppressed"] += 1
            elif budget != "unlimited" and before >= budget:
                status, reason = "budget_suppressed", "daily_per_layer_budget_exhausted"
                daily["budget_suppressed"] += 1
                state["totals"]["budget_suppressed"] += 1
            else:
                status, reason = "sent", ""
                daily["sent_alerts"] += 1
                daily["sent_objects"].add(object_id)
                state["totals"]["sent_alerts"] += 1
                state["monthly_sent_objects"].add(object_id)
                state["last_sent"][object_id] = anchor
                state["sent_episode_first"][object_id] = candidate["first_time"]
                self._match_sent(state, model, stage, object_id, anchor)
            after = int(daily["sent_alerts"])
            candidate_id = _stable_id(anchor, model, stage, k, policy, cooldown,
                                      budget, object_id)
            row = {
                "candidate_id": candidate_id, "decision_time": anchor,
                "model_name": model, "board": "all_objects", "stage": stage,
                "K": k, "policy": policy, "cooldown_minutes": cooldown,
                "daily_budget_per_layer": budget,
                "two_layer_daily_capacity": _two_layer_capacity(budget),
                "object_id": object_id, "rank": candidate["rank"],
                "episode_first_time": candidate["first_time"],
                "episode_points": candidate["points"], "decision_status": status,
                "suppression_reason": reason, "daily_sent_before": before,
                "daily_sent_after": after, "replay_signature": self.signature,
            }
            self.decision_writer.writerow(row)
            if status == "sent":
                self.sent_writer.writerow(dict(row, sent_time=anchor))

    def _match_sent(self, state, model, stage, object_id, sent_time):
        for event_id, meta in self.targets_by_object.get((model, stage, object_id), ()):
            if (meta["window_start"] <= sent_time < meta["detected_time"] and
                    sent_time <= meta["primary_time"]):
                event_state = state["events"][event_id]
                event_state["sent"].add(object_id)
                prior = event_state["sent_times"].get(object_id)
                if prior is None or sent_time < prior:
                    event_state["sent_times"][object_id] = sent_time

    def _mark_active(self, anchor):
        for model, stage, k in self.groups:
            active = self.active[(model, stage, k)]
            for strategy in self.strategies:
                for budget in self.budgets:
                    state = self.state[_config_key(model, stage, k, strategy, budget)]
                    sent_episode_first = state["sent_episode_first"]
                    for object_id, first_time in tuple(sent_episode_first.items()):
                        current = active.get(object_id)
                        if current is None or current["first_time"] != first_time:
                            sent_episode_first.pop(object_id, None)
                            continue
                        for event_id, meta in self.targets_by_object.get((model, stage, object_id), ()):
                            if (meta["window_start"] <= anchor < meta["detected_time"] and
                                    anchor <= meta["primary_time"]):
                                state["events"][event_id]["active"].add(object_id)


def _validate_rank_group(part, anchor, model, stage, reasons):
    valid = base_policy._validate_rank_group(part, anchor, model, stage, reasons)
    if valid is None:
        return None
    ordered = part.assign(_rank=pd.to_numeric(part["rank"], errors="raise").astype(int)).sort_values("_rank")
    return dict(zip(ordered.object_id.astype(str), ordered["_rank"].astype(int)))


def _process_anchor(rows, anchor, expected_groups, selected_groups, replay, reasons, stats):
    if rows.decision_time.astype(str).nunique() != 1:
        raise ValueError("Non-uniform decision_time inside a timestamp group")
    stamp = _base_timestamp(rows.decision_time.iloc[0], "ranking decision_time")
    _require(stamp == anchor, "Ranking group timestamp mismatch")
    latest = pd.to_datetime(rows.latest_allowed_sample_time, errors="coerce")
    if latest.isna().any() or not latest.eq(anchor - pd.Timedelta(minutes=15)).all():
        raise ValueError("latest_allowed_sample_time must equal decision_time minus 15 minutes")
    _require(rows.board.isin(("all_objects", "observed_main")).all(),
             "Unexpected board in Top-50 rankings")
    rows = rows[rows.board.eq("all_objects")].copy()
    ranked = {}
    actual_groups = set()
    incomplete_present = 0
    if not rows.empty:
        _require(rows.stage.isin(STAGES).all(), "Unsupported stage in Top-50 rankings")
        known_models = {model for model, _ in expected_groups}
        _require(set(rows.model_name.astype(str)).issubset(known_models),
                 "Unexpected model_name in Top-50 rankings")
        for (model, stage), part in rows.groupby(["model_name", "stage"], sort=True):
            key = (str(model), str(stage))
            _require(key in expected_groups, "Unexpected model/stage group: " + repr(key))
            actual_groups.add(key)
            result = _validate_rank_group(part, anchor, *key, reasons)
            if result is None:
                incomplete_present += 1
            if key in selected_groups:
                ranked[key] = result
    missing = expected_groups - actual_groups
    if missing:
        base_policy._add_reason(reasons, "ranking_model_stage_missing_at_anchor")
    for key in selected_groups:
        ranked.setdefault(key, None)
    stats["ranking_group_slots"] += len(actual_groups)
    stats["incomplete_or_missing_groups"] += len(missing) + incomplete_present
    stats["valid_ranking_group_slots"] += len(actual_groups) - incomplete_present
    stats["observed_anchors"].add(anchor)
    replay.process_slot(anchor, ranked)


def _stream_rankings(files, rankings_name, contract, anchors, replay, reasons, stats,
                     chunk_size=CHUNK_SIZE):
    expected_groups = {(str(model), str(stage))
                       for model, stages in contract["model_stages"].items() for stage in stages}
    selected_groups = set(replay.stage_pairs)
    with files.open_binary(rankings_name) as stream:
        header = pd.read_csv(stream, nrows=0)
    _require(set(base_policy.RANKING_REQUIRED).issubset(header.columns),
             "Top-50 rankings schema is incomplete")
    anchor_lookup = set(anchors)
    carry = None
    last_record_time = None

    def consume(rows):
        if rows is None or rows.empty:
            return
        anchor = _base_timestamp(rows.decision_time.iloc[0], "ranking decision_time")
        _require(anchor in anchor_lookup, "Ranking timestamp outside the expected month: " + str(anchor))
        next_expected = stats["next_anchor_index"]
        while next_expected < len(anchors) and anchors[next_expected] < anchor:
            base_policy._add_reason(reasons, "ranking_scored_anchor_missing")
            replay.process_slot(anchors[next_expected], {})
            next_expected += 1
        _require(next_expected < len(anchors) and anchors[next_expected] == anchor,
                 "Ranking timestamp is out of expected order: " + str(anchor))
        _process_anchor(rows, anchor, expected_groups, selected_groups, replay, reasons, stats)
        stats["next_anchor_index"] = next_expected + 1

    dtypes = {column: str for column in base_policy.RANKING_REQUIRED}
    with files.open_binary(rankings_name) as stream:
        for chunk in pd.read_csv(stream, chunksize=chunk_size, dtype=dtypes,
                                 keep_default_na=False,
                                 usecols=list(base_policy.RANKING_REQUIRED)):
            times = pd.to_datetime(chunk.decision_time, errors="coerce")
            _require(not times.isna().any(), "Invalid decision_time in Top-50 rankings")
            _require(times.is_monotonic_increasing, "Top-50 decision_time moved backward inside a CSV chunk")
            if last_record_time is not None:
                _require(times.iloc[0] >= last_record_time,
                         "Top-50 decision_time moved backward across CSV chunks")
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
    if carry is not None and not carry.empty:
        consume(carry.drop(columns="_parsed_time"))
    next_expected = stats["next_anchor_index"]
    while next_expected < len(anchors):
        base_policy._add_reason(reasons, "ranking_scored_anchor_missing")
        replay.process_slot(anchors[next_expected], {})
        next_expected += 1
    stats["next_anchor_index"] = next_expected
    if len(stats["observed_anchors"]) != len(anchors):
        base_policy._add_reason(reasons, "ranking_scored_timestamp_count_mismatch")
    expected_slots = len(anchors) * len(expected_groups)
    if stats["ranking_group_slots"] != expected_slots:
        base_policy._add_reason(reasons, "ranking_model_stage_anchor_count_mismatch")


def _source_rows_by_cohort(formal_frame, calendar_frame, models):
    result = {}
    for cohort, frame in (("formal84", formal_frame), ("calendar85", calendar_frame)):
        selected = frame[(frame.board == "all_objects") & frame.model_name.isin(models)]
        for _, row in selected.iterrows():
            result[(cohort, str(row.event_id), str(row.model_name), str(row.stage))] = row.to_dict()
    return result


def _mapping_details(row, objects):
    mapped = base_policy._mapped_count(row) if row is not None else 0
    mapping_ok = bool(mapped > 0 and mapped == len(objects))
    return mapped, mapping_ok


def _event_result_row(cohort, event_id, model, stage, k, strategy, budget, info,
                      source, objects, model_state, complete, reasons, mapped_override=None):
    detected = info.get("detected_time")
    primary = info.get("primary_time")
    if stage == "either":
        raw_sources = [source.get(layer) for layer in STAGES if source.get(layer) is not None]
        mapped = int(mapped_override or 0)
        mapping_ok = bool(mapped > 0 and mapped == len(objects))
        raw_any = any(base_policy._raw_value(row, "any_hit", k) is True for row in raw_sources)
        mapped_sources = [row for row in raw_sources if base_policy._mapped_count(row) > 0]
        raw_all_values = [base_policy._raw_value(row, "all_mapped_hit", k)
                          for row in mapped_sources]
        raw_all = bool(mapped_sources) and all(value is True for value in raw_all_values)
        reference_no = raw_sources[0].get("reference_no", "") if raw_sources else ""
    else:
        mapped, mapping_ok = _mapping_details(source, objects)
        raw_any = base_policy._raw_value(source, "any_hit", k) if source else None
        raw_all = base_policy._raw_value(source, "all_mapped_hit", k) if source else None
        reference_no = source.get("reference_no", "") if source else ""
    state = model_state or {"sent": set(), "sent_times": {}, "active": set()}
    sent = set(state.get("sent", set()))
    active = set(state.get("active", set()))
    valid = bool(complete and mapping_ok)
    sent_in_window = sent if valid else set()
    active_in_window = active if valid else set()
    earliest_times = list(state.get("sent_times", {}).values()) if valid else []
    earliest = min(earliest_times) if earliest_times else None
    lead = ((detected - earliest).total_seconds() / 60
            if detected is not None and earliest is not None else None)
    at_least_60 = sum(1 for stamp in earliest_times
                      if (detected - stamp).total_seconds() / 60 >= 60)
    at_least_120 = sum(1 for stamp in earliest_times
                       if (detected - stamp).total_seconds() / 60 >= 120)
    result = {
        "source_cohort": cohort, "event_id": event_id,
        "formal84_source_event": event_id in reasons["formal_ids"],
        "calendar85_source_event": True, "reference_no": reference_no,
        "model_name": model, "board": "all_objects", "scope": "all_objects",
        "stage": stage, "K": k, "policy": strategy["policy"],
        "cooldown_minutes": strategy["cooldown_minutes"],
        "daily_budget_per_layer": budget,
        "two_layer_daily_capacity": _two_layer_capacity(budget),
        "detected_time": detected, "event_strictprimary_time": primary,
        "confirmation_window_start": detected - pd.Timedelta(hours=6) if detected is not None else None,
        "source_evaluation_status": ";".join(str(row.get("evaluation_status", ""))
                                               for row in raw_sources)
            if stage == "either" else
            (source.get("evaluation_status", "") if source else ""),
        "source_mapped_objects": mapped,
        "mapping_available": mapping_ok,
        "raw_nearest_any_hit": raw_any,
        "raw_nearest_all_mapped_hit": raw_all,
        "actual_sent_target_count_in_OM_6h_window": len(sent_in_window) if valid else None,
        "actual_sent_any_hit_in_OM_6h_window": bool(sent_in_window) if valid else None,
        "actual_sent_all_mapped_hit_in_OM_6h_window":
            bool(len(objects) > 0 and len(sent_in_window) == len(objects)) if valid else None,
        "sent_active_target_count_in_window": len(active_in_window) if valid else None,
        "sent_active_any_in_window": bool(active_in_window) if valid else None,
        "sent_active_all_mapped_in_window":
            bool(len(objects) > 0 and len(active_in_window) == len(objects)) if valid else None,
        "actual_sent_target_count_at_least_60m": at_least_60 if valid else None,
        "actual_sent_target_count_at_least_120m": at_least_120 if valid else None,
        "earliest_actual_sent_time": earliest,
        "earliest_actual_sent_lead_minutes": lead,
        "actual_metrics_suppressed": not complete,
        "replay_complete": complete,
    }
    if not mapping_ok:
        for column in ("actual_sent_target_count_in_OM_6h_window",
                       "actual_sent_any_hit_in_OM_6h_window",
                       "actual_sent_all_mapped_hit_in_OM_6h_window",
                       "sent_active_target_count_in_window", "sent_active_any_in_window",
                       "sent_active_all_mapped_in_window", "actual_sent_target_count_at_least_60m",
                       "actual_sent_target_count_at_least_120m", "earliest_actual_sent_time",
                       "earliest_actual_sent_lead_minutes"):
            result[column] = None
    return result


def _make_event_frame(cohorts, source_rows, targets, replay, strategy_defs, budgets,
                      stage_pairs, top_ks, complete, reasons):
    rows = []
    formal_ids = cohorts["formal_ids"]
    for cohort in ("formal84", "calendar85"):
        event_ids = sorted(formal_ids if cohort == "formal84" else cohorts["ids"],
                           key=lambda value: (cohorts["event_meta"].get(str(value), {}).get("detected_time", pd.Timestamp.max),
                                              str(value)))
        for model in sorted({model for model, _ in stage_pairs}):
            model_stages = [stage for candidate, stage in stage_pairs if candidate == model]
            for event_id in event_ids:
                info = cohorts["event_meta"].get(str(event_id), {})
                for k in top_ks:
                    for strategy in strategy_defs:
                        for budget in budgets:
                            layer_objects = {}
                            layer_states = {}
                            layer_sources = {}
                            for stage in model_stages:
                                layer_objects[stage] = targets.get((model, str(event_id), stage), set())
                                layer_states[stage] = replay.state[_config_key(model, stage, k, strategy, budget)]["events"].get(str(event_id), {})
                                layer_sources[stage] = source_rows.get((cohort, str(event_id), model, stage))
                                rows.append(_event_result_row(
                                    cohort, str(event_id), model, stage, k, strategy, budget,
                                    info, layer_sources[stage], layer_objects[stage],
                                    layer_states[stage], complete, {"formal_ids": formal_ids}))
                            mapped_total = 0
                            objects_union = set()
                            sent_union, active_union = set(), set()
                            sent_times = {}
                            source_map = {}
                            mapping_parts = []
                            for stage in model_stages:
                                mapped, ok = _mapping_details(layer_sources[stage], layer_objects[stage])
                                mapped_total += mapped
                                objects_union.update(layer_objects[stage])
                                state = layer_states[stage]
                                sent_union.update(state.get("sent", set()))
                                active_union.update(state.get("active", set()))
                                for object_id, stamp in state.get("sent_times", {}).items():
                                    if object_id not in sent_times or stamp < sent_times[object_id]:
                                        sent_times[object_id] = stamp
                                source_map[stage] = layer_sources[stage]
                                mapping_parts.append(ok)
                            either_state = {"sent": sent_union, "active": active_union,
                                            "sent_times": sent_times}
                            rows.append(_event_result_row(
                                cohort, str(event_id), model, "either", k, strategy, budget,
                                info, source_map, objects_union, either_state,
                                complete, {"formal_ids": formal_ids}, mapped_override=mapped_total))
    return pd.DataFrame.from_records(rows)


def _summary_table(event_frame, replay, models, stage_pairs, top_ks, strategies, budgets, complete):
    rows = []
    event_groups = event_frame.groupby(["source_cohort", "model_name", "stage", "K", "policy",
                                        "cooldown_minutes", "daily_budget_per_layer"], sort=False)
    for keys, part in event_groups:
        cohort, model, stage, k, policy, cooldown, budget = keys
        config_key = _config_key(model, stage, k,
                                 {"policy": policy, "cooldown_minutes": cooldown}, budget)
        if stage == "either":
            stage_states = [replay.state.get(_config_key(model, layer, k,
                                                         {"policy": policy, "cooldown_minutes": cooldown},
                                                         budget), {})
                            for candidate_model, layer in stage_pairs if candidate_model == model]
            state = {
                "totals": defaultdict(int),
                "monthly_sent_objects": set().union(*(value.get("monthly_sent_objects", set())
                                                       for value in stage_states)),
            }
            for name in ("candidate_confirmations", "sent_alerts", "budget_suppressed",
                         "cooldown_suppressed"):
                state["totals"][name] = sum(value.get("totals", {}).get(name, 0)
                                            for value in stage_states)
        else:
            state = replay.state.get(config_key, {})
        mapped = part[part.mapping_available]
        source_count = len(part)
        raw_any = int(part.raw_nearest_any_hit.fillna(False).astype(bool).sum())
        raw_all = int(part.raw_nearest_all_mapped_hit.fillna(False).astype(bool).sum())
        actual_any = (int(part.actual_sent_any_hit_in_OM_6h_window.fillna(False).astype(bool).sum())
                      if complete else None)
        active_any = (int(part.sent_active_any_in_window.fillna(False).astype(bool).sum())
                      if complete else None)
        actual_all = (int(part.actual_sent_all_mapped_hit_in_OM_6h_window.fillna(False).astype(bool).sum())
                      if complete else None)
        at60 = (int(pd.to_numeric(part.actual_sent_target_count_at_least_60m, errors="coerce").fillna(0).gt(0).sum())
                if complete else None)
        at120 = (int(pd.to_numeric(part.actual_sent_target_count_at_least_120m, errors="coerce").fillna(0).gt(0).sum())
                 if complete else None)
        leads = pd.to_numeric(part.earliest_actual_sent_lead_minutes, errors="coerce").dropna()
        totals = state.get("totals", {})
        rows.append({
            "source_cohort": cohort, "model_name": model, "stage": stage, "K": k,
            "policy": policy, "cooldown_minutes": cooldown,
            "daily_budget_per_layer": budget, "two_layer_daily_capacity": _two_layer_capacity(budget),
            "source_event_denominator": source_count,
            "mapped_events_available_for_policy": len(mapped),
            "raw_nearest_any_hit_events": raw_any,
            "raw_nearest_any_hit_rate_source_events": raw_any / source_count if source_count else None,
            "raw_nearest_all_mapped_hit_events": raw_all,
            "raw_nearest_all_mapped_denominator": int((pd.to_numeric(part.source_mapped_objects, errors="coerce") > 0).sum()),
            "actual_sent_any_hit_events": actual_any,
            "actual_sent_any_hit_rate_source_events": actual_any / source_count if actual_any is not None and source_count else None,
            "actual_sent_all_mapped_hit_events": actual_all,
            "actual_sent_all_mapped_hit_rate_mapped_events": actual_all / len(mapped) if actual_all is not None and len(mapped) else None,
            "sent_active_in_window_events": active_any,
            "actual_sent_any_at_least_60m_events": at60,
            "actual_sent_any_at_least_120m_events": at120,
            "mean_earliest_actual_sent_lead_minutes": float(leads.mean()) if len(leads) else None,
            "candidate_confirmations": totals.get("candidate_confirmations", 0),
            "sent_alerts": totals.get("sent_alerts", 0),
            "month_distinct_sent_objects": len(state.get("monthly_sent_objects", set())),
            "budget_suppressed": totals.get("budget_suppressed", 0),
            "cooldown_suppressed": totals.get("cooldown_suppressed", 0),
            "replay_complete": complete, "actual_coverage_suppressed": not complete,
        })
    return pd.DataFrame.from_records(rows)


def _daily_table(replay, month_start, month_end):
    days = pd.date_range(month_start, month_end - pd.Timedelta(days=1), freq="D")
    rows = []
    for key in replay.configurations:
        model, stage, k, policy, cooldown, budget = key
        state = replay.state[key]
        for day_stamp in days:
            day = day_stamp.strftime("%Y-%m-%d")
            item = state["daily"].get(day, {})
            rows.append({
                "day": day, "model_name": model, "stage": stage, "K": k,
                "policy": policy, "cooldown_minutes": cooldown,
                "daily_budget_per_layer": budget,
                "two_layer_daily_capacity": _two_layer_capacity(budget),
                "candidate_confirmations": item.get("candidate_confirmations", 0),
                "sent_alerts": item.get("sent_alerts", 0),
                "distinct_sent_objects": len(item.get("sent_objects", set())),
                "budget_suppressed": item.get("budget_suppressed", 0),
                "cooldown_suppressed": item.get("cooldown_suppressed", 0),
            })
    return pd.DataFrame.from_records(rows)


def _paired_changes(event_frame, complete):
    rows = []
    compare_metrics = ("actual_sent_any_hit_in_OM_6h_window",
                       "actual_sent_all_mapped_hit_in_OM_6h_window",
                       "sent_active_any_in_window")

    def append_pair(kind, event_key, config, left, right, left_name, right_name):
        row = {"comparison_type": kind, "event_id": event_key[1],
               "source_cohort": event_key[0], "stage": event_key[2], "K": event_key[3],
               "daily_budget_per_layer": event_key[4], "cooldown_minutes_a": left_name[1],
               "cooldown_minutes_b": right_name[1], "model_a": left_name[0],
               "model_b": right_name[0], "policy_a": left_name[2],
               "policy_b": right_name[2], "replay_complete": complete}
        for metric in compare_metrics:
            a, b = left.get(metric), right.get(metric)
            row[metric + "_a"] = a
            row[metric + "_b"] = b
            row[metric + "_new_for_b"] = bool(b) and not bool(a) if complete and pd.notna(a) and pd.notna(b) else None
            row[metric + "_lost_from_a"] = bool(a) and not bool(b) if complete and pd.notna(a) and pd.notna(b) else None
        rows.append(row)

    if event_frame.empty:
        return pd.DataFrame()
    exact_key = ["source_cohort", "event_id", "stage", "K", "daily_budget_per_layer"]
    models = sorted(event_frame.model_name.unique())
    for (cohort, event_id, stage, k, budget), part in event_frame.groupby(exact_key, sort=False):
        key = (cohort, event_id, stage, k, budget)
        if len(models) >= 2:
            for policy, cooldown in part[["policy", "cooldown_minutes"]].drop_duplicates().itertuples(index=False, name=None):
                by_model = {row.model_name: row._asdict() for row in
                            part[(part.policy == policy) & (part.cooldown_minutes == cooldown)].itertuples(index=False)}
                for model_a_index in range(len(models)):
                    for model_b_index in range(model_a_index + 1, len(models)):
                        model_a, model_b = models[model_a_index], models[model_b_index]
                        if model_a in by_model and model_b in by_model:
                            append_pair("model", key, None, by_model[model_a], by_model[model_b],
                                        (model_a, cooldown, policy), (model_b, cooldown, policy))
        for model in models:
            one = part[part.model_name == model]
            baseline = one[one.policy == "single"]
            if baseline.empty:
                continue
            base = baseline.iloc[0].to_dict()
            for _, alternative in one.iterrows():
                if alternative.policy == "single":
                    continue
                append_pair("policy", key, None, base, alternative.to_dict(),
                            (model, 0, "single"),
                            (model, alternative.cooldown_minutes, alternative.policy))
    return pd.DataFrame.from_records(rows)


def _build_event_sources(formal, calendar, models):
    formal_selected = formal[(formal.board == "all_objects") & formal.model_name.isin(models)].copy()
    calendar_selected = calendar[(calendar.board == "all_objects") & calendar.model_name.isin(models)].copy()
    return _source_rows_by_cohort(formal_selected, calendar_selected, models)


def run_policy(source_run, output, month="202608", models=DEFAULT_MODELS,
               budgets=DEFAULT_BUDGETS, cooldowns=DEFAULT_COOLDOWNS,
               top_k=DEFAULT_TOP_K, token="refit") -> Path:
    """Stream a frozen replay through causal per-layer daily budget policies.

    Each (model, stage, K, policy, budget) cell has independent cooling and
    daily budget state. A candidate rejected by cooldown or budget is logged
    and is never queued or re-emitted later in the same episode.
    """
    source_run = Path(source_run).resolve()
    output = common.protect_output(source_run, output)
    models = tuple(str(value) for value in models)
    _require(models and len(set(models)) == len(models), "models must be unique and non-empty")
    budgets = _validate_budgets(budgets)
    cooldowns = _validate_configuration(cooldowns, "cooldowns", minimum=0)
    top_ks = _validate_configuration(top_k, "top_k", minimum=1, maximum=50)
    strategies = _strategy_definitions(cooldowns)
    reasons = []

    with common.SourceFiles(source_run) as files:
        pointer_name, pointer, replay_dir = base_policy._resolve_replay(files, month, token)
        rankings_name = base_policy._ranking_member(files, replay_dir)
        contract_name = replay_dir + "/score_contract.json"
        audit_name = replay_dir + "/score_audit.json"
        window_name = replay_dir + "/window_audit.csv"
        event_name = replay_dir + "/event_metrics.csv"
        calendar_name = replay_dir + "/calendar_event_metrics.csv"
        trajectory_name = replay_dir + "/target_trajectories.csv.gz"
        required_files = (contract_name, audit_name, window_name, event_name,
                          calendar_name, trajectory_name)
        for name in required_files:
            _require(files.exists(name), "Required replay member not found: " + name)
        contract = files.read_json(contract_name)
        score_audit = files.read_json(audit_name)
        _verify_score_binding(pointer, contract, score_audit)
        window = _read_csv(files, window_name)
        event_metrics = _read_csv(files, event_name)
        calendar_metrics = _read_csv(files, calendar_name)
        trajectories = _read_csv(files, trajectory_name)
        audits = base_policy._prepare_audits(month, contract, score_audit, window,
                                             event_metrics, trajectories, models, reasons)
        calendar_audits = _validate_calendar(month, score_audit, calendar_metrics,
                                             audits, contract, models, reasons)
        calendar_targets = _target_sets_for_calendar(calendar_audits, trajectories, models, reasons)
        for key, values in audits["target_sets"].items():
            if calendar_targets.get(key, set()) != values:
                base_policy._add_reason(reasons, "formal_calendar_target_mapping_disagrees")
        selected_stages = {model: tuple(stage for stage in STAGES
                                        if (model, stage) in audits["expected_groups"])
                           for model in models}
        _require(all(selected_stages[model] for model in models),
                 "Each requested model must have at least one scored S2/S3 stage")
        stage_pairs = [(model, stage) for model in models for stage in selected_stages[model]]
        input_hashes = common_hash_inputs(files, (pointer_name, contract_name, audit_name,
                                                  rankings_name, window_name, event_name,
                                                  calendar_name, trajectory_name))
        event_sources = _build_event_sources(event_metrics, calendar_metrics, models)
        input_contract = {
            "schema": "splitter_causal_budget_a2_v1",
            "month": str(month), "token": str(token),
            "replay_signature": score_audit.get("signature", ""),
            "model_hashes": score_audit.get("model_hashes", {}),
            "score_contract_sha256": common.value_digest(contract),
            "input_sha256_uncompressed_members": input_hashes,
            "replay_relative_directory": replay_dir,
            "rankings_member": rankings_name.rsplit("/", 1)[-1],
            "models": list(models), "model_stages_evaluated": selected_stages,
            "board": "all_objects", "stages": list(STAGES), "K": list(top_ks),
            "budgets_per_layer_per_day": list(budgets),
            "two_layer_daily_capacity_for_each_B": {str(value): _two_layer_capacity(value) for value in budgets},
            "cooldowns_minutes": list(cooldowns), "policies": strategies,
            "episode_rule": "same model/stage/object/K in adjacent fully scored 15-minute slots; missing or incomplete group closes the episode",
            "single_rule": "candidate at the first point of each Top-K episode",
            "two_consecutive_rule": "candidate at the second adjacent scored point only; no retry later in that episode",
            "cooldown_rule": "same model/stage/K/policy cell and object; measured from previous actual send; persists across days; suppressed candidates do not update it",
            "daily_budget_rule": "B per model and stage per calendar date; S2 and S3 each receive B and are independent; models and K cells never share capacity",
            "simultaneous_order": "within each model/stage/K/policy/B cell, ascending frozen rank then object_id",
            "budget_suppression_rule": "do not queue or backfill a candidate rejected at its confirmation slot",
            "daily_boundary": "date derived from source decision_time; source timestamps are timezone-naive",
            "event_window_rule": "an actual send counts only when detected_time minus 6 hours <= send_time < detected_time and send_time <= strict-primary decision time",
            "active_window_rule": "reported separately when an actually sent target remains in the same confirmed Top-K episode at any scored time inside the event window and at/before strict-primary",
            "raw_coverage_rule": "raw_nearest_* remains copied from frozen event_metrics and is not filtered by A2 dispatch",
            "unlabeled_workload_rule": "unlabeled sends remain workload; no false-positive reduction is inferred",
        }

        with common.writer_lock(output):
            common.freeze_output(output, input_contract)
            stats = {"ranking_rows": 0, "ranking_group_slots": 0,
                     "valid_ranking_group_slots": 0, "incomplete_or_missing_groups": 0,
                     "observed_anchors": set(),
                     "next_anchor_index": 0}
            with _AtomicGzipCSV(output / "alert_decisions.csv.gz", DECISION_COLUMNS) as decision_writer, \
                    _AtomicGzipCSV(output / "sent_alerts.csv.gz", SENT_COLUMNS) as sent_writer:
                replay = _CausalBudgetReplay(models, stage_pairs, top_ks, budgets, strategies,
                                             calendar_audits["event_meta"], calendar_targets,
                                             score_audit.get("signature", ""),
                                             decision_writer, sent_writer)
                _stream_rankings(files, rankings_name, contract, audits["anchors"], replay,
                                 reasons, stats)

            expected_slots = len(audits["anchors"]) * len(audits["expected_groups"])
            if stats["ranking_group_slots"] != expected_slots:
                base_policy._add_reason(reasons, "ranking_model_stage_anchor_count_mismatch")
            actual_hashes = common_hash_inputs(files, input_hashes)
            _require(actual_hashes == input_hashes, "Source replay changed while A2 was running")
            complete = not reasons
            event_frame = _make_event_frame(calendar_audits, event_sources, calendar_targets,
                                            replay, strategies, budgets, stage_pairs, top_ks,
                                            complete, reasons)
            summary = _summary_table(event_frame, replay, models, stage_pairs, top_ks,
                                     strategies, budgets, complete)
            daily = _daily_table(replay, calendar_audits["start"], calendar_audits["end"])
            paired = _paired_changes(event_frame, complete)
            common.atomic_csv(output / "event_metrics.csv", event_frame)
            common.atomic_csv(output / "budget_summary.csv", summary)
            common.atomic_csv(output / "daily_workload.csv", daily)
            common.atomic_csv(output / "paired_event_changes.csv", paired)
            audit_result = {
                "schema": "splitter_causal_budget_a2_audit_v1",
                "month": str(month), "token": str(token),
                "replay_signature": score_audit.get("signature", ""),
                "model_hashes": score_audit.get("model_hashes", {}),
                "formal_source_event_count": audits["formal_event_count"],
                "calendar_source_event_count": calendar_audits["source_event_count"],
                "source_event_ids_present_formal84": len(audits["formal_ids"]),
                "source_event_ids_present_calendar85": len(calendar_audits["ids"]),
                "replay_complete": complete,
                "actual_policy_coverage_suppressed": not complete,
                "partial_reasons": sorted(set(reasons)),
                "expected_scoring_anchors": len(audits["anchors"]),
                "observed_scoring_anchors": len(stats["observed_anchors"]),
                "window_audit_rows": len(window),
                "window_audit_ready_committed_rows": audits["window_ready_count"],
                "ranking_rows_streamed": stats["ranking_rows"],
                "expected_model_stage_anchor_slots": expected_slots,
                "complete_ranking_group_slots": stats["valid_ranking_group_slots"],
                "ranking_groups_missing_or_incomplete": stats["incomplete_or_missing_groups"],
                "requested_models": list(models), "evaluated_model_stages": stage_pairs,
                "budget_semantics": "B is an independent per-layer daily limit; S2+S3 total 2B when both layers exist",
                "cooldown_semantics": "same object within an independent model/stage/K policy cell, measured from last actual send and retained across dates",
                "suppression_semantics": "budget/cooldown suppressed confirmation is logged, not queued, and cannot be reissued later in the same episode",
                "event_policy_window": "detected_time - 6 hours <= actual send time < detected_time and actual send time <= strict-primary time",
                "active_window_definition": "separate from new actual sends: a sent target's same episode is active at one or more scored anchors in the 6-hour event window and at/before strict-primary",
                "raw_vs_dispatch_metrics": "raw_nearest_* is copied from frozen source metrics; actual_sent_* is computed from causal emitted alerts; active is separate",
                "top50_limit": "Ranks after 50 are unknown and never inferred",
                "input_sha256_uncompressed_members": input_hashes,
                "input_contract_sha256": common.value_digest(input_contract),
            }
            common.atomic_json(output / "budget_audit.json", audit_result)
            print(f"[A2 budget] complete={complete} anchors={len(stats['observed_anchors'])}/{len(audits['anchors'])} "
                  f"formal={audits['formal_event_count']} calendar={calendar_audits['source_event_count']}",
                  flush=True)
            return output


def common_hash_inputs(files, names):
    return {name: files.file_digest(name) for name in sorted(set(names))}

