import csv
import gzip
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from splitter_next_experiments import alert_policy as ap


class MemoryWriter:
    def __init__(self):
        self.rows = []

    def writerow(self, row):
        self.rows.append(dict(row))


def slot(model, s2):
    return {
        (model, "S2"): {k: set(s2) for k in ap.TOP_K},
        (model, "S3"): {k: set() for k in ap.TOP_K},
    }


class EpisodePolicyTests(unittest.TestCase):
    def test_score_version_or_weights_cannot_be_mixed(self):
        contract=dict(schema="splitter_next_score_v1",signature="version1",model_hashes=dict(model="weights1"))
        pointer=dict(signature="version1")
        audit=dict(signature="version1",model_hashes=dict(model="weights1"))
        ap._verify_score_binding(pointer,contract,audit)
        with self.assertRaisesRegex(ValueError,"different versions"):
            ap._verify_score_binding(dict(signature="old"),contract,audit)
        with self.assertRaisesRegex(ValueError,"different model weights"):
            ap._verify_score_binding(pointer,contract,dict(audit,model_hashes=dict(model="old")))

    def test_decimal_score_precision_does_not_create_false_tie(self):
        high = "0.9296391038705152"
        lower = "0.9296391038705151"
        # Some pandas versions round these to the same float; validation must
        # preserve the CSV precision regardless of the installed parser.
        rows = []
        scores = [high, lower] + [str(0.8 - index / 1000) for index in range(48)]
        for rank, score in enumerate(scores, start=1):
            rows.append({"object_id": f"obj-{51-rank:02d}", "rank": rank,
                         "risk_score": score, "universe_size": 100})
        selected = ap._validate_rank_group(pd.DataFrame(rows), pd.Timestamp("2026-08-01"),
                                           "selected_preaug", "S2", [])
        self.assertEqual(selected[10], {row["object_id"] for row in rows[:10]})

    def test_second_point_objects_exit_reentry_and_cross_midnight(self):
        model = "selected_preaug"
        writer = MemoryWriter()
        processor = ap._EpisodeProcessor(
            (model,), pd.Timestamp("2026-08-01"), pd.Timestamp("2026-08-03"),
            writer, {},
        )
        sequence = [
            ("2026-08-01 23:30", {"A"}),
            ("2026-08-01 23:45", {"A", "B"}),
            ("2026-08-02 00:00", {"A", "B"}),
            ("2026-08-02 00:15", {"B"}),
            ("2026-08-02 00:30", {"A", "B"}),
            ("2026-08-02 00:45", {"A", "B"}),
            ("2026-08-02 01:00", {"B"}),
        ]
        for stamp, objects in sequence:
            processor.process_slot(pd.Timestamp(stamp), slot(model, objects))
        processor.finish()

        a_rows = [row for row in writer.rows if row["object_id"] == "A" and row["K"] == 10]
        a_episodes = {}
        for row in a_rows:
            a_episodes.setdefault(row["episode_id"], []).append(row)
        self.assertEqual(len(a_episodes), 2, "exit then re-entry starts a new episode")
        first = next(rows for rows in a_episodes.values() if rows[0]["first_time"] == pd.Timestamp("2026-08-01 23:30"))
        second = next(rows for rows in a_episodes.values() if rows[0]["first_time"] == pd.Timestamp("2026-08-02 00:30"))
        first_two = next(row for row in first if row["policy"] == "two_consecutive")
        second_two = next(row for row in second if row["policy"] == "two_consecutive")
        self.assertEqual(first_two["confirmation_time"], pd.Timestamp("2026-08-01 23:45"))
        self.assertEqual(second_two["confirmation_time"], pd.Timestamp("2026-08-02 00:45"))
        self.assertTrue(first_two["is_confirmed"])

        b_rows = [row for row in writer.rows if row["object_id"] == "B" and row["K"] == 10]
        b_episode_ids = {row["episode_id"] for row in b_rows}
        self.assertEqual(len(b_episode_ids), 1, "a different object keeps its own episode")
        b_two = next(row for row in b_rows if row["policy"] == "two_consecutive")
        self.assertEqual(b_two["first_time"], pd.Timestamp("2026-08-01 23:45"))
        self.assertEqual(b_two["confirmation_time"], pd.Timestamp("2026-08-02 00:00"))
        self.assertIn("A", processor.daily[("2026-08-01", model, "S2", 10, "single")]["active_objects"])
        self.assertIn("A", processor.daily[("2026-08-02", model, "S2", 10, "single")]["active_objects"])

    def test_missing_slot_breaks_two_point_confirmation(self):
        model = "selected_preaug"
        writer = MemoryWriter()
        processor = ap._EpisodeProcessor(
            (model,), pd.Timestamp("2026-08-01"), pd.Timestamp("2026-08-03"),
            writer, {},
        )
        processor.process_slot(pd.Timestamp("2026-08-01 10:00"), slot(model, {"A"}))
        processor.process_slot(pd.Timestamp("2026-08-01 10:15"), slot(model, {"A"}))
        processor.process_slot(pd.Timestamp("2026-08-01 10:30"), {})
        processor.process_slot(pd.Timestamp("2026-08-01 10:45"), slot(model, {"A"}))
        processor.process_slot(pd.Timestamp("2026-08-01 11:00"), slot(model, {"A"}))
        processor.finish()
        rows = [row for row in writer.rows if row["object_id"] == "A" and row["K"] == 10
                and row["policy"] == "two_consecutive"]
        self.assertEqual(len(rows), 2)
        self.assertTrue(rows[0]["right_censored"])
        self.assertTrue(rows[1]["left_censored"])
        self.assertEqual(rows[0]["confirmation_time"], pd.Timestamp("2026-08-01 10:15"))
        self.assertEqual(rows[1]["confirmation_time"], pd.Timestamp("2026-08-01 11:00"))

    def test_paired_changes_preserve_keys_and_compare_policies_within_model(self):
        rows = []
        for model, values in {
            "model_a": {"single": True, "two_consecutive": False},
            "model_b": {"single": False, "two_consecutive": False},
        }.items():
            for policy, hit in values.items():
                rows.append({
                    "event_id": "EV1", "model_name": model, "stage": "S2", "K": 10,
                    "policy": policy, "raw_nearest_any_hit": hit,
                    "raw_nearest_all_mapped_hit": hit,
                    "actual_confirmation_any_hit": hit,
                    "confirmed_active_any_in_window": hit,
                    "actual_confirmation_any_at_least_60m": hit,
                    "actual_confirmation_any_at_least_120m": False,
                })
        paired = ap._paired_changes(pd.DataFrame(rows), ("model_a", "model_b"), True)
        self.assertTrue(paired.event_id.notna().all())
        self.assertTrue(paired.stage.notna().all())
        self.assertTrue(paired.K.notna().all())
        model_row = paired[(paired.comparison_type == "model") &
                            (paired.policy == "single")].iloc[0]
        self.assertEqual(model_row.event_id, "EV1")
        self.assertEqual(model_row.stage, "S2")
        self.assertEqual(model_row.K, 10)
        self.assertEqual(model_row.actual_confirmation_any_hit_change_a_minus_b, 1)
        policy_row = paired[(paired.comparison_type == "policy") &
                            (paired.model_a == "model_a")].iloc[0]
        self.assertEqual(policy_row.policy_a, "single")
        self.assertEqual(policy_row.policy_b, "two_consecutive")
        self.assertEqual(policy_row.actual_confirmation_any_hit_change_a_minus_b, 1)
        self.assertEqual(policy_row.raw_nearest_any_hit_change_a_minus_b, 1)

    def test_contract_with_single_stage_diagnostic_model_is_complete(self):
        start, _, anchors = ap._month_anchors("202608")
        anchor_text = [stamp.strftime("%Y-%m-%d %H:%M:%S") for stamp in anchors]
        contract = {
            "anchors": anchor_text,
            "model_stages": {"selected_preaug": ["S2", "S3"], "diag_seed_1": ["S3"]},
        }
        score_audit = {
            "expected_anchors": len(anchors), "committed_anchors": len(anchors),
            "source_events": 1, "complete": "True", "validation_complete": "True",
            "model_training_complete": "True", "primary_anchors_complete": "True",
            "trajectory_complete": "True",
        }
        window = pd.DataFrame({"anchor": anchor_text, "status": "ready",
                              "problems": "[]", "committed": "True"})
        event_rows = []
        for model, stages in contract["model_stages"].items():
            for stage in stages:
                event_rows.append({
                    "event_id": "EV1", "reference_no": "A/1",
                    "detected_time": "2026-08-02 12:10:00",
                    "decision_time": "2026-08-02 12:00:00", "model_name": model,
                    "board": "all_objects", "scope": "all_objects", "stage": stage,
                    "mapped_objects": "0", "validation_complete": "True",
                    "all_source_event": "True", "primary_anchor_committed": "True",
                    "any_hit_top10": "False", "any_hit_top20": "False",
                    "any_hit_top50": "False", "all_mapped_hit_top10": "False",
                    "all_mapped_hit_top20": "False", "all_mapped_hit_top50": "False",
                })
        event_metrics = pd.DataFrame(event_rows)
        trajectory_columns = ["decision_time", "model_name", "board", "stage", "object_id",
                              "event_id", "detected_time", "event_decision_time",
                              "is_primary_decision"]
        trajectories = pd.DataFrame(columns=trajectory_columns)
        reasons = []
        audits = ap._prepare_audits("202608", contract, score_audit, window,
                                    event_metrics, trajectories, ("selected_preaug",), reasons)
        self.assertEqual(audits["formal_event_count"], 1)
        self.assertEqual(len(audits["all_board_metrics"]), 3)
        self.assertNotIn("formal_all_objects_event_rows_incomplete", reasons)
        self.assertEqual(reasons, [])

    def test_string_false_is_false_and_partial_replay_stays_suppressed(self):
        self.assertFalse(ap._truth("False"))
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            replay = source / "replays" / "refit_202608" / "synthetic"
            replay.mkdir(parents=True)
            models = ("selected_preaug", "same_samples_c_0p001")
            start, _, anchors = ap._month_anchors("202608")
            contract = {
                "schema": "splitter_validation_streaming_v1",
                "month": "202608",
                "anchors": [stamp.strftime("%Y-%m-%d %H:%M:%S") for stamp in anchors],
                "model_stages": {model: ["S2", "S3"] for model in models},
            }
            (replay / "score_contract.json").write_text(json.dumps(contract), encoding="utf-8")
            score_audit = {
                "signature": ap.support.value_digest(contract), "models": list(models),
                "complete": "False", "validation_complete": "True",
                "model_training_complete": "True", "primary_anchors_complete": "True",
                "trajectory_complete": "True", "expected_anchors": len(anchors),
                "committed_anchors": 6, "expected_primary_anchors": 1,
                "source_events": 1,
            }
            (replay / "score_audit.json").write_text(json.dumps(score_audit), encoding="utf-8")
            pointer = {"directory": "/remote/path/replays/refit_202608/synthetic", "signature":score_audit["signature"]}
            (source / "refit_202608_latest.json").write_text(json.dumps(pointer), encoding="utf-8")

            stamp_values = [
                pd.Timestamp("2026-08-01 23:30"), pd.Timestamp("2026-08-01 23:45"),
                pd.Timestamp("2026-08-02 00:00"), pd.Timestamp("2026-08-02 00:15"),
                pd.Timestamp("2026-08-02 00:30"), pd.Timestamp("2026-08-02 00:45"),
            ]
            ranking_rows = []
            target = "TARGET-A::S2::CORE-A"
            for stamp in stamp_values:
                for model in models:
                    for stage in ap.STAGES:
                        target_present = stage == "S2" and stamp != stamp_values[3]
                        target_rank = 20
                        for rank in range(1, 51):
                            if target_present and rank == target_rank:
                                object_id = target
                            else:
                                object_id = f"fill::{model}::{stage}::{rank:02d}"
                            ranking_rows.append({
                                "decision_time": stamp.strftime("%Y-%m-%d %H:%M:%S"),
                                "latest_allowed_sample_time": (stamp - pd.Timedelta(minutes=15)).strftime("%Y-%m-%d %H:%M:%S"),
                                "model_name": model, "board": "all_objects", "stage": stage,
                                "object_id": object_id, "risk_score": f"{1.0-rank/100:.2f}",
                                "rank": rank, "universe_size": 100,
                            })
            pd.DataFrame(ranking_rows).to_csv(replay / "top50.csv.gz", index=False, compression="gzip")

            event_rows = []
            detected = "2026-08-02 00:41:00"
            primary = "2026-08-02 00:30:00"
            for model in models:
                for stage in ap.STAGES:
                    mapped = 1 if stage == "S2" else 0
                    event_rows.append({
                        "event_id": "EV_SYNTH", "reference_no": "A/1",
                        "detected_time": detected, "decision_time": primary,
                        "model_name": model, "board": "all_objects", "scope": "all_objects",
                        "stage": stage, "mapped_objects": mapped, "scored_objects": mapped,
                        "primary_anchor_committed": "True", "affected_observed_objects": mapped,
                        "event_best_rank": 20 if mapped else "", "event_worst_rank": 20 if mapped else "",
                        "validation_complete": "True", "all_source_event": "True",
                        "fault_cluster_id": "EV_SYNTH", "ledger_status": "scored",
                        "evaluation_status": "scored" if mapped else "unresolved_label_or_topology",
                        "any_hit_top10": "False", "all_mapped_hit_top10": "False",
                        "any_hit_top20": "True" if mapped else "False",
                        "all_mapped_hit_top20": "True" if mapped else "False",
                        "any_hit_top50": "True" if mapped else "False",
                        "all_mapped_hit_top50": "True" if mapped else "False",
                    })
            pd.DataFrame(event_rows).to_csv(replay / "event_metrics.csv", index=False)
            trajectory_rows = []
            for model in models:
                trajectory_rows.append({
                    "decision_time": primary, "latest_allowed_sample_time": "2026-08-02 00:15:00",
                    "model_name": model, "board": "all_objects", "stage": "S2",
                    "object_id": target, "pon_key": "TARGET-A", "splitter_core_id": "CORE-A",
                    "affected_onus": 1, "control_onus": 10, "affected_observed_24h": 1,
                    "risk_score": "0.80", "rank": 20, "universe_size": 100,
                    "event_id": "EV_SYNTH", "reference_no": "A/1", "detected_time": detected,
                    "event_decision_time": primary, "lead_minutes": "11", "is_primary_decision": "True",
                })
            pd.DataFrame(trajectory_rows).to_csv(replay / "target_trajectories.csv.gz", index=False,
                                                  compression="gzip")
            pd.DataFrame([{"anchor": start.strftime("%Y-%m-%d %H:%M:%S"),
                           "status": "ready", "problems": "[]", "committed": "False"}]).to_csv(
                               replay / "window_audit.csv", index=False)

            output = root / "output"
            old_chunk_size = ap.RANKING_CHUNK_SIZE
            ap.RANKING_CHUNK_SIZE = 17  # Every timestamp group spans multiple CSV chunks.
            try:
                ap.run_policy(source, output)
                names = ["policy_confirmations.csv.gz", "daily_policy_workload.csv",
                         "policy_event_metrics.csv", "policy_summary.csv",
                         "paired_policy_event_changes.csv", "policy_audit.json",
                         "input_contract.json"]
                first_hashes = {name: hashlib.sha256((output / name).read_bytes()).hexdigest()
                                for name in names}
                ap.run_policy(source, output)
                second_hashes = {name: hashlib.sha256((output / name).read_bytes()).hexdigest()
                                 for name in names}
            finally:
                ap.RANKING_CHUNK_SIZE = old_chunk_size
            self.assertEqual(first_hashes, second_hashes, "same input must reproduce the same outputs")

            audit = json.loads((output / "policy_audit.json").read_text(encoding="utf-8"))
            self.assertFalse(audit["replay_complete"])
            self.assertTrue(audit["policy_coverage_suppressed"])
            summary = pd.read_csv(output / "policy_summary.csv")
            self.assertTrue(summary.raw_nearest_any_hit_rate_formal84.isna().all())
            self.assertTrue(summary.raw_nearest_all_mapped_rate_mapped_stage_events.isna().all())
            selected_top10 = summary[(summary.model_name == models[0]) &
                                     (summary.stage == "S2") & (summary.K == 10) &
                                     (summary.policy == "single")].iloc[0]
            self.assertTrue(pd.isna(selected_top10.actual_confirmation_any_hit_events))
            self.assertTrue(bool(selected_top10.policy_coverage_suppressed))
            metrics = pd.read_csv(output / "policy_event_metrics.csv")
            raw10 = metrics[(metrics.model_name == models[0]) & (metrics.stage == "S2") &
                            (metrics.K == 10) & (metrics.policy == "single")].iloc[0]
            raw20 = metrics[(metrics.model_name == models[0]) & (metrics.stage == "S2") &
                            (metrics.K == 20) & (metrics.policy == "single")].iloc[0]
            self.assertFalse(bool(raw10.raw_nearest_any_hit))
            self.assertTrue(bool(raw20.raw_nearest_any_hit))
            with gzip.open(output / "policy_confirmations.csv.gz", "rt", encoding="utf-8") as stream:
                episode_rows = list(csv.DictReader(stream))
            target_rows = [row for row in episode_rows if row["model_name"] == models[0] and
                           row["stage"] == "S2" and row["K"] == "20" and row["object_id"] == target]
            target_episodes = {row["episode_id"] for row in target_rows}
            self.assertEqual(len(target_episodes), 2,
                             f"chunk boundaries must not split same-time groups; audit={audit}; sample={episode_rows[:2]}")
            self.assertTrue(all(row["partial_replay"] == "true" for row in target_rows))
    

if __name__ == "__main__":
    unittest.main()
