from __future__ import annotations

import sys
import tempfile
import unittest
import zipfile
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import budget_a2


class CollectingWriter:
    def __init__(self):
        self.rows = []

    def writerow(self, row):
        self.rows.append(dict(row))


def make_replay(budgets=(1,), cooldowns=(0,), policies=None):
    decision_writer = CollectingWriter()
    sent_writer = CollectingWriter()
    strategies = policies or budget_a2._strategy_definitions(cooldowns)
    replay = budget_a2._CausalBudgetReplay(
        models=("m",), stage_pairs=(("m", "S2"),), top_ks=(10,),
        budgets=budgets, strategies=strategies, event_meta={}, targets={},
        signature="sig", decision_writer=decision_writer, sent_writer=sent_writer)
    return replay, decision_writer, sent_writer


class BudgetA2Tests(unittest.TestCase):
    def test_future_scores_cannot_change_past_alerts(self):
        t0 = budget_a2.pd.Timestamp("2026-08-01 00:00")
        original = [({"a": 1, "b": 2}, t0), ({"a": 1, "b": 2}, t0 + budget_a2.pd.Timedelta(minutes=15)),
                    ({"a": 1, "b": 2}, t0 + budget_a2.pd.Timedelta(minutes=30))]
        changed = [original[0], original[1], ({"b": 1, "a": 2}, original[2][1])]

        def run(slots):
            replay, decisions, _ = make_replay(budgets=(2,), cooldowns=(0,))
            for ranked, stamp in slots:
                replay.process_slot(stamp, {("m", "S2"): ranked})
            return [row for row in decisions.rows if row["decision_time"] <= t0 + budget_a2.pd.Timedelta(minutes=15)]

        self.assertEqual(run(original), run(changed))

    def test_same_time_priority_uses_rank_before_object_id(self):
        replay, decisions, sent = make_replay(budgets=(1,), cooldowns=(0,))
        stamp = budget_a2.pd.Timestamp("2026-08-01 00:00")
        replay.process_slot(stamp, {("m", "S2"): {"z-object": 1, "a-object": 2}})
        self.assertEqual(len(sent.rows), 1)
        self.assertEqual(sent.rows[0]["object_id"], "z-object")
        suppressed = [row for row in decisions.rows if row["decision_status"] == "budget_suppressed"]
        self.assertEqual([row["object_id"] for row in suppressed], ["a-object"])

    def test_two_consecutive_policy_confirms_at_second_point_only(self):
        replay, decisions, sent = make_replay(budgets=(10,), cooldowns=(0,))
        t0 = budget_a2.pd.Timestamp("2026-08-01 00:00")
        replay.process_slot(t0, {("m", "S2"): {"x": 1}})
        two = [row for row in decisions.rows if row["policy"] == "two_consecutive"]
        self.assertEqual(two, [])
        replay.process_slot(t0 + budget_a2.pd.Timedelta(minutes=15), {("m", "S2"): {"x": 1}})
        two = [row for row in decisions.rows if row["policy"] == "two_consecutive"]
        self.assertEqual(len(two), 1)
        self.assertEqual(two[0]["decision_time"], t0 + budget_a2.pd.Timedelta(minutes=15))
        self.assertEqual(two[0]["episode_points"], 2)

    def test_budget_resets_at_midnight_without_backfilling_same_episode(self):
        replay, decisions, sent = make_replay(budgets=(1,), cooldowns=(0,))
        t0 = budget_a2.pd.Timestamp("2026-08-01 23:45")
        replay.process_slot(t0, {("m", "S2"): {"a": 1, "b": 2}})
        replay.process_slot(t0 + budget_a2.pd.Timedelta(minutes=15),
                            {("m", "S2"): {"a": 1, "b": 2}})
        single_sent = [row for row in sent.rows if row["policy"] == "single"]
        self.assertEqual([row["object_id"] for row in single_sent], ["a"])
        self.assertTrue(any(row["object_id"] == "b" and row["decision_status"] == "budget_suppressed"
                            for row in decisions.rows))
        replay.process_slot(t0 + budget_a2.pd.Timedelta(minutes=30),
                            {("m", "S2"): {"a": 1, "b": 2}})
        single_sent = [row for row in sent.rows if row["policy"] == "single"]
        self.assertEqual(len(single_sent), 1)
        self.assertFalse(any(row["policy"] == "single" and
                             row["decision_time"].strftime("%Y-%m-%d") == "2026-08-02" and
                             row["object_id"] == "b" for row in decisions.rows))

    def test_cooldown_persists_across_days_from_actual_send(self):
        replay, decisions, sent = make_replay(cooldowns=(60,))
        t0 = budget_a2.pd.Timestamp("2026-08-01 23:45")
        replay.process_slot(t0, {("m", "S2"): {"x": 1}})
        replay.process_slot(t0 + budget_a2.pd.Timedelta(minutes=15), {("m", "S2"): {}})
        replay.process_slot(t0 + budget_a2.pd.Timedelta(minutes=30), {("m", "S2"): {"x": 1}})
        cooldown_rows = [row for row in decisions.rows
                         if row["policy"] == "single_cooldown_60m" and
                         row["decision_status"] == "cooldown_suppressed"]
        self.assertEqual(len(cooldown_rows), 1)
        self.assertEqual(cooldown_rows[0]["decision_time"].strftime("%Y-%m-%d"), "2026-08-02")
        self.assertEqual(len([row for row in sent.rows if row["policy"] == "single_cooldown_60m"]), 1)

    def test_missing_slot_breaks_two_point_episode(self):
        replay, decisions, _ = make_replay(cooldowns=(0,))
        t0 = budget_a2.pd.Timestamp("2026-08-01 00:00")
        replay.process_slot(t0, {("m", "S2"): {"x": 1}})
        replay.process_slot(t0 + budget_a2.pd.Timedelta(minutes=15), {("m", "S2"): None})
        replay.process_slot(t0 + budget_a2.pd.Timedelta(minutes=30), {("m", "S2"): {"x": 1}})
        self.assertFalse(any(row["policy"] == "two_consecutive" for row in decisions.rows))
        replay.process_slot(t0 + budget_a2.pd.Timedelta(minutes=45), {("m", "S2"): {"x": 1}})
        two = [row for row in decisions.rows if row["policy"] == "two_consecutive"]
        self.assertEqual(len(two), 1)
        self.assertEqual(two[0]["decision_time"], t0 + budget_a2.pd.Timedelta(minutes=45))

    def test_false_string_is_not_truthy(self):
        self.assertFalse(budget_a2.base_policy._truth("False"))
        self.assertFalse(budget_a2.base_policy._truth("0"))
        self.assertTrue(budget_a2.base_policy._truth("True"))

    def test_followup_score_schema_is_bound_and_unknown_schema_rejected(self):
        contract = {"schema": "splitter_followup_score_v1", "signature": "signed",
                    "model_hashes": {"model": "abc"}}
        pointer = {"signature": "signed"}
        audit = {"signature": "signed", "model_hashes": {"model": "abc"}}
        budget_a2._verify_score_binding(pointer, contract, audit)
        with self.assertRaisesRegex(ValueError, "signatures do not match"):
            budget_a2._verify_score_binding(pointer, contract, dict(audit, signature="other"))
        with self.assertRaisesRegex(ValueError, "Unsupported score_contract schema"):
            budget_a2._verify_score_binding(pointer, dict(contract, schema="unknown_v9"), audit)

    def test_unlimited_budget_accepts_none_and_zero_is_rejected(self):
        self.assertEqual(budget_a2._validate_budgets((None, 20)), ("unlimited", 20))
        self.assertEqual(budget_a2._validate_budgets(("unlimited", 20)), ("unlimited", 20))
        with self.assertRaisesRegex(ValueError, "budgets must be positive"):
            budget_a2._validate_budgets((0,))

    def test_either_summary_adds_layer_workload(self):
        state = {}
        for stage, sent, candidates, objects in (("S2", 3, 5, {"a", "b"}),
                                                  ("S3", 4, 8, {"b", "c"})):
            key = ("m", stage, 50, "single", 0, 20)
            state[key] = {"totals": defaultdict(int, {"sent_alerts": sent,
                                                        "candidate_confirmations": candidates,
                                                        "budget_suppressed": 2,
                                                        "cooldown_suppressed": 1}),
                          "monthly_sent_objects": objects}
        replay = type("Replay", (), {"state": state})()
        event_frame = budget_a2.pd.DataFrame([{
            "source_cohort": "formal84", "model_name": "m", "stage": "either", "K": 50,
            "policy": "single", "cooldown_minutes": 0, "daily_budget_per_layer": 20,
            "mapping_available": True, "raw_nearest_any_hit": False,
            "raw_nearest_all_mapped_hit": False, "source_mapped_objects": 2,
            "actual_sent_any_hit_in_OM_6h_window": False,
            "actual_sent_all_mapped_hit_in_OM_6h_window": False,
            "sent_active_any_in_window": False, "actual_sent_target_count_at_least_60m": 0,
            "actual_sent_target_count_at_least_120m": 0,
            "earliest_actual_sent_lead_minutes": None,
        }])
        result = budget_a2._summary_table(event_frame, replay, ("m",),
                                          (("m", "S2"), ("m", "S3")), (50,),
                                          ({"policy": "single", "cooldown_minutes": 0},),
                                          (20,), True).iloc[0]
        self.assertEqual(result.sent_alerts, 7)
        self.assertEqual(result.candidate_confirmations, 13)
        self.assertEqual(result.month_distinct_sent_objects, 3)

    def test_incomplete_source_package_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            archive_path = Path(directory) / "incomplete.zip"
            replay_dir = "sample/replay"
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("refit_202608_latest.json",
                                 '{"directory":"/remote/sample/replay","signature":"sig"}')
                archive.writestr(replay_dir + "/score_audit.json", '{"signature":"sig"}')
                archive.writestr(replay_dir + "/top50.csv.gz", "")
            with self.assertRaisesRegex(ValueError, "Required replay member not found"):
                budget_a2.run_policy(archive_path, Path(directory) / "out")


if __name__ == "__main__":
    unittest.main()
