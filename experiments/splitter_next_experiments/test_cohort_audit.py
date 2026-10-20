"""Tests for the read-only D1 cohort evaluability ledger."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

try:
    from . import cohort_audit
except ImportError:  # pragma: no cover - direct unittest invocation.
    import cohort_audit


REAL_REVIEW_ZIP = Path(os.environ.get(
    "SPLITTER_REVIEW_ZIP",
    "/Users/fosingchan/Downloads/run_splitter_model_validation_v1_review (1) (1).zip",
))


def _ledger_row(event_id, detected_time, mapped=1, status="rankable", **overrides):
    row = {
        "event_id": event_id,
        "detected_time": detected_time,
        "reference_no": event_id,
        "month": "2026-08",
        "mapping_status": None,
        "confirmed_pons_json": "[]" if mapped == 0 else '["PON-1"]',
        "mapped_target_objects": mapped,
        "complete_stage_mapping": True,
        "review_reasons": None,
        "status": status,
        "decision_time": "2026-08-01 00:00:00",
    }
    row.update(overrides)
    return row


def _metric_row(event_id, detected_time, stage="S2", mapped=1, scored=1, observed=1,
                anchor=True, validation=True, hit=False, rank=60, **overrides):
    row = {
        "event_id": event_id,
        "reference_no": event_id,
        "detected_time": detected_time,
        "decision_time": "2026-08-01 00:00:00",
        "model_name": "selected_preaug",
        "board": "all_objects",
        "scope": "all_objects",
        "stage": stage,
        "mapped_objects": mapped,
        "scored_objects": scored,
        "primary_anchor_committed": anchor,
        "affected_observed_objects": observed,
        "event_best_rank": rank,
        "validation_complete": validation,
        "all_source_event": True,
        "fault_cluster_id": event_id,
        "ledger_status": "rankable" if mapped else "unresolved_label_or_topology",
        "evaluation_status": "scored" if mapped else "unresolved_label_or_topology",
        "any_hit_top50": hit,
    }
    row.update(overrides)
    return row


class AuditFixture:
    def __init__(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="cohort-audit-test-")
        self.root = Path(self._tmp.name)
        self.source = self.root / "source"
        self.output = self.root / "output"
        self.source.mkdir()
        self.replay = "replays/refit_202608/test-signature"
        (self.source / self.replay).mkdir(parents=True)
        (self.source / self.replay / "score_audit.json").write_text("{}", encoding="utf-8")
        (self.source / "refit_202608_latest.json").write_text(json.dumps({
            "directory": "/remote/server/run_splitter_model_validation_v1/" + self.replay,
            "signature": "fixture-signature",
            "token": "refit",
            "month": "202608",
        }), encoding="utf-8")
        self.ledger_rows = []
        self.metric_rows = []
        self._write()

    def _write(self):
        pd.DataFrame(self.ledger_rows).to_csv(self.source / "source_om_ledger.csv", index=False)
        pd.DataFrame(self.metric_rows).to_csv(
            self.source / self.replay / "event_metrics.csv", index=False)

    def add_event(self, event_id, detected_time, mapped=1, metrics=None, **ledger_overrides):
        self.ledger_rows.append(_ledger_row(event_id, detected_time, mapped,
                                            **ledger_overrides))
        self.metric_rows.extend(metrics if metrics is not None else [
            _metric_row(event_id, detected_time, stage="S2", mapped=mapped,
                        scored=mapped, observed=mapped, rank=60 if mapped else None),
            _metric_row(event_id, detected_time, stage="S3", mapped=0, scored=0,
                        observed=0, rank=None),
        ])
        self._write()

    def close(self):
        self._tmp.cleanup()


class CohortAuditTests(unittest.TestCase):
    def setUp(self):
        self.fixture = AuditFixture()

    def tearDown(self):
        self.fixture.close()

    def _run(self):
        return cohort_audit.run_audit(self.fixture.source, self.fixture.output)

    def _cohort(self):
        return pd.read_csv(self.fixture.output / "source_event_cohort.csv")

    def test_missing_identity_or_unparseable_source_date_cannot_disappear(self):
        self.fixture.add_event("valid", "2026-08-04 12:30:00")
        self.fixture.ledger_rows[0]["event_id"] = None
        self.fixture._write()
        with self.assertRaisesRegex(ValueError,"Missing event_id"):
            self._run()
        self.fixture.ledger_rows[0]["event_id"] = "valid"
        self.fixture.ledger_rows[0]["detected_time"] = "unparseable"
        self.fixture._write()
        with self.assertRaisesRegex(ValueError,"Invalid detected_time"):
            self._run()

    def test_two_layer_aggregation_does_not_call_zero_target_layer_unresolved(self):
        event_id = "EV-two-stage"
        detected = "2026-08-04 12:30:00"
        self.fixture.add_event(event_id, detected, mapped=1, metrics=[
            _metric_row(event_id, detected, stage="S2", mapped=0, scored=0,
                        observed=0, rank=None),
            _metric_row(event_id, detected, stage="S3", mapped=1, scored=1,
                        observed=1, rank=60),
        ])
        self._run()
        row = self._cohort().iloc[0]
        details = pd.read_csv(self.fixture.output / "formal_event_details.csv")
        self.assertEqual(row.cohort_classification, "observed_missed")
        self.assertEqual(row.mapped_objects_total, 1)
        self.assertEqual(row.formal_layers, "S2|S3")
        self.assertEqual(len(details), 2)
        self.assertEqual(row.status, "rankable")
        self.assertEqual(row.review_status, "待核查")

    def test_85_source_events_keep_first_day_boundary_outside_84_formal_events(self):
        for index in range(85):
            event_id = f"EV-{index:03d}"
            detected = ("2026-08-01 14:15:00" if index == 0
                        else f"2026-08-{2 + (index % 28):02d} 12:15:00")
            if index == 0:
                self.fixture.add_event(event_id, detected, mapped=2, status="rankable",
                                       metrics=[])
            else:
                self.fixture.add_event(event_id, detected, mapped=0,
                                       status="unresolved_label_or_topology")
        self._run()
        audit = json.loads((self.fixture.output / "cohort_audit.json").read_text())
        cohort = self._cohort()
        boundary = cohort[cohort.cohort_classification == "boundary_or_not_evaluated"]
        self.assertEqual(audit["denominators"], {"full": 85, "formal": 84})
        self.assertEqual(len(boundary), 1)
        self.assertEqual(boundary.iloc[0].event_id, "EV-000")
        self.assertEqual(boundary.iloc[0].status, "rankable")
        self.assertEqual(boundary.iloc[0].mapped_target_objects, 2)
        self.assertEqual(audit["mapped_counts"]["full_mapped_events"], 1)
        self.assertEqual(audit["mapped_counts"]["formal_mapped_events"], 0)
        self.assertEqual(len(pd.read_csv(self.fixture.output / "boundary_review_queue.csv")), 1)

    def test_complete_no_observation_is_separate_from_unscored_target(self):
        noobs_id, unknown_id = "EV-noobs", "EV-unscored"
        noobs_time, unknown_time = "2026-08-07 09:00:00", "2026-08-07 10:00:00"
        self.fixture.add_event(noobs_id, noobs_time, mapped=1, metrics=[
            _metric_row(noobs_id, noobs_time, stage="S3", mapped=1, scored=1,
                        observed=0, rank=400),
        ])
        self.fixture.add_event(unknown_id, unknown_time, mapped=1, metrics=[
            _metric_row(unknown_id, unknown_time, stage="S2", mapped=1, scored=0,
                        observed=0, rank=None),
        ])
        self._run()
        result = self._cohort().set_index("event_id")
        self.assertEqual(result.loc[noobs_id, "cohort_classification"], "no_observation")
        self.assertEqual(result.loc[unknown_id, "cohort_classification"], "unknown_observation")
        queue = pd.read_csv(self.fixture.output / "no_observation_review_queue.csv")
        self.assertEqual(queue.event_id.tolist(), [noobs_id])
        self.assertTrue(queue.review_status.eq("待核查").all())

    def test_unknown_observation_stays_unknown_across_events_and_layers(self):
        known_id, unknown_id, mixed_id = "EV-known-noobs", "EV-unknown-observation", "EV-mixed"
        known_time = "2026-08-07 11:00:00"
        unknown_time = "2026-08-07 12:00:00"
        mixed_time = "2026-08-07 13:00:00"
        self.fixture.add_event(known_id, known_time, mapped=1, metrics=[
            _metric_row(known_id, known_time, stage="S2", mapped=1, scored=1,
                        observed=0, rank=80),
        ])
        self.fixture.add_event(unknown_id, unknown_time, mapped=1, metrics=[
            _metric_row(unknown_id, unknown_time, stage="S2", mapped=1, scored=1,
                        observed=None, rank=80),
        ])
        self.fixture.add_event(mixed_id, mixed_time, mapped=2, metrics=[
            _metric_row(mixed_id, mixed_time, stage="S2", mapped=1, scored=1,
                        observed=0, rank=80),
            _metric_row(mixed_id, mixed_time, stage="S3", mapped=1, scored=1,
                        observed=None, rank=80),
        ])
        self._run()
        result = self._cohort().set_index("event_id")
        self.assertEqual(result.loc[known_id, "cohort_classification"], "no_observation")
        self.assertEqual(result.loc[unknown_id, "cohort_classification"],
                         "unknown_observation")
        self.assertEqual(result.loc[mixed_id, "cohort_classification"],
                         "unknown_observation")
        self.assertTrue(bool(result.loc[known_id, "affected_observed_count_complete"]))
        self.assertFalse(bool(result.loc[unknown_id, "affected_observed_count_complete"]))
        self.assertFalse(bool(result.loc[mixed_id, "affected_observed_count_complete"]))
        queue = pd.read_csv(self.fixture.output / "no_observation_review_queue.csv")
        self.assertEqual(queue.event_id.tolist(), [known_id])

    def test_global_validation_flag_is_separate_from_event_anchor_and_observation(self):
        event_id, detected = "EV-partial-replay-local-score", "2026-08-08 09:30:00"
        self.fixture.add_event(event_id, detected, mapped=1, metrics=[
            _metric_row(event_id, detected, stage="S2", mapped=1, scored=1,
                        observed=1, anchor=True, validation=False, rank=90),
        ])
        self._run()
        row = self._cohort().iloc[0]
        details = pd.read_csv(self.fixture.output / "formal_event_details.csv")
        self.assertEqual(row.cohort_classification, "observed_missed")
        self.assertTrue(bool(row.anchors_complete))
        self.assertFalse(bool(row.event_validation_complete))
        self.assertFalse(bool(details.iloc[0].validation_complete))
        self.assertFalse(bool(details.iloc[0].event_validation_complete))

    def test_string_false_is_not_truthy(self):
        event_id = "EV-false-string"
        detected = "2026-08-09 12:00:00"
        self.fixture.add_event(event_id, detected, mapped=1, metrics=[
            _metric_row(event_id, detected, stage="S2", mapped=1, scored=1,
                        observed=1, hit="False", rank=60),
            _metric_row(event_id, detected, stage="S3", mapped=0, scored=0,
                        observed=0, hit="False ", rank=None),
        ])
        self.assertIs(cohort_audit._strict_bool("False", "test"), False)
        self._run()
        row = self._cohort().iloc[0]
        self.assertFalse(bool(row.has_top50_hit))
        self.assertEqual(row.cohort_classification, "observed_missed")

    def test_duplicate_layer_timestamp_and_invalid_counts_are_rejected(self):
        event_id, detected = "EV-invalid", "2026-08-11 12:00:00"
        first = _metric_row(event_id, detected, stage="S2", mapped=1, scored=1,
                            observed=1, rank=60)
        second = dict(first)
        with self.subTest("duplicate event-layer"):
            self.fixture.add_event(event_id, detected, mapped=1, metrics=[first, second])
            with self.assertRaisesRegex(ValueError, "Duplicate event_id/stage"):
                self._run()

        self.fixture.close()
        self.setUp()
        with self.subTest("inconsistent detected_time"):
            self.fixture.add_event(event_id, detected, mapped=2, metrics=[
                _metric_row(event_id, detected, stage="S2", mapped=1, scored=1,
                            observed=1, rank=60),
                _metric_row(event_id, "2026-08-11 12:15:00", stage="S3", mapped=1,
                            scored=1, observed=1, rank=60),
            ])
            with self.assertRaisesRegex(ValueError, "Inconsistent detected_time"):
                self._run()

        self.fixture.close()
        self.setUp()
        with self.subTest("negative count"):
            self.fixture.add_event(event_id, detected, mapped=1, metrics=[
                _metric_row(event_id, detected, stage="S2", mapped=1, scored=-1,
                            observed=0, rank=None),
            ])
            with self.assertRaisesRegex(ValueError, "Negative count"):
                self._run()

        self.fixture.close()
        self.setUp()
        with self.subTest("hit without score"):
            self.fixture.add_event(event_id, detected, mapped=1, metrics=[
                _metric_row(event_id, detected, stage="S2", mapped=1, scored=0,
                            observed=1, hit=True, rank=4),
            ])
            with self.assertRaisesRegex(ValueError, "Hit without a scored rank"):
                self._run()

    def test_same_input_reruns_and_changed_input_is_refused(self):
        event_id, detected = "EV-freeze", "2026-08-12 12:00:00"
        self.fixture.add_event(event_id, detected, mapped=1)
        first = self._run()
        first_hashes = json.loads((first / "cohort_audit.json").read_text())["input_hashes"]
        second = self._run()
        second_audit = json.loads((second / "cohort_audit.json").read_text())
        self.assertEqual(first_hashes, second_audit["input_hashes"])
        before = pd.read_csv(self.fixture.source / self.fixture.replay / "event_metrics.csv")
        before.loc[0, "event_best_rank"] = 61
        before.to_csv(self.fixture.source / self.fixture.replay / "event_metrics.csv", index=False)
        with self.assertRaisesRegex(ValueError, "Inputs or rules changed"):
            self._run()

    @unittest.skipUnless(REAL_REVIEW_ZIP.is_file(), "August review ZIP is unavailable")
    def test_real_review_zip_matches_august_audit_totals(self):
        source_stat = REAL_REVIEW_ZIP.stat()
        with tempfile.TemporaryDirectory(prefix="cohort-real-zip-") as temp:
            output = Path(temp) / "audit"
            cohort_audit.run_audit(REAL_REVIEW_ZIP, output)
            audit = json.loads((output / "cohort_audit.json").read_text())
        self.assertEqual(audit["denominators"], {"full": 85, "formal": 84})
        self.assertEqual(audit["classification_counts"]["full"], {
            "hit": 36,
            "unresolved": 20,
            "missing_anchor": 0,
            "no_observation": 7,
            "observed_missed": 21,
            "unknown_observation": 0,
            "boundary_or_not_evaluated": 1,
        })
        self.assertEqual(audit["mapped_counts"]["full_mapped_events"], 65)
        self.assertEqual(audit["mapped_counts"]["formal_mapped_events"], 64)
        self.assertEqual(REAL_REVIEW_ZIP.stat().st_size, source_stat.st_size)
        self.assertEqual(REAL_REVIEW_ZIP.stat().st_mtime_ns, source_stat.st_mtime_ns)


if __name__ == "__main__":
    unittest.main()
