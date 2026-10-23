"""Focused tests for D2 audit semantics and resumable cohort helpers."""
from __future__ import annotations

import json
import tempfile
import unittest
import zipfile
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

try:
    from . import signal_d2
except ImportError:  # pragma: no cover - direct unittest invocation
    import signal_d2


class _FakePipeline:
    classes_ = np.array([0, 1])

    def predict_proba(self, frame):
        score = np.clip(frame["negative_delta"].to_numpy(dtype=float) + 3.0, 0, 1)
        return np.column_stack([1 - score, score])


class _ReversedClassPipeline:
    classes_ = np.array([1, 0])

    def predict_proba(self, frame):
        positive = np.full(len(frame), 0.8)
        return np.column_stack([positive, 1 - positive])


class _FakeRuntimeCommon:
    def __init__(self, cache_root):
        self.cache_root = Path(cache_root)
        self.FEATURES = _FakeAvailabilityFeatures()

    def window_status(self, _source_run, anchor):
        times = pd.date_range(pd.Timestamp(anchor) - pd.Timedelta(hours=24),
                              pd.Timestamp(anchor) - pd.Timedelta(minutes=15), freq="15min")
        stamps = {}
        for day in sorted(set(times.strftime("%Y-%m-%d"))):
            folder = self.cache_root / day
            files = {}
            for filename in ("offline.npy", "present.npy"):
                stat = (folder / filename).stat()
                files[filename] = (int(stat.st_size), int(stat.st_mtime_ns))
            stamps[day] = dict(folder=str(folder.resolve()), files=files)
        return "ready", [], stamps


class _FakeAvailabilityFeatures:
    def iter_features(self, offline, present, groups, batch_size=2048):
        rows = []
        for group in groups:
            affected = np.asarray(group["affected"], dtype=np.int64)
            observed = np.asarray(group["controls"], dtype=np.int64)
            rows.append(dict(
                object_id=group["object_id"], stage=group["stage"], pon_key=group["pon_key"],
                splitter_core_id=group["splitter_core_id"], affected_onus=len(affected),
                control_onus=len(observed), affected_observed_24h=int(present[affected].sum()),
                negative_delta=float(offline[affected].mean()),
                coverage_mask=float(present[affected].mean())))
        return [pd.DataFrame(rows)]


class D2Fixture:
    def __init__(self, root):
        self.root = Path(root)
        self.source = self.root / "source"
        self.output = self.root / "output"
        self.replay = self.source / "scores" / "month" / "fixture"
        self.replay.mkdir(parents=True)
        self.models = ["selected", "s3_mlp", "s3_counter_lr"]
        pointer = dict(directory="/remote/run/scores/month/fixture", signature="sig-85-84",
                       month="202608")
        (self.source / "m1_month_latest.json").write_text(json.dumps(pointer), encoding="utf-8")
        model_stages = {model: ["S3"] for model in self.models}
        score_contract = dict(schema="splitter_followup_score_v1", signature="sig-85-84",
                              month="202608", model_stages=model_stages,
                              model_hashes={"model-set": "model-sha"})
        score_audit = dict(signature="sig-85-84", model_hashes={"model-set": "model-sha"},
                           models=self.models, complete=True)
        (self.replay / "score_contract.json").write_text(json.dumps(score_contract), encoding="utf-8")
        (self.replay / "score_audit.json").write_text(json.dumps(score_audit), encoding="utf-8")

        ledger = []
        cohort = []
        calendar_metrics = []
        formal_metrics = []
        targets = []
        for index in range(85):
            event_id = f"EV-{index:03d}"
            detected = f"2026-08-{1 + index // 3:02d} {index % 24:02d}:15:00"
            is_formal = index != 0
            ledger.append(dict(event_id=event_id, reference_no=f"8/{index + 1}",
                               detected_time=detected, month="202608",
                               event_description=f"Raw OM description {index}"))
            cohort.append(dict(event_id=event_id, formal_eligible="True" if is_formal else "False"))
            mapped = 1 if index in {0, 1, 2, 3} else 0
            decision = (pd.Timestamp(detected).floor("15min") -
                        (pd.Timedelta(minutes=15) if pd.Timestamp(detected).minute % 15 == 0
                         else pd.Timedelta(0)))
            for model in self.models:
                if index == 0:
                    rank, observed, anchor = 30, 1, "True"
                elif index == 1:
                    rank = 40 if model == "s3_mlp" else 60
                    observed, anchor = 1, "True"
                elif index == 2:
                    rank, observed, anchor = 700, 0, "True"
                elif index == 3:
                    rank, observed, anchor = 400, 0, "False"
                else:
                    rank, observed, anchor = np.nan, 0, "True"
                hit = bool(mapped and rank <= 50) if not pd.isna(rank) else False
                row = dict(event_id=event_id, reference_no=f"8/{index + 1}",
                           detected_time=detected, decision_time=str(decision),
                           model_name=model, board="all_objects", stage="S3",
                           mapped_objects=mapped, scored_objects=mapped,
                           primary_anchor_committed=anchor,
                           affected_observed_objects=observed if mapped else 0,
                           event_best_rank=rank, any_hit_top50=str(hit))
                calendar_metrics.append(row)
                if is_formal:
                    formal_metrics.append(row)
                if mapped:
                    targets.append(dict(event_id=event_id, reference_no=f"8/{index + 1}",
                                        detected_time=detected, decision_time=str(decision),
                                        event_decision_time=str(decision), model_name=model,
                                        board="all_objects", stage="S3",
                                        object_id=f"OBJ-{index:03d}", pon_key="PON-1",
                                        splitter_core_id=f"SPL-{index:03d}",
                                        affected_onus=5, control_onus=10,
                                        affected_observed_24h=observed, risk_score=0.3,
                                        rank=rank, universe_size=1000,
                                        is_primary_decision="True"))
        pd.DataFrame(ledger).to_csv(self.source / "source_om_ledger.csv", index=False)
        pd.DataFrame(cohort).to_csv(self.replay / "source_cohort.csv", index=False)
        pd.DataFrame(calendar_metrics).to_csv(self.replay / "calendar_event_metrics.csv", index=False)
        pd.DataFrame(formal_metrics).to_csv(self.replay / "event_metrics.csv", index=False)
        pd.DataFrame(targets).to_csv(self.replay / "target_trajectories.csv.gz",
                                     index=False, compression="gzip")

    def zip_source(self):
        archive = self.root / "review.zip"
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for path in self.source.rglob("*"):
                if path.is_file():
                    zf.write(path, path.relative_to(self.source).as_posix())
        return archive


class D2SignalTests(unittest.TestCase):
    def test_stage_only_model_is_not_counted_as_an_identity_failure_for_other_stage(self):
        with tempfile.TemporaryDirectory() as raw:
            fixture=D2Fixture(raw)
            data=signal_d2._validate_inputs(signal_d2._read_source(fixture.source,"202608"),"202608")
            data["score_contract"]["model_stages"]["selected"]=["S2","S3"]
            row=data["metrics"].loc[data["metrics"].event_id.eq("EV-004") & data["metrics"].model_name.eq("selected")].iloc[0].copy()
            row["stage"]="S2"
            row["d2_mapped_objects"]=row["d2_scored_objects"]=row["d2_observed"]=1
            row["d2_anchor"]=True;row["d2_rank"]=60.;row["d2_hit"]=False
            data["metrics"]=pd.concat([data["metrics"],pd.DataFrame([row])],ignore_index=True)
            audit,summary=signal_d2._event_tables(data)
            other=audit[audit.event_id.eq("EV-004") & audit.model_name.eq("s3_mlp")].iloc[0]
            self.assertEqual(other.classification,"not_applicable_stage")
            self.assertEqual(other.d2_source_mapped_stages,"S2")
            self.assertFalse(other.d2_model_covers_all_mapped_stages)
            base=audit[audit.event_id.eq("EV-004") & audit.model_name.eq("selected")].iloc[0]
            self.assertEqual(base.classification,"observed_missed")
            self.assertEqual(summary.loc[summary.model_name.eq("s3_mlp"),"formal_not_applicable_stage"].iloc[0],1)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="signal-d2-test-")
        self.fixture = D2Fixture(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_independent_model_classification_preserves_85_84_and_string_false(self):
        signal_d2.run_audit(self.fixture.source, self.fixture.output, workers=1)
        audit = json.loads((self.fixture.output / "d2_audit.json").read_text())
        self.assertEqual(audit["calendar_events"], 85)
        self.assertEqual(audit["formal_events"], 84)
        events = pd.read_csv(self.fixture.output / "source_event_model_audit.csv",
                             dtype={"event_id": str})
        by_key = events.set_index(["event_id", "model_name"])
        self.assertEqual(by_key.loc[("EV-001", "selected"), "classification"],
                         "observed_missed")
        self.assertEqual(by_key.loc[("EV-001", "s3_mlp"), "classification"], "hit")
        self.assertEqual(by_key.loc[("EV-002", "selected"), "classification"],
                         "no_observation")
        self.assertEqual(by_key.loc[("EV-003", "selected"), "classification"],
                         "missing_anchor")
        self.assertEqual(by_key.loc[("EV-000", "selected"), "classification"],
                         "boundary_or_not_evaluated")
        self.assertEqual(by_key.loc[("EV-000", "selected"), "calendar_model_classification"],
                         "hit")
        complement = pd.read_csv(self.fixture.output / "lr_mlp_complementarity.csv")
        self.assertEqual(set(complement.comparison_kind), {
            "champion_availability_lr_vs_mlp", "counter_lr_vs_mlp"})

    def test_review_zip_source_is_read_without_extraction(self):
        output = Path(self.temp.name) / "zip-output"
        signal_d2.run_audit(self.fixture.zip_source(), output, workers=1)
        self.assertTrue((output / "identity_repair_template.csv").is_file())
        self.assertEqual(json.loads((output / "d2_audit.json").read_text())["formal_events"], 84)

    def test_reusing_output_with_changed_settings_is_rejected(self):
        signal_d2.run_audit(self.fixture.source, self.fixture.output, seed=101, workers=1)
        with self.assertRaisesRegex(ValueError, "Inputs or rules changed"):
            signal_d2.run_audit(self.fixture.source, self.fixture.output, seed=102, workers=1)

    def test_server_output_protects_underlying_source_and_caches_before_writing(self):
        raw_source = Path(self.temp.name) / "raw-source"
        output = raw_source / "cache" / "d2-output"
        server_data = {"original": {"source": str(raw_source)}}
        with self.assertRaisesRegex(ValueError, "outside the read-only source tree"):
            signal_d2._protect_server_output_paths(
                output, server_data, source_run=Path(self.temp.name) / "validation-run",
                legacy_dir=Path(self.temp.name) / "legacy",
                m1_run=Path(self.temp.name) / "m1", next_dir=Path(self.temp.name) / "next")
        self.assertFalse(output.exists())

        # run_audit resolves the underlying source before its first output write.
        with patch.object(signal_d2.runtime_bridge, "server_context", return_value=server_data):
            with self.assertRaisesRegex(ValueError, "outside the read-only source tree"):
                signal_d2.run_audit(
                    self.fixture.source, output,
                    source_run=Path(self.temp.name) / "validation-run",
                    legacy_dir=Path(self.temp.name) / "legacy",
                    m1_run=Path(self.temp.name) / "m1",
                    next_dir=Path(self.temp.name) / "next", workers=1)
        self.assertFalse(output.exists())

    def test_server_run_integrates_links_features_scoring_checkpoints_and_curve_output(self):
        # Make the first formal OM unmapped so limit_events must advance to
        # the first two mapped formal targets, while leaving the full ledger.
        for filename in ("calendar_event_metrics.csv", "event_metrics.csv"):
            path = self.fixture.replay / filename
            metrics = pd.read_csv(path, dtype={"event_id": str})
            mask = metrics.event_id.eq("EV-001")
            metrics.loc[mask, "mapped_objects"] = 0
            metrics.loc[mask, "scored_objects"] = 0
            metrics.loc[mask, "affected_observed_objects"] = 0
            metrics.loc[mask, "event_best_rank"] = np.nan
            metrics.loc[mask, "any_hit_top50"] = False
            metrics.to_csv(path, index=False)

        contract_path = self.fixture.replay / "score_contract.json"
        contract = json.loads(contract_path.read_text())
        contract["schema"] = signal_d2.M1_SOURCE_SCHEMA
        contract_path.write_text(json.dumps(contract), encoding="utf-8")
        audit_path = self.fixture.replay / "score_audit.json"
        audit = json.loads(audit_path.read_text())
        audit["schema"] = signal_d2.M1_SOURCE_SCHEMA
        audit_path.write_text(json.dumps(audit), encoding="utf-8")

        trajectories_path = self.fixture.replay / "target_trajectories.csv.gz"
        trajectories = pd.read_csv(trajectories_path, dtype={"event_id": str, "object_id": str})
        trajectories = trajectories[trajectories.event_id.ne("EV-001")].copy()
        for event_id, pon_key in (("EV-002", "PON-2"), ("EV-003", "PON-3")):
            mask = trajectories.event_id.eq(event_id)
            trajectories.loc[mask, "pon_key"] = pon_key
            trajectories.loc[mask, "splitter_core_id"] = "SPL-" + event_id[-3:]
        trajectories.to_csv(trajectories_path, index=False, compression="gzip")

        mapped = trajectories[trajectories.event_id.isin(["EV-002", "EV-003"])].drop_duplicates(
            ["event_id", "stage", "object_id"])[
                ["event_id", "object_id", "stage", "pon_key", "splitter_core_id",
                 "detected_time", "decision_time"]].copy()
        candidates = []
        target_to_background = {}
        for index, target_row in enumerate(mapped.to_dict("records")):
            event_number = int(target_row["event_id"][-3:])
            pon = target_row["pon_key"]
            target = dict(object_id=target_row["object_id"], stage=target_row["stage"],
                          pon_key=pon, splitter_core_id=target_row["splitter_core_id"],
                          affected=[index * 4], controls=[index * 4 + 1],
                          affected_onus=1, control_onus=1, affected_observed_24h=1,
                          feature_marker="target-metadata-" + target_row["event_id"])
            background_id = f"BG-{event_number}"
            background = dict(object_id=background_id, stage=target_row["stage"],
                              pon_key=pon, splitter_core_id=f"SPL-BG-{event_number}",
                              affected=[index * 4 + 2], controls=[index * 4 + 3],
                              affected_onus=1, control_onus=1, affected_observed_24h=1,
                              feature_marker="background-metadata-" + target_row["event_id"])
            candidates.extend([target, background])
            target_to_background[target["object_id"]] = background_id

        pipelines = {
            "selected": _FakePipeline(),
            "s3_mlp": _ReversedClassPipeline(),
            "s3_counter_lr": _FakePipeline(),
        }
        models = {
            name: {"S3": {"columns": ["negative_delta", "coverage_mask"],
                           "pipeline": pipeline, "feature_group": "availability"}}
            for name, pipeline in pipelines.items()
        }
        raw_source = Path(self.temp.name) / "raw-cache-source"
        cache_root = Path(self.temp.name) / "synthetic-cache"
        for day in ("2026-07-30", "2026-07-31", "2026-08-01", "2026-08-02"):
            folder = cache_root / day
            folder.mkdir(parents=True, exist_ok=True)
            np.save(folder / "offline.npy", np.full((16, 96), -2.5, dtype=np.float32))
            np.save(folder / "present.npy", np.ones((16, 96), dtype=np.uint8))
        runtime_common = _FakeRuntimeCommon(cache_root)
        server_data = dict(
            source_run=str(Path(self.temp.name) / "validation-run"),
            original={"source": str(raw_source), "n_onus": 16, "batch_size": 64},
            keys=pd.DataFrame({"onu_key": [f"ONU-{index}" for index in range(16)]}),
            candidates=candidates, mapped=mapped, models=models,
            fit={"model_sha256": "model-sha"},
            m1_contract={"model_sha256": "model-sha"},
            runtime=SimpleNamespace(common=runtime_common))

        output = Path(self.temp.name) / "server-output"
        lock_state = {"depth": 0, "entries": 0}
        observed_groups = []
        checkpoint_anchors = []
        real_writer_lock = signal_d2.common.writer_lock
        real_feature_rows = signal_d2.runtime_bridge.feature_rows
        real_write_checkpoint = signal_d2._write_checkpoint

        @contextmanager
        def tracked_writer_lock(path):
            lock_state["entries"] += 1
            with real_writer_lock(path):
                lock_state["depth"] += 1
                try:
                    yield
                finally:
                    lock_state["depth"] -= 1

        def fake_feature_rows(_server, anchor, groups, batch_size):
            self.assertEqual(lock_state["depth"], 1)
            self.assertTrue((output / "d2_server_contract.json").is_file())
            self.assertEqual(batch_size, 64)
            for group in groups:
                for column in ("stage", "pon_key", "splitter_core_id", "feature_marker",
                               "affected", "controls"):
                    self.assertIn(column, group)
                observed_groups.append(dict(group))
            return real_feature_rows(_server, anchor, groups, batch_size=batch_size)

        def checked_write_checkpoint(*args, **kwargs):
            self.assertEqual(lock_state["depth"], 1)
            checkpoint_anchors.append(str(pd.Timestamp(args[2])))
            return real_write_checkpoint(*args, **kwargs)

        with patch.object(signal_d2.runtime_bridge, "server_context", return_value=server_data), \
             patch.object(signal_d2.runtime_bridge, "feature_rows", side_effect=fake_feature_rows), \
             patch.object(signal_d2.common, "writer_lock", side_effect=tracked_writer_lock), \
             patch.object(signal_d2, "_write_checkpoint", side_effect=checked_write_checkpoint):
            signal_d2.run_audit(
                self.fixture.source, output,
                source_run=Path(self.temp.name) / "validation-run",
                legacy_dir=Path(self.temp.name) / "legacy",
                m1_run=Path(self.temp.name) / "m1-run",
                next_dir=Path(self.temp.name) / "next", controls_per_target=1,
                limit_events=2, workers=2)

        self.assertEqual(lock_state, {"depth": 0, "entries": 1})
        self.assertTrue(observed_groups)
        self.assertTrue(checkpoint_anchors)
        target_groups = [group for group in observed_groups if group["object_id"] in {"OBJ-002", "OBJ-003"}]
        self.assertTrue(target_groups)
        self.assertTrue(all(group["feature_marker"].startswith("target-metadata-")
                            for group in target_groups))
        self.assertTrue(any(group["object_id"] in set(target_to_background.values())
                            for group in observed_groups))

        audit = json.loads((output / "d2_audit.json").read_text())
        self.assertEqual((audit["calendar_events"], audit["formal_events"]), (85, 84))
        server_run = json.loads((output / "d2_server_run.json").read_text())
        self.assertEqual(server_run["target_events"], 2)
        self.assertTrue(server_run["partial"])
        self.assertTrue(server_run["source_model_hash_match"])
        server_contract = json.loads((output / "d2_server_contract.json").read_text())
        self.assertEqual(server_run["signature"], server_contract["signature"])

        window_audit = pd.read_csv(output / "d2_server_window_audit.csv", dtype={"event_id": str})
        unmapped = window_audit[window_audit.event_id.eq("EV-001")].iloc[0]
        self.assertEqual(unmapped.status, "no_mapped_target")
        selected_event_ids = set(window_audit.loc[window_audit.selected.astype(bool), "event_id"])
        self.assertEqual(selected_event_ids, {"EV-002", "EV-003"})

        features = pd.read_csv(output / "d2_cohort_features.csv.gz")
        self.assertTrue((features.negative_delta < 0).all())
        self.assertTrue(np.allclose(features.cohort_score__s3_mlp, 0.8))
        checkpoints = list((output / "checkpoints").glob("*.json"))
        self.assertEqual(len(checkpoints), server_run["unique_anchors"])
        self.assertEqual(len(checkpoint_anchors), server_run["unique_anchors"])

        curve = pd.read_csv(output / "d2_availability_curve_summary.csv.gz")
        self.assertIn("full_network_rank", curve)
        target_curve = curve[(curve.role == "target") & (curve.object_id == curve.target_object_id) &
                             (curve.model_name == "s3_mlp") & curve.full_network_rank.notna()]
        self.assertTrue(set(target_curve.full_network_rank.astype(int)) >= {400, 700})
        self.assertTrue(np.allclose(target_curve.cohort_risk_score, 0.8))

        mismatched_output = Path(self.temp.name) / "mismatched-model-output"
        mismatched_server = dict(server_data, fit={"model_sha256": "different-model-sha"})
        with patch.object(signal_d2.runtime_bridge, "server_context", return_value=mismatched_server):
            with self.assertRaisesRegex(ValueError, "refusing mixed-model ranks"):
                signal_d2.run_audit(
                    self.fixture.source, mismatched_output,
                    source_run=Path(self.temp.name) / "validation-run",
                    legacy_dir=Path(self.temp.name) / "legacy",
                    m1_run=Path(self.temp.name) / "m1-run",
                    next_dir=Path(self.temp.name) / "next", limit_events=2, workers=1)
        self.assertFalse(mismatched_output.exists())

    def test_deterministic_background_sampling_ignores_order_and_scores(self):
        candidates = [dict(object_id="T", stage="S3", pon_key="P", affected=[1], controls=[2])]
        candidates.extend(dict(object_id=f"B{i}", stage="S3", pon_key="P",
                               affected=[i + 10], controls=[i + 20]) for i in range(8))
        mapped = pd.DataFrame([dict(event_id="neighbor", object_id="B3",
                                    detected_time="2026-08-01 10:15:00")])
        first = signal_d2._choose_background("target-event", candidates[0],
                                              "2026-08-01 10:00:00", candidates,
                                              mapped, 3, 42)
        second = signal_d2._choose_background("target-event", candidates[0],
                                               "2026-08-01 10:00:00", list(reversed(candidates)),
                                               mapped, 3, 42)
        self.assertEqual(first, second)
        self.assertNotIn("B3", first)

    def test_six_hour_curve_is_pre_om_and_negative_availability_values_survive_scoring(self):
        anchors = signal_d2._anchor_plan("2026-08-01 14:15:00", "2026-08-01 14:00:00")
        self.assertEqual(len(anchors), 24)
        self.assertEqual(anchors[0], pd.Timestamp("2026-08-01 08:15:00"))
        self.assertEqual(anchors[-1], pd.Timestamp("2026-08-01 14:00:00"))
        self.assertTrue(all(anchor < pd.Timestamp("2026-08-01 14:15:00") for anchor in anchors))
        self.assertTrue(all(anchor - pd.Timedelta(minutes=15) < anchor for anchor in anchors))

        frame = pd.DataFrame([dict(object_id="OBJ", stage="S3", negative_delta=-2.5)])
        result = signal_d2._score_cohort_rows(frame, {
            "test_model": {"S3": {"columns": ["negative_delta"], "pipeline": _FakePipeline()}}
        })
        self.assertEqual(result.loc[0, "negative_delta"], -2.5)
        self.assertEqual(result.loc[0, "cohort_score__test_model"], 0.5)

    def test_checkpoint_rejects_changed_signature_or_cache_stamp(self):
        root = Path(self.temp.name) / "checkpoint-output"
        anchor = pd.Timestamp("2026-08-01 14:00:00")
        frame = pd.DataFrame([dict(object_id="OBJ", negative_delta=-1.0)])
        signal_d2._write_checkpoint(root, "sig-a", anchor, {"day": "stamp-a"}, frame)
        resumed = signal_d2._read_checkpoint(root, "sig-a", anchor, {"day": "stamp-a"})
        self.assertEqual(float(resumed.loc[0, "negative_delta"]), -1.0)
        with self.assertRaisesRegex(ValueError, "signature/anchor mismatch"):
            signal_d2._read_checkpoint(root, "sig-b", anchor, {"day": "stamp-a"})
        with self.assertRaisesRegex(ValueError, "cache changed"):
            signal_d2._read_checkpoint(root, "sig-a", anchor, {"day": "stamp-b"})


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
