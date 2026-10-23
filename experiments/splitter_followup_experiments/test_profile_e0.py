"""Synthetic E0 checks: recomputation, resume labels, parity, and model archive."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import pickle
import tempfile
import unittest
import zipfile
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

import profile_e0


class ToyPipeline:
    def __init__(self, weight):
        self.weight = weight


class Tracker:
    def __init__(self, cache_folder):
        self.cache_folder = Path(cache_folder)
        self.cache_folder.mkdir(parents=True, exist_ok=True)
        self.stamps = {"2026-08-26": {
            "folder": str(self.cache_folder), "files": {"offline.npy": "stamp-1", "present.npy": "stamp-1"}
        }}
        self.read_calls = 0
        self.score_calls = 0
        self.window_status_calls = 0


class FakeCommon:
    def __init__(self, tracker):
        self.tracker = tracker
        self.FEATURES = SimpleNamespace(iter_features=self.iter_features)

    def window_status(self, output, anchor):
        self.tracker.window_status_calls += 1
        return "ready", [], self.tracker.stamps

    def read_window(self, output, anchor):
        self.tracker.read_calls += 1
        return np.zeros((2, 96), dtype=np.float64), np.ones((2, 96), dtype=np.uint8)

    @staticmethod
    def iter_features(offline, present, candidates, batch_size=2048):
        for start in range(0, len(candidates), batch_size):
            rows = []
            for position, candidate in enumerate(candidates[start:start + batch_size], start):
                rows.append({"object_id": candidate["object_id"], "stage": candidate["stage"],
                             "feature": float(position), "affected_observed_24h": 1})
            yield pd.DataFrame(rows)


class FakeReplay:
    def __init__(self, tracker):
        self.tracker = tracker

    def score_arrays(self, offline, present, candidates, models, batch_size=2048,
                     feature_iterator=None):
        self.tracker.score_calls += 1
        frames = list(feature_iterator(offline, present, candidates, batch_size=batch_size))
        frame = pd.concat(frames, ignore_index=True)
        scores = {}
        for name, stage_specs in models.items():
            scores[name] = np.asarray([
                stage_specs[candidate["stage"]]["pipeline"].weight / 1000.0 +
                float(frame.loc[frame.object_id.eq(candidate["object_id"]), "feature"].iloc[0]) / 10000.0
                for candidate in candidates
            ], dtype=float)
        return scores, np.ones(len(candidates), dtype=np.int64)

    @staticmethod
    def trajectory_targets(mapped, anchor, minutes=360):
        return mapped.copy()

    @staticmethod
    def compact_rankings(anchor, candidates, scores, observed, selected_targets, models):
        top_rows, target_rows, ties = [], [], []
        identifiers = np.asarray([item["object_id"] for item in candidates], dtype=str)
        stages = np.asarray([item["stage"] for item in candidates], dtype=str)
        for name, stage_specs in models.items():
            for stage in stage_specs:
                indexes = np.flatnonzero(stages == stage)
                order = sorted(indexes, key=lambda i: (-scores[name][i], identifiers[i]))
                ranks = {int(position): rank for rank, position in enumerate(order, 1)}
                for board in ("all_objects", "observed_main"):
                    for index in order:
                        top_rows.append({"model_name": name, "object_id": identifiers[index],
                                         "stage": stage, "rank": ranks[index], "board": board})
                for item in selected_targets[selected_targets.stage.eq(stage)].itertuples():
                    index = int(np.flatnonzero(identifiers == item.object_id)[0])
                    target_rows.append({"model_name": name, "object_id": item.object_id,
                                        "stage": stage, "rank": ranks[index]})
                ties.append({"model_name": name, "stage": stage, "universe_size": len(indexes)})
        return pd.DataFrame(top_rows), pd.DataFrame(target_rows), pd.DataFrame(ties)


class InlineExecutor:
    """Run ProcessPoolExecutor jobs inline so resume tests need no child process."""
    def __init__(self, max_workers, mp_context, initializer, initargs):
        self.max_workers = max_workers
        initializer(*initargs)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    @staticmethod
    def submit(function, *args):
        future = Future()
        try:
            future.set_result(function(*args))
        except BaseException as error:
            future.set_exception(error)
        return future


class ProfileE0Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.source = self.root / "source"
        self.m1 = self.root / "m1"
        self.legacy = self.root / "legacy"
        self.next_dir = self.root / "next"
        self.cache = self.root / "cache"
        self.underlying_cache_run = self.root / "underlying-cache-run"
        self.output = self.root / "e0_output"
        for path in (self.source, self.m1 / "runtime", self.legacy, self.next_dir,
                     self.cache, self.underlying_cache_run):
            path.mkdir(parents=True, exist_ok=True)
        self.tracker = Tracker(self.cache)
        self.candidates = [
            {"object_id": "s2-a", "stage": "S2", "pon_key": "pon-1",
             "splitter_core_id": "core-1", "affected": [0], "controls": [1]},
            {"object_id": "s3-b", "stage": "S3", "pon_key": "pon-1",
             "splitter_core_id": "core-2", "affected": [1], "controls": [0]},
        ]
        self.models = self._models()
        model_bytes = pickle.dumps({"model_sets": self.models}, protocol=pickle.HIGHEST_PROTOCOL)
        (self.m1 / "model_sets.pkl").write_bytes(model_bytes)
        backend_bytes = b"# test runtime backend\n"
        (self.m1 / "runtime" / "model_backends.py").write_bytes(backend_bytes)
        self.inference_manifest = {
            "schema": "splitter_next_inference_v1",
            "model_sha256": hashlib.sha256(model_bytes).hexdigest(),
            "backend_sha256": hashlib.sha256(backend_bytes).hexdigest(),
            "runtime_versions": {"python": "test"},
            "model_stages": {name: sorted(stages) for name, stages in self.models.items()},
            "columns": {name: {stage: spec["columns"] for stage, spec in stages.items()}
                        for name, stages in self.models.items()},
        }
        (self.m1 / "inference_manifest.json").write_text(
            json.dumps(self.inference_manifest), encoding="utf-8")
        self.m1_contract = {
            "schema": "splitter_next_m1_v1", "parent": str(self.source),
            "legacy_dir": str(self.legacy), "training_phase": "preaug",
            "frozen_inputs": {"samples/sample_audit.json": "sample-sha"},
            "frozen_rows": {"S2": "rows-s2-sha", "S3": "rows-s3-sha"},
        }
        (self.m1 / "next_contract.json").write_text(json.dumps(self.m1_contract), encoding="utf-8")
        for filename in ("load_next_model.py", "backup_models.py", "legacy_runtime.py", "support.py"):
            (self.next_dir / filename).write_text("# standalone " + filename, encoding="utf-8")
        self.mapped = pd.DataFrame([{
            "event_id": "event-1", "object_id": "s3-b", "stage": "S3",
            "decision_time": pd.Timestamp("2026-08-26 06:30"),
            "detected_time": pd.Timestamp("2026-08-26 06:45"), "in_full_topology": True,
        }])
        self.fit = {"model_sha256": hashlib.sha256(model_bytes).hexdigest(), "fits": {}}
        self._patches = [
            patch.object(profile_e0, "server_context", side_effect=self._fake_context),
            patch.object(profile_e0.concurrent.futures, "ProcessPoolExecutor", InlineExecutor),
        ]
        for item in self._patches:
            item.start()

    def tearDown(self):
        for item in reversed(self._patches):
            item.stop()
        profile_e0._WORKER_CONTEXT = None
        self.temp.cleanup()

    @staticmethod
    def _models():
        models = {}
        for index, name in enumerate(profile_e0.RESEARCH_MODELS, 1):
            stages = {"S2": {"pipeline": ToyPipeline(index), "columns": ["feature"],
                             "kind": "toy", "stage": "S2"},
                      "S3": {"pipeline": ToyPipeline(index + 20), "columns": ["feature"],
                             "kind": "toy", "stage": "S3"}}
            models[name] = stages
        return models

    def _fake_context(self, source_run, legacy_dir, m1_run=None, next_dir=None):
        runtime = SimpleNamespace(common=FakeCommon(self.tracker), replay=FakeReplay(self.tracker))
        return {
            "source_run": str(source_run), "runtime": runtime,
            "original": {"n_onus": 2, "source": str(self.underlying_cache_run)},
            "keys": ["onu-1", "onu-2"], "candidates": self.candidates,
            "mapped": self.mapped, "ledger": pd.DataFrame(), "models": self.models,
            "fit": self.fit, "m1_contract": self.m1_contract,
        }

    def _run_one_profile(self):
        return profile_e0.run_profile(
            self.output, self.source, self.m1, self.legacy, self.next_dir,
            anchors=["2026-08-26 06:30"], workers=1, repeats=1, batch_size=10)

    def test_profile_reads_cache_and_scores_again_then_proves_minimal_parity(self):
        self._run_one_profile()
        self.assertEqual(self.tracker.read_calls, 2)
        self.assertEqual(self.tracker.score_calls, 2)
        runs = list((self.output / "runs").rglob("run.json"))
        self.assertEqual(len(runs), 2)
        for path in runs:
            record = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(record["measurement_status"], "measured")
            self.assertEqual(record["feature_iterator_next_calls"], 2)
            self.assertEqual(record["feature_iterator_yielded_batches"], 1)
            self.assertIn("score_arrays_seconds", record["timings_seconds"])
        parity = pd.read_csv(self.output / "common_model_parity.csv")
        self.assertEqual(parity.parity.tolist(), ["passed"])

    def test_resume_is_labeled_reused_and_does_not_report_cached_seconds_as_new_measurement(self):
        self._run_one_profile()
        read_calls, score_calls = self.tracker.read_calls, self.tracker.score_calls
        self._run_one_profile()
        self.assertEqual(self.tracker.read_calls, read_calls)
        self.assertEqual(self.tracker.score_calls, score_calls)
        rows = pd.read_csv(self.output / "run_results.csv")
        self.assertEqual(set(rows.invocation_status), {"reused"})
        self.assertTrue(rows.score_arrays_seconds.isna().all())
        self.assertTrue(rows.stored_score_arrays_seconds.notna().all())
        summary = json.loads((self.output / "invocation.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["invocation_status_counts"], {"reused": 2})

    def test_changed_cache_stamps_reject_checkpoint_reuse(self):
        self._run_one_profile()
        self.tracker.stamps["2026-08-26"]["files"]["offline.npy"] = "changed"
        with self.assertRaisesRegex(ValueError, "Inputs or rules changed"):
            self._run_one_profile()

    def test_underlying_cache_run_root_is_protected(self):
        unsafe_output = self.underlying_cache_run / "nested-e0-output"
        with self.assertRaisesRegex(ValueError, "Output must be outside"):
            profile_e0.run_profile(
                unsafe_output, self.source, self.m1, self.legacy, self.next_dir,
                anchors=["2026-08-26 06:30"], workers=1, repeats=1, batch_size=10)

    def test_real_replay_reports_list_ties_are_normalized_and_aggregate_is_explicit(self):
        here = Path(__file__).resolve().parent
        choices = (here.parent/"splitter_model_validation",
                   here.parents[1]/"splitter_model_validation_v1_bundle/splitter_model_validation")
        legacy = Path(os.environ["VALIDATION_CODE_DIR"]) if "VALIDATION_CODE_DIR" in os.environ else next(
            (p for p in choices if (p/"replay_reports.py").is_file()), choices[0])
        replay_path = legacy/"replay_reports.py"
        self.assertTrue(replay_path.is_file(), "Set VALIDATION_CODE_DIR to the installed legacy engine directory")
        spec = importlib.util.spec_from_file_location("e0_local_production_replay_reports", replay_path)
        production_replay = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(production_replay)

        data = self._fake_context(self.source, self.legacy, self.m1, self.next_dir)
        data["runtime"].replay = production_replay
        anchor = "2026-08-26 06:30:00"
        scores = {
            name: np.asarray([0.2 + index * 0.01, 0.8 - index * 0.01], dtype=float)
            for index, name in enumerate(profile_e0.RESEARCH_MODELS)
        }
        targets = production_replay.trajectory_targets(data["mapped"], anchor, 360)
        raw_top, raw_trajectory, raw_ties = production_replay.compact_rankings(
            anchor, data["candidates"], scores, np.ones(2, dtype=np.int64), targets,
            profile_e0._model_set(data["models"], "research_7"))
        self.assertIsInstance(raw_ties, list)
        self.assertTrue(raw_ties)

        result = {
            "anchor": anchor, "cache_stamps": self.tracker.stamps,
            "cache_read_seconds": 0.03, "cache_validation_seconds": 0.04,
            "feature_iterator_next_seconds": 0.005, "feature_iterator_next_calls": 2,
            "feature_iterator_yielded_batches": 1, "score_arrays_seconds": 0.08,
            "score_loop_excluding_feature_iterator_next_seconds": 0.075,
            "score_loop_definition": "integration test fixture",
            "pid": profile_e0.os.getpid(), "machine": profile_e0._machine_info(),
            "resource_usage": {}, "scores": scores,
            "observed": np.ones(2, dtype=np.int64),
            "score_sha256": profile_e0._score_digests(scores),
            "object_key_sha256": profile_e0._object_key_digest(data["candidates"]),
            "batch_size": 10,
        }
        record = profile_e0._persist_run(
            self.output, result, data, "c" * 64, worker_count=1, repeat=1,
            model_set_name="research_7", anchors=[anchor])

        ties_path = next((self.output / "runs").rglob("score_ties.csv"))
        saved_ties = pd.read_csv(ties_path)
        self.assertEqual(saved_ties.columns.tolist(), list(profile_e0.TIE_COLUMNS))
        self.assertEqual(len(saved_ties), len(raw_ties))
        self.assertEqual(set(saved_ties.model_name), set(profile_e0.RESEARCH_MODELS))
        self.assertTrue(raw_top.model_name.notna().all())
        self.assertTrue(raw_trajectory.model_name.notna().all())
        timings = record["timings_seconds"]
        aggregate_fields = (
            "cache_read_seconds", "cache_validation_seconds", "score_arrays_seconds",
            "ranking_seconds", "result_artifacts_write_seconds",
            "checkpoint_metadata_first_write_seconds")
        expected_aggregate = sum(timings[field] for field in aggregate_fields)
        self.assertAlmostEqual(timings["aggregate_job_seconds"], expected_aggregate)
        self.assertIn("IPC", record["aggregate_job_excludes"])
        self.assertIn("worker/process startup", record["aggregate_job_excludes"])
        batch_scope = profile_e0._batch_record(1, 1, 1, 1, 0.2, "now")["batch_wall_scope"]
        self.assertIn("process startup/model loading", batch_scope)
        self.assertIn("IPC/queue", batch_scope)
        self.assertIn("not the production data-arrival-to-publication chain", batch_scope)

    def test_model_archive_checks_path_and_all_standalone_member_hashes(self):
        self._run_one_profile()
        before = hashlib.sha256((self.m1 / "model_sets.pkl").read_bytes()).hexdigest()
        with self.assertRaisesRegex(ValueError, "Output must be outside"):
            profile_e0.archive_evidence(self.source / "inside", self.source, self.m1, self.next_dir)
        archive_path = profile_e0.archive_evidence(self.output, self.source, self.m1, self.next_dir)
        self.assertEqual(hashlib.sha256((self.m1 / "model_sets.pkl").read_bytes()).hexdigest(), before)
        with zipfile.ZipFile(archive_path) as archive:
            manifest = json.loads(archive.read("MODEL_PACKAGE_MANIFEST.json"))
            for name, evidence in manifest["files"].items():
                content = archive.read(name)
                self.assertEqual(len(content), evidence["bytes"])
                self.assertEqual(hashlib.sha256(content).hexdigest(), evidence["sha256"])
            self.assertEqual(manifest["model_package_sha256"], before)
            self.assertEqual(manifest["source_sample_sha256"], "sample-sha")
            self.assertIn("runtime/model_backends.py", archive.namelist())
            self.assertIn("load_next_model.py", archive.namelist())
        second = profile_e0.archive_evidence(self.output, self.source, self.m1, self.next_dir)
        self.assertNotEqual(archive_path, second)


if __name__ == "__main__":
    unittest.main()
