"""Synthetic integration checks for M1 fitting, publication, and resumable scoring.

The historical feature/cache readers are replaced with deterministic fixtures. The
legacy trainer, probability ensemble, score_arrays, ranking, event metrics, and
summary implementations remain the real installed implementations.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd


CODE = Path(os.environ.get("NEXT_CODE_DIR", Path(__file__).resolve().parent)).resolve()
LEGACY = Path(os.environ.get("VALIDATION_CODE_DIR", str(next((p for p in
    (CODE.parent/"splitter_model_validation", CODE.parents[1]/"splitter_model_validation_v1_bundle/splitter_model_validation")
    if p.is_dir()), CODE.parent/"splitter_model_validation")))).resolve()
sys.path.insert(0, str(CODE))

import backup_models as backup  # noqa: E402
import model_scoring  # noqa: E402
from legacy_runtime import load_runtime  # noqa: E402
from support import digest  # noqa: E402


class ModelPipelineIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runtime = load_runtime(LEGACY)
        cls.columns = json.loads((CODE / "test_feature_columns.json").read_text(encoding="utf-8"))
        cls.counter_columns = cls.runtime.backend.feature_groups(cls.columns)["counter"]

    def training_frame(self):
        rng = np.random.default_rng(20261020)
        frame = pd.DataFrame(rng.normal(size=(80, len(self.columns))), columns=self.columns)
        frame.loc[[1, 9, 24], self.counter_columns[0]] = np.nan
        frame["is_positive"] = np.tile([0, 0, 0, 1], 20)
        frame["decision_time"] = pd.date_range("2026-07-01", periods=len(frame), freq="h")
        frame["data_month"] = "202607"
        return frame

    def make_candidates(self):
        candidates = []
        for stage in ("S2", "S3"):
            for i in range(8):
                candidates.append(dict(
                    object_id=f"{stage}-obj-{i:02d}", stage=stage,
                    pon_key=f"pon-{i // 2:02d}", splitter_core_id=f"core-{i:02d}",
                    affected=[f"onu-{i:02d}"], controls=[f"control-{i:02d}"],
                ))
        return candidates

    def test_fit_checkpoint_ensemble_publication_and_two_anchor_resume(self):
        frame = self.training_frame()
        fixed_config = dict(hidden=32, dropout=.25, weight_decay=.001, lr=.001,
                            batch_size=16, max_epochs=3, patience=2)
        seed_config = dict(fixed_config, fixed_epochs=3)
        reference_lr, _ = self.runtime.backend.fit_model(
            frame, self.counter_columns, "logistic", {"C": .0003}, seed=backup.SEEDS[0])
        reference_lr.update(stage="S3", name="synthetic_reference", feature_group="counter")
        reference_s2, _ = self.runtime.backend.fit_model(
            frame, self.counter_columns, "logistic", {"C": .0003}, seed=backup.SEEDS[0])
        reference_s2.update(stage="S2", name="synthetic_s2_control", feature_group="counter")
        originals = {
            name: {
                "S2": dict(reference_s2, stage="S2", name=f"{name}_S2"),
                "S3": dict(reference_lr, stage="S3", name=f"{name}_S3"),
            }
            for name in ("selected_preaug", "same_samples_c_0p001")
        }
        signature = "synthetic-frozen-row-signature"
        contract = dict(
            schema="splitter_next_m1_v1", parent="synthetic-read-only-source",
            legacy_dir=str(LEGACY), frozen_rows={"S3": signature},
            frozen_inputs={}, counter_columns=self.counter_columns,
            backup={"config": fixed_config}, counter_lr={"config": {"C": .0003}},
            members=[{"seed": seed, "audit": {"selected_epochs": 3}} for seed in backup.SEEDS],
            seeds=list(backup.SEEDS),
            scoring_models=["selected_preaug", "same_samples_c_0p001",
                            "s3_counter_lr_preaug", "s3_mlp_preaug"],
            diagnostic_models=[f"s3_mlp_seed_{seed}" for seed in backup.SEEDS],
            full_network_universe={"objects": 16, "onus": 16, "pons": 4,
                                   "stage_counts": {"S2": 8, "S3": 8},
                                   "identity_sha256": "synthetic-topology"},
        )
        candidates = self.make_candidates()
        score_frame = pd.DataFrame(
            np.random.default_rng(702).normal(size=(len(candidates), len(self.columns))),
            columns=self.columns,
        )
        score_frame["object_id"] = [item["object_id"] for item in candidates]
        score_frame["stage"] = [item["stage"] for item in candidates]
        score_frame["affected_observed_24h"] = [1 if i % 3 else 0 for i in range(len(candidates))]

        anchors = ["2026-08-02 12:00:00", "2026-08-03 12:00:00"]
        event_rows, mapped_rows = [], []
        for index, anchor in enumerate(anchors):
            decision = pd.Timestamp(anchor)
            detected = decision + pd.Timedelta(minutes=5)
            event_id = f"synthetic-event-{index}"
            event_rows.append(dict(event_id=event_id, reference_no=f"R-{index}",
                                   detected_time=detected, decision_time=decision,
                                   status="mapped", fault_cluster_id=f"cluster-{index}"))
            mapped_rows.append(dict(event_id=event_id, reference_no=f"R-{index}",
                                    object_id=f"S3-obj-{index:02d}", stage="S3", detected_time=detected,
                                    decision_time=decision, in_full_topology=True))
        ledger = pd.DataFrame(event_rows)
        mapped = pd.DataFrame(mapped_rows)
        calendar = ledger.copy()
        calendar_mapped = mapped.copy()

        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "m1"
            parent = Path(folder) / "synthetic_source"
            parent.mkdir()
            (parent / "selection_audit.json").write_text("{}", encoding="utf-8")
            contract["parent"] = str(parent)
            contract["frozen_inputs"] = {"selection_audit.json": digest(parent / "selection_audit.json")}
            backup._save_fit(
                output, self.runtime, contract, f"s3_mlp_seed_{backup.SEEDS[0]}", frame,
                "mlp", seed_config, backup.SEEDS[0],
            )
            checkpoint_path = output / "models" / f"s3_mlp_seed_{backup.SEEDS[0]}.pkl"
            checkpoint_sha = digest(checkpoint_path)

            real_fit_model = self.runtime.backend.fit_model
            with patch.object(backup, "load_contract", return_value=(contract, self.runtime)), \
                 patch.object(self.runtime.common, "load_training_rows", return_value=frame.copy()), \
                 patch.object(self.runtime.common, "load_model_sets", return_value=(originals, {}, True)), \
                 patch.object(self.runtime.benchmark, "_rows_signature", return_value=signature), \
                 patch.object(self.runtime.backend, "fit_model", wraps=real_fit_model) as trained:
                backup.fit(output)
                # One precompleted seed is recovered from its signed pickle; the
                # remaining two MLP seeds and their same-weight LR are trained.
                self.assertEqual(len(trained.call_args_list), 3)
                self.assertCountEqual(
                    [(call.args[2], call.kwargs["seed"]) for call in trained.call_args_list],
                    [("mlp", backup.SEEDS[1]), ("mlp", backup.SEEDS[2]),
                     ("logistic", backup.SEEDS[0])],
                )
                self.assertEqual(digest(checkpoint_path), checkpoint_sha)

                models, fit_audit = backup.load_models(output, contract)
                ensemble_spec = models["s3_mlp_preaug"]["S3"]
                self.assertIsInstance(ensemble_spec["pipeline"], self.runtime.backend.ProbabilityEnsemble)
                self.assertEqual(ensemble_spec["seeds"], list(backup.SEEDS))
                self.assertEqual(len(ensemble_spec["pipeline"].members), 3)
                self.assertEqual(ensemble_spec["columns"], self.counter_columns)
                mlp_weight_hashes = {
                    fit_audit["fits"][f"s3_mlp_seed_{seed}"]["audit"]["effective_weights_sha256"]
                    for seed in backup.SEEDS
                }
                lr_item = fit_audit["fits"]["s3_counter_lr_preaug"]
                self.assertEqual(mlp_weight_hashes, {lr_item["audit"]["effective_weights_sha256"]})
                self.assertEqual(models["s3_counter_lr_preaug"]["S3"]["kind"], "logistic")
                self.assertEqual(models["s3_counter_lr_preaug"]["S3"]["columns"], self.counter_columns)
                self.assertTrue((output / "model_sets.pkl").is_file())
                self.assertTrue((output / "inference_manifest.json").is_file())
                independent = json.loads((output / "independent_inference_audit.json").read_text())
                self.assertTrue(independent["complete"])
                self.assertEqual(len(independent["checks"]), 7)
                self.assertTrue(all(item["independent_load"] and item["chunk_consistency"]
                                    for item in independent["checks"]))

                # Calling fit again takes its published-package fast path.
                with patch.object(self.runtime.backend, "fit_model", side_effect=AssertionError("refit")):
                    backup.fit(output)

            # Exercise the production scoring coordinator and its actual legacy
            # score_arrays/ranking/metric/summary functions on synthetic windows.
            models, fit_audit = backup.load_models(output, contract)
            data = dict(contract=contract, original={"batch_size": 8}, runtime=self.runtime,
                        models=models, fit=fit_audit, keys=[], candidates=candidates,
                        calendar=calendar, calendar_mapped=calendar_mapped,
                        ledger=ledger, mapped=mapped, primary=anchors,
                        signature="synthetic-score-input-signature")
            reads = []
            actual_score_arrays = self.runtime.replay.score_arrays

            def feature_iterator(_offline, _present, values, batch_size):
                del values, batch_size
                yield score_frame

            def score_arrays(offline, present, rows, package, batch_size=2048):
                return actual_score_arrays(offline, present, rows, package,
                                           batch_size=batch_size, feature_iterator=feature_iterator)

            def window_status(_parent, anchor):
                key = str(pd.Timestamp(anchor))
                return "ready", [], {"window": key, "source": "synthetic-stable"}

            def read_window(_parent, anchor):
                reads.append(str(pd.Timestamp(anchor)))
                return object(), object()

            with patch.object(model_scoring, "context", return_value=data), \
                 patch.object(self.runtime.common, "window_status", side_effect=window_status), \
                 patch.object(self.runtime.common, "read_window", side_effect=read_window), \
                 patch.object(self.runtime.replay, "score_arrays", side_effect=score_arrays) as scored:
                score_folder = model_scoring.execute(output, mode="events", workers=1, limit_anchors=1)
                partial = json.loads((score_folder / "score_audit.json").read_text())
                self.assertFalse(partial["complete"])
                self.assertEqual(partial["committed_anchors"], 1)
                self.assertEqual(len(reads), 1)

                score_folder = model_scoring.execute(output, mode="events", workers=1)
                complete = json.loads((score_folder / "score_audit.json").read_text())
                self.assertTrue(complete["complete"])
                self.assertEqual(complete["expected_anchors"], 2)
                self.assertEqual(complete["committed_anchors"], 2)
                self.assertCountEqual(reads, anchors)

                # A full rerun only rebuilds summaries from signed checkpoints.
                model_scoring.execute(output, mode="events", workers=1)
                self.assertEqual(len(reads), 2)
                self.assertEqual(scored.call_count, 2)

            metrics = pd.read_csv(score_folder / "event_metrics.csv")
            summary = pd.read_csv(score_folder / "event_summary.csv")
            self.assertFalse(metrics.empty)
            self.assertFalse(summary.empty)
            self.assertTrue(metrics["primary_anchor_committed"].all())
            self.assertEqual(set(metrics["event_id"]), {"synthetic-event-0", "synthetic-event-1"})


if __name__ == "__main__":
    unittest.main()
