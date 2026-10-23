"""Synthetic publication/resume checks for the root M2 phase fitter."""
from __future__ import annotations

import hashlib
import importlib
import json
import pickle
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd


ROOT_CODE = Path(__file__).resolve().parent
LEGACY_CODE = Path(os.environ.get("VALIDATION_CODE_DIR", next((str(p) for p in
    (ROOT_CODE.parent/"splitter_model_validation", ROOT_CODE.parents[1]/"splitter_model_validation_v1_bundle/splitter_model_validation")
    if (p/"model_backends.py").is_file()), str(ROOT_CODE.parent/"splitter_model_validation"))))
LEGACY_BACKEND = LEGACY_CODE / "model_backends.py"
sys.path.insert(0, str(ROOT_CODE))
sys.path.insert(1, str(LEGACY_CODE))

models_m2 = importlib.import_module("models_m2")
backend = importlib.import_module("model_backends")


class SyntheticCommon:
    def __init__(self, phase_rows):
        self.phase_rows = phase_rows

    def load_training_rows(self, parent, phase, stage):
        return self.phase_rows[phase][stage].copy(deep=True)

    @staticmethod
    def atomic_pickle(path, value):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as stream:
            pickle.dump(value, stream, protocol=pickle.HIGHEST_PROTOCOL)


def _rows_signature(frame):
    return hashlib.sha256(pd.util.hash_pandas_object(frame, index=False).to_numpy().tobytes()).hexdigest()


def _training_rows(data_month, stage, count=24):
    month_start = pd.Timestamp(data_month[:4] + "-" + data_month[4:] + "-01")
    times = month_start + pd.to_timedelta(np.arange(count) * 12, unit="h")
    labels = np.tile(np.asarray([0, 1], dtype=np.int64), count // 2)
    index = np.arange(count, dtype=float)
    frame = pd.DataFrame({
        "x_signal": labels.astype(float) * 1.4 + np.sin(index * 0.73),
        "x_context": np.cos(index * 0.41) + (stage == "S3") * 0.2,
        "is_positive": labels,
        "decision_time": times,
        "detected_max": times + pd.Timedelta(minutes=15),
        "data_month": data_month,
        "sample_id": [f"{stage}-{data_month}-{i:03d}" for i in range(count)],
        "weight": np.ones(count, dtype=float),
    })
    return frame


def _selection_fixture():
    hgb_config = dict(max_leaf_nodes=7, learning_rate=0.03,
                      l2_regularization=10.0, max_iter=200, early_stopping=False)
    return {
        "selection_complete": True,
        "choices": {
            "S2": {
                "champion": {"name": "s2_selected_lr"},
                "replay_candidates": [{"name": "s2_histgb_preaug", "kind": "histgb",
                                       "feature_group": "affected", "config": hgb_config}],
            },
            "S3": {
                "champion": {"name": "s3_selected_lr"},
                "replay_candidates": [{"name": "s3_counter_mlp_ensemble", "kind": "mlp",
                                       "feature_group": "counter", "seed": "ensemble",
                                       "seeds": [20261010, 20261011, 20261012],
                                       "config": {"hidden": 32, "dropout": 0.25,
                                                  "weight_decay": 0.001, "lr": 0.001}}],
            },
        },
        "complex_gates": [
            {"stage": "S2", "model_name": "s2_histgb_preaug", "passed": True},
            {"stage": "S3", "model_name": "s3_counter_mlp_ensemble", "passed": True,
             "logistic_reference": "s3_counter_lr"},
        ],
    }


def _source_snapshot(root):
    return {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(Path(root).rglob("*")) if path.is_file()}


class M2FitPublicationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.source = self.root / "source"
        self.output = self.root / "m2_output"
        self.legacy = self.root / "legacy"
        for path in (self.source, self.output, self.legacy):
            path.mkdir(parents=True, exist_ok=True)
        self.source_files = {
            "experiment_contract.json": b'{"schema":"synthetic-frozen"}',
            "selection_audit.json": json.dumps(_selection_fixture()).encode(),
            "refit_audit.json": b"{}",
            "models_preaug.pkl": b"frozen-models-preaug",
            "preaug_controls.pkl": b"frozen-controls",
            "samples/sample_audit.json": b'{"complete":true}',
        }
        for relative, content in self.source_files.items():
            path = self.source / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        (self.legacy / "sentinel.txt").write_text("legacy read-only fixture", encoding="utf-8")

        self.phase_month = {"march": "202602", "april": "202603", "july": "202606", "preaug": "202607"}
        self.phase_rows = {phase: {stage: _training_rows(month, stage)
                                   for stage in ("S2", "S3")}
                           for phase, month in self.phase_month.items()}
        self.rows_hashes = {phase: {stage: _rows_signature(frame) for stage, frame in stages.items()}
                            for phase, stages in self.phase_rows.items()}
        self.common = SyntheticCommon(self.phase_rows)
        self.benchmark = SimpleNamespace(_rows_signature=_rows_signature)
        self.choices = models_m2.frozen_choices(_selection_fixture())
        self.contract = {
            "schema": "splitter_followup_m2_v1", "source_run": str(self.source),
            "m1_run": str(self.root / "m1"), "legacy_dir": str(LEGACY_CODE),
            "next_dir": str(self.root / "next"), "choices": self.choices,
            "full_network_universe": {"objects": 4, "pons": 2,
                                       "stage_counts": {"S2": 2, "S3": 2}},
            "score_identity_sha256": "identity-sha", "candidate_order_sha256": "order-sha",
            "runtime_versions": models_m2.versions(),
            "histgb_columns": ["x_signal", "x_context"],
            "histgb_columns_sha256": models_m2.value_digest(["x_signal", "x_context"]),
        }
        self.s2_lr, self.s2_reference_audit = backend.fit_model(
            self.phase_rows["preaug"]["S2"], ["x_signal", "x_context"],
            "logistic", {"C": 0.001}, seed=20261010, max_iter=5000, tol=1e-4)
        self.s3_lr, _ = backend.fit_model(
            self.phase_rows["preaug"]["S3"], ["x_signal", "x_context"],
            "logistic", {"C": 0.001}, seed=20261010, max_iter=5000, tol=1e-4)
        self.s2_lr.update(stage="S2", name="s2_selected_lr", training_phase="preaug",
                          training_rows_sha256=self.rows_hashes["preaug"]["S2"],
                          artifact_sha256="frozen-s2-lr-artifact")
        self.s3_lr.update(stage="S3", name="s3_selected_lr", training_phase="preaug",
                          training_rows_sha256=self.rows_hashes["preaug"]["S3"],
                          artifact_sha256="frozen-s3-lr-artifact")
        self.refit_audit = {"fits": [{"stage": "S2", "name": "s2_selected_lr",
                                       "effective_weights_sha256": self.s2_reference_audit[
                                           "effective_weights_sha256"]}]}
        (self.source / "refit_audit.json").write_text(json.dumps(self.refit_audit), encoding="utf-8")
        self.models = {
            "selected_preaug": {"S2": self.s2_lr, "S3": self.s3_lr},
            "s3_counter_lr_preaug": {"S3": self.s3_lr},
            "s3_mlp_preaug": {"S3": self.s3_lr},
        }
        self.data = {
            "runtime": SimpleNamespace(common=self.common, benchmark=self.benchmark, backend=backend),
            "contract": self.contract, "models": self.models,
            "fit": {"training_rows_sha256": self.rows_hashes["preaug"],
                    "model_sha256": "synthetic-m1-package-sha"},
        }
        self.context_patch = patch.object(models_m2, "context", side_effect=self._fake_context)
        self.contract_patch = patch.object(models_m2, "load_contract", return_value=self.contract)
        self.context_patch.start()
        self.contract_patch.start()

    def tearDown(self):
        self.contract_patch.stop()
        self.context_patch.stop()
        self.temp.cleanup()

    def _fake_context(self, output, with_m1=False):
        return self.data

    def _write_phase_manifest(self, phase, wrong_training_phase=None):
        rows_hashes = self.rows_hashes[phase]
        parent = self.source / "models" / phase
        parent.mkdir(parents=True, exist_ok=True)
        role_specs = {
            ("s2", "S2", self.choices["champions"]["S2"]["name"]),
            ("s3", "S3", self.choices["champions"]["S3"]["name"]),
            ("mlp", "S3", self.choices["mlp"]["name"]),
            ("counter", "S3", self.choices["counter_lr_name"]),
            ("hgb", "S2", self.choices["histgb"]["name"]),
        }
        entries = []
        for index, (role, stage, name) in enumerate(sorted(role_specs)):
            saved_phase = wrong_training_phase if role == "hgb" and wrong_training_phase else phase
            path = parent / f"{index}_{role}.pkl"
            spec = {"pipeline": object(), "columns": ["x_signal"], "training_phase": saved_phase,
                    "training_rows_sha256": rows_hashes[stage], "stage": stage, "name": name}
            with path.open("wb") as stream:
                pickle.dump(spec, stream, protocol=pickle.HIGHEST_PROTOCOL)
            entries.append({"name": name, "stage": stage, "path": str(path),
                            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                            "audit": {"converged": True, "iterations": 4}})
        manifest = {"complete": True, "training_rows_sha256": rows_hashes, "entries": entries}
        (parent / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return manifest

    def test_preaug_hgb_trains_publishes_resumes_and_rejects_damaged_weights(self):
        self.assertEqual(Path(models_m2.__file__).resolve(), (ROOT_CODE / "models_m2.py").resolve())
        self.assertEqual(Path(backend.__file__).resolve(), LEGACY_BACKEND.resolve())
        self.assertEqual(self.choices["histgb"]["config"], {
            "max_leaf_nodes": 7, "learning_rate": 0.03, "l2_regularization": 10.0,
            "max_iter": 200, "early_stopping": False})
        source_before = _source_snapshot(self.source)
        legacy_backend_before = hashlib.sha256(LEGACY_BACKEND.read_bytes()).hexdigest()

        model_folder = self.output / "models" / "preaug"
        original_atomic_pickle = self.common.atomic_pickle

        def interrupt_before_bundle(path, value):
            if Path(path).name == "model_sets.pkl":
                raise RuntimeError("synthetic interruption after HGB checkpoint")
            return original_atomic_pickle(path, value)

        with patch.object(backend, "fit_model", wraps=backend.fit_model) as fit_spy:
            with patch.object(self.common, "atomic_pickle", side_effect=interrupt_before_bundle):
                with self.assertRaisesRegex(RuntimeError, "synthetic interruption"):
                    models_m2.fit_phase(self.output, "preaug")
            checkpoint = model_folder / "histgb.json"
            weight_path = model_folder / "histgb.pkl"
            self.assertTrue(checkpoint.is_file())
            self.assertTrue(weight_path.is_file())
            self.assertEqual(fit_spy.call_count, 1)
            self.assertEqual(fit_spy.call_args.args[2], "histgb")
            self.assertEqual(fit_spy.call_args.args[3], self.choices["histgb"]["config"])

            checkpoint_bytes = weight_path.read_bytes()
            weight_path.write_bytes(checkpoint_bytes + b"damaged")
            with self.assertRaisesRegex(ValueError, "Changed HGB fit checkpoint"):
                models_m2.fit_phase(self.output, "preaug")
            weight_path.write_bytes(checkpoint_bytes)

            report = models_m2.fit_phase(self.output, "preaug")
            self.assertEqual(fit_spy.call_count, 1, "valid HGB checkpoint should be reused without retraining")

        self.assertTrue(report["complete"])
        self.assertEqual([item["role"] for item in report["audits"]], ["hgb"])
        self.assertEqual(report["audits"][0]["source"], "fixed_config_refit")
        self.assertEqual(report["audits"][0]["effective_weights_sha256"],
                         self.s2_reference_audit["effective_weights_sha256"])
        self.assertEqual(report["training_rows_sha256"], self.rows_hashes["preaug"])
        self.assertNotIn("202608", report["training_months"]["S2"])
        self.assertTrue(all(pd.to_datetime(frame.decision_time).lt("2026-08-01").all()
                            and pd.to_datetime(frame.detected_max).lt("2026-08-01").all()
                            for frame in self.phase_rows["preaug"].values()))

        loaded, audit = models_m2.load_phase(self.output, "preaug")
        self.assertEqual(audit["model_sha256"], hashlib.sha256(
            (model_folder / "model_sets.pkl").read_bytes()).hexdigest())
        hgb = loaded["s2_histgb"]["S2"]
        estimator = hgb["pipeline"].named_steps["model"]
        self.assertEqual(hgb["training_phase"], "preaug")
        self.assertEqual(hgb["training_rows_sha256"], self.rows_hashes["preaug"]["S2"])
        self.assertEqual(hgb["config"], self.choices["histgb"]["config"])
        self.assertEqual(estimator.max_iter, 200)
        self.assertFalse(estimator.early_stopping)
        self.assertEqual(report["audits"][0]["iterations"], 200)
        self.assertEqual(loaded["s3_mlp"]["S2"]["artifact_sha256"], "frozen-s2-lr-artifact")
        self.assertEqual(loaded["s3_counter_lr"]["S2"]["artifact_sha256"], "frozen-s2-lr-artifact")

        package = model_folder / "model_sets.pkl"
        package_bytes = package.read_bytes()
        package.write_bytes(package_bytes + b"damaged")
        with self.assertRaisesRegex(ValueError, "M2 model bytes changed"):
            models_m2.load_phase(self.output, "preaug")
        package.write_bytes(package_bytes)
        self.assertEqual(_source_snapshot(self.source), source_before)
        self.assertEqual(hashlib.sha256(LEGACY_BACKEND.read_bytes()).hexdigest(), legacy_backend_before)

    def test_fold_phase_uses_only_its_manifest_artifacts_and_rejects_wrong_phase_weight(self):
        bad_manifest = self._write_phase_manifest("april", wrong_training_phase="july")
        self.assertEqual(bad_manifest["training_rows_sha256"], self.rows_hashes["april"])
        source_before_rejection = _source_snapshot(self.source)
        bad_output = self.root / "bad_april_output"
        bad_output.mkdir()
        with self.assertRaisesRegex(ValueError, "trained on different rows/months"):
            models_m2.fit_phase(bad_output, "april")
        self.assertFalse((bad_output / "models" / "april" / "fit_audit.json").exists())
        self.assertEqual(_source_snapshot(self.source), source_before_rejection)

        manifest = self._write_phase_manifest("april")
        source_before_fit = _source_snapshot(self.source)
        output = self.root / "good_april_output"
        output.mkdir()
        with patch.object(backend, "fit_model", wraps=backend.fit_model) as fit_spy:
            report = models_m2.fit_phase(output, "april")
            loaded, loaded_report = models_m2.load_phase(output, "april")
        self.assertEqual(fit_spy.call_count, 0, "fold artifacts must be reused, never refit")
        self.assertTrue(report["complete"])
        self.assertEqual(loaded_report["training_rows_sha256"], self.rows_hashes["april"])
        self.assertEqual(loaded["s2_histgb"]["S2"]["training_phase"], "april")
        self.assertEqual(loaded["s3_mlp"]["S3"]["training_phase"], "april")
        self.assertTrue(all(item["source"] == "reused_frozen_fold" for item in report["audits"]))
        self.assertEqual(len(manifest["entries"]), 5)
        self.assertEqual(_source_snapshot(self.source), source_before_fit)

    def test_selection_gate_rejects_an_unapproved_hgb_configuration(self):
        selection = _selection_fixture()
        selection["choices"]["S2"]["replay_candidates"][0]["config"]["max_iter"] = 199
        with self.assertRaisesRegex(ValueError, "approved fixed configuration"):
            models_m2.frozen_choices(selection)


if __name__ == "__main__":
    unittest.main()
