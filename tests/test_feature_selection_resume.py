"""Guard the current frozen experiment's existing read-only selection loader.

The old select() tuple/list defect is reproduced, not patched into a frozen run.
Only external context and scoring I/O are mocked; report/serialization/seal and
selection verification use the actual frozen implementation.
"""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

EXPERIMENT = Path(__file__).resolve().parents[1] / "splitter_feature_contract_experiment"
sys.dont_write_bytecode = True
sys.path.insert(0, str(EXPERIMENT))

import contract_io as io
import contract_replay as replay
import run_feature_contract as cli
import test_contract_pipeline as pipeline_fixtures

ORIGINAL_READ_METRICS = replay.read_metrics


class SelectionResumeTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.output = Path(temporary.name)
        self.contract = {"synthetic_contract": True}
        self.metrics = pipeline_fixtures.SelectionTests().metrics()
        self.inputs = {}
        for phase, frame in self.metrics.items():
            folder = self.output / phase
            folder.mkdir()
            csv = folder / "event_metrics.csv"
            audit = folder / "score_audit.json"
            frame.to_csv(csv, index=False)
            io.atomic_json(audit, {"complete": True, "synthetic": True,
                "signature": "s", "model_sha256": "m",
                "export_hashes": {"event_metrics.csv": io.digest(csv)}})
            io.atomic_json(self.output / f"{phase}_events_latest.json", {"directory": str(folder)})
            self.inputs[phase] = dict(path=str(csv), sha256=io.digest(csv),
                audit_path=str(audit), audit_sha256=io.digest(audit))
        mock_contract = patch.object(io, "load_contract", lambda _: self.contract)
        mock_metrics = patch.object(replay, "read_metrics",
            lambda _, phase: (self.metrics[phase], self.inputs[phase]))
        mock_contract.start()
        mock_metrics.start()
        self.addCleanup(mock_metrics.stop)
        self.addCleanup(mock_contract.stop)
        self.created = replay.select(self.output)

    def test_repeat_select_defect_is_json_tuple_list_only(self):
        saved = io.read_json(self.output / "selection_audit.json")
        self.assertIsInstance(self.created["gates"][0]["results"]["july"], tuple)
        self.assertIsInstance(saved["gates"][0]["results"]["july"], list)
        self.assertNotEqual(saved, self.created)
        self.assertEqual(io.value_digest(saved), io.value_digest(self.created))
        with self.assertRaisesRegex(ValueError, "Selection inputs changed"):
            replay.select(self.output)

    def test_existing_loader_accepts_unchanged_evidence_and_writes_nothing(self):
        before = {str(p): p.read_bytes() for p in self.output.rglob("*") if p.is_file()}
        result = replay.load_selection(self.output)
        self.assertEqual(result["choices"], {"S2": "B", "S3": "B"})
        after = {str(p): p.read_bytes() for p in self.output.rglob("*") if p.is_file()}
        self.assertEqual(before, after)

    def test_changed_seal_is_rejected(self):
        io.atomic_json(self.output / "selection_commit.json", {"sha256": "changed"})
        with self.assertRaisesRegex(ValueError, "Frozen feature selection changed"):
            replay.load_selection(self.output)

    def test_changed_metric_bytes_are_rejected(self):
        path = Path(self.inputs["july"]["path"])
        path.write_bytes(path.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "Selection evidence changed"):
            replay.load_selection(self.output)

    def test_changed_audit_bytes_are_rejected(self):
        Path(self.inputs["july"]["audit_path"]).write_text('{"complete":false}')
        with self.assertRaisesRegex(ValueError, "Selection evidence changed"):
            replay.load_selection(self.output)

    def test_changed_contract_is_rejected(self):
        self.contract["new_rule"] = True
        with self.assertRaisesRegex(ValueError, "Wrong selection contract"):
            replay.load_selection(self.output)

    def test_changed_recomputed_selection_is_rejected(self):
        rows = self.metrics["july"]
        rows.loc[rows.model_name.eq("B"),
            ["any_hit_top50", "all_mapped_hit_top50", "any_hit_top10"]] = False
        with self.assertRaisesRegex(ValueError, "no longer reproduces"):
            replay.load_selection(self.output)

    def test_actual_metrics_reader_still_rejects_missing_window(self):
        self._check_actual_reader(("missing_window", ["missing raw"], {}))

    def test_actual_metrics_reader_still_rejects_missing_checkpoint(self):
        self._check_actual_reader(("ready", [], {"fixture": "cache"}))

    def _check_actual_reader(self, status):
        data = dict(signature="s", fit={"model_sha256": "m"},
            primary=["2026-07-01 12:00:00"], contract={"source_run": "s"},
            runtime=SimpleNamespace(common=SimpleNamespace(window_status=lambda *a: status)))
        with patch.object(replay, "read_metrics", ORIGINAL_READ_METRICS), \
             patch.object(replay, "build_context", lambda *a: data):
            with self.assertRaisesRegex(ValueError, "no longer valid"):
                replay.load_selection(self.output)

    def test_confirm_uses_existing_loader_before_fitting(self):
        io.atomic_json(self.output / "selection_commit.json", {"sha256": "changed"})
        with patch.object(cli.training, "fit_phase") as fit:
            with self.assertRaisesRegex(ValueError, "Frozen feature selection changed"):
                cli.main(["confirm", "--output", str(self.output), "--workers", "2"])
            fit.assert_not_called()


if __name__ == "__main__":
    unittest.main()
