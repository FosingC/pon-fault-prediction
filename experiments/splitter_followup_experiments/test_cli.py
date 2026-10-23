"""Acceptance tests for the current follow-up CLI orchestration."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import tempfile
import types
import unittest
import zipfile
from pathlib import Path
from unittest import mock

ROOT_CODE = Path(__file__).resolve().parent
if not ROOT_CODE.is_dir():
    raise RuntimeError(f"Root implementation directory is missing: {ROOT_CODE}")
# Load the implementation from the same install without replacing shared modules.
sys.path.insert(0, str(ROOT_CODE))
spec = importlib.util.spec_from_file_location("_root_run_followup_cli", ROOT_CODE / "run_followup.py")
assert spec is not None and spec.loader is not None
run_followup = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_followup)


def fake_module(name: str, **functions):
    module = types.ModuleType(name)
    for key, value in functions.items():
        setattr(module, key, value)
    return module


def pipeline_modules(calls, eligible=False):
    def prepare(*args, **kwargs):
        calls.append(("prepare",))
        return {}

    def fit_phase(output, phase):
        calls.append(("fit", phase))
        return {}

    def execute(output, phase, mode="events", **kwargs):
        calls.append(("execute", phase, mode, kwargs.get("limit_anchors", 0)))
        return {"phase": phase, "mode": mode}

    def verify_controls(output, phase):
        calls.append(("verify", phase))
        return {}

    def select(output):
        calls.append(("select",))
        return {}

    def confirm_august(output):
        calls.append(("confirm",))
        return {"eligible_for_selected_month_replay": eligible}

    return {
        "profile_e0": fake_module("profile_e0", archive_evidence=lambda *a, **k: None,
                                   run_profile=lambda *a, **k: None),
        "signal_d2": fake_module("signal_d2", run_audit=lambda *a, **k: None),
        "budget_a2": fake_module("budget_a2", run_policy=lambda *a, **k: calls.append(("policy",str(a[0]),k["month"],k["models"]))),
        "models_m2": fake_module("models_m2", prepare=prepare, fit_phase=fit_phase),
        "scoring_m2": fake_module("scoring_m2", execute=execute,
                                  verify_controls=verify_controls, select=select,
                                  confirm_august=confirm_august),
    }


def make_pipeline_args(tmp: Path, stage: str):
    paths = {}
    for name in ("source", "m1", "legacy", "next"):
        path = tmp / name
        path.mkdir()
        paths[name] = str(path)
    output = tmp / f"out_{stage}"
    return run_followup.parser().parse_args([
        "run", "--stage", stage, "--source-run", paths["source"],
        "--m1-run", paths["m1"], "--legacy-dir", paths["legacy"],
        "--next-dir", paths["next"], "--output-root", str(output), "--workers", "2",
    ])


class CliParserTests(unittest.TestCase):
    def test_workers_and_budgets_validate_supported_values(self):
        parser = run_followup.parser()
        for workers in (1, 2, 3, 4):
            with self.subTest(command="run", workers=workers):
                args = parser.parse_args(["run", "--workers", str(workers)])
                self.assertEqual(args.workers, workers)
            with self.subTest(command="score-models", workers=workers):
                args = parser.parse_args(["score-models", "--output", "m2", "--phase", "march",
                                         "--workers", str(workers)])
                self.assertEqual(args.workers, workers)
        with self.assertRaises(SystemExit):
            parser.parse_args(["run", "--workers", "0"])
        with self.assertRaises(SystemExit):
            parser.parse_args(["score-models", "--output", "m2", "--phase", "march", "--workers", "0"])

        policy = parser.parse_args(["policy-budget", "--output", "a2", "--budgets", "5,unlimited,20"])
        self.assertEqual(policy.budgets, (5, None, 20))
        run = parser.parse_args(["run", "--budgets", "1,unlimited,50"])
        self.assertEqual(run.budgets, (1, None, 50))
        with self.assertRaises(SystemExit):
            parser.parse_args(["policy-budget", "--output", "a2", "--budgets", "5,0,20"])


class CollectTests(unittest.TestCase):
    def test_manifest_roundtrips_and_existing_zip_is_never_overwritten(self):
        with tempfile.TemporaryDirectory(prefix="followup-cli-collect-") as raw:
            tmp = Path(raw)
            output = tmp / "results"
            output.mkdir()
            (output / "summary.json").write_text('{"ok": true}', encoding="utf-8")
            (output / "metrics.csv").write_text("model,value\na,1\n", encoding="utf-8")
            for excluded in ("checkpoints", "full_scores", "models"):
                path = output / excluded / "hidden.json"
                path.parent.mkdir()
                path.write_text("must not be packaged", encoding="utf-8")
            audit=output/"models/preaug/fit_audit.json";audit.parent.mkdir()
            audit.write_text('{"complete":true}')
            target = (tmp / "review.zip").resolve()
            result = run_followup.collect(output, target)
            self.assertEqual(result, target)
            with zipfile.ZipFile(target) as archive:
                manifest = json.loads(archive.read("REVIEW_MANIFEST.json"))
                self.assertEqual(set(manifest), {"summary.json", "metrics.csv","models/preaug/fit_audit.json"})
                for name, info in manifest.items():
                    body = archive.read(name)
                    self.assertEqual(info["bytes"], len(body))
                    self.assertEqual(info["sha256"], hashlib.sha256(body).hexdigest())
                names = set(archive.namelist())
                self.assertNotIn("checkpoints/hidden.json", names)
                self.assertNotIn("full_scores/hidden.json", names)
                self.assertNotIn("models/hidden.json", names)
            before = hashlib.sha256(target.read_bytes()).hexdigest()
            with self.assertRaisesRegex(ValueError, "never overwrite old review ZIPs"):
                run_followup.collect(output, target)
            self.assertEqual(hashlib.sha256(target.read_bytes()).hexdigest(), before)


class PipelineOrderTests(unittest.TestCase):
    def test_passing_gate_runs_each_month_then_matching_budget_analysis(self):
        with tempfile.TemporaryDirectory() as raw:
            args=make_pipeline_args(Path(raw),"month");calls=[]
            with mock.patch.dict(sys.modules,pipeline_modules(calls,eligible=True)):
                run_followup.run_pipeline(args)
            policies=[c for c in calls if c[0]=="policy"]
            self.assertEqual([c[2] for c in policies],["202607","202608"])
            for phase,month in (("july","202607"),("preaug","202608")):
                policy=next(c for c in policies if c[2]==month)
                self.assertLess(calls.index(("execute",phase,"month",0)),calls.index(policy))
                self.assertEqual(Path(policy[1]).name,"m2")
                self.assertEqual(policy[3],("selected","s3_m2_selected","s2_m2_selected","combined_m2_selected"))

    def test_screen_runs_two_anchor_controls_then_full_and_selects_before_preaug(self):
        with tempfile.TemporaryDirectory(prefix="followup-cli-screen-") as raw:
            tmp = Path(raw)
            args = make_pipeline_args(tmp, "screen")
            calls = []
            with mock.patch.dict(sys.modules, pipeline_modules(calls, eligible=False)):
                result = run_followup.run_pipeline(args)
            self.assertEqual(result, Path(args.output_root).resolve())
            expected = [("prepare",)]
            for phase in ("march", "april", "july"):
                expected.extend([
                    ("fit", phase),
                    ("execute", phase, "events", 2),
                    ("verify", phase),
                    ("execute", phase, "events", 0),
                ])
            expected.extend([
                ("select",),
                ("fit", "preaug"),
                ("execute", "preaug", "events", 2),
                ("verify", "preaug"),
                ("execute", "preaug", "events", 0),
                ("confirm",),
            ])
            self.assertEqual(calls, expected)
            self.assertLess(calls.index(("select",)), calls.index(("fit", "preaug")))

    def test_failed_gate_blocks_new_month_replay_for_leads_and_month_stages(self):
        for stage in ("leads", "month"):
            with self.subTest(stage=stage), tempfile.TemporaryDirectory(prefix=f"followup-cli-{stage}-") as raw:
                args = make_pipeline_args(Path(raw), stage)
                calls = []
                with mock.patch.dict(sys.modules, pipeline_modules(calls, eligible=False)):
                    run_followup.run_pipeline(args)
                new_replays = [call for call in calls if call[0] == "execute" and call[2] in ("leads", "month")]
                self.assertEqual(new_replays, [])
                self.assertIn(("confirm",), calls)
                self.assertEqual(calls[-1], ("confirm",))


class ScoreModelsOrderTests(unittest.TestCase):
    def test_events_mode_runs_anchor_parity_before_full_events(self):
        with tempfile.TemporaryDirectory(prefix="followup-cli-score-models-") as raw:
            output = str(Path(raw) / "m2")
            args = run_followup.parser().parse_args([
                "score-models", "--output", output, "--phase", "march", "--mode", "events", "--workers", "2",
            ])
            calls = []

            def fit_phase(path, phase):
                calls.append(("fit", phase))

            def execute(path, phase, mode="events", **kwargs):
                calls.append(("execute", phase, mode, kwargs.get("limit_anchors", 0)))
                return "full-result" if not kwargs.get("limit_anchors", 0) else "anchor-result"

            def verify(path, phase):
                calls.append(("verify", phase))

            modules = {
                "models_m2": fake_module("models_m2", fit_phase=fit_phase),
                "scoring_m2": fake_module("scoring_m2", execute=execute, verify_controls=verify),
            }
            with mock.patch.dict(sys.modules, modules):
                result = run_followup.score_models(args)
            self.assertEqual(result, "full-result")
            self.assertEqual(calls, [
                ("fit", "march"),
                ("execute", "march", "events", 2),
                ("verify", "march"),
                ("execute", "march", "events", 0),
            ])


if __name__ == "__main__":
    unittest.main()
