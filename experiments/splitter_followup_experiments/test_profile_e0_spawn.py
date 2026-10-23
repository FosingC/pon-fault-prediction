"""Regression tests for stable E0 model identity across spawned processes."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import multiprocessing
import pickle
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor


TEST_DIR = Path(__file__).resolve().parent
CODE_DIR = Path(os.environ.get("ROOT_FOLLOWUP_CODE_DIR", TEST_DIR)).expanduser().resolve()
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

_PROFILE_SPEC = importlib.util.spec_from_file_location(
    "_profile_e0_spawn_subject", CODE_DIR / "profile_e0.py")
if _PROFILE_SPEC is None or _PROFILE_SPEC.loader is None:
    raise ImportError("Could not load profile_e0.py from " + str(CODE_DIR))
profile_e0 = importlib.util.module_from_spec(_PROFILE_SPEC)
sys.modules[_PROFILE_SPEC.name] = profile_e0
_PROFILE_SPEC.loader.exec_module(profile_e0)


def _spawn_fixture_initializer(package_path, package_sha, signature):
    """Exercise the real initializer inside an actual spawned worker."""
    path=Path(package_path)
    models=pickle.loads(path.read_bytes())
    data={"models":models,"fit":{"model_sha256":package_sha}}
    with patch.object(profile_e0,"server_context",return_value=data):
        profile_e0._init_worker("source",str(path.parent),"legacy","next",package_sha,signature)


def _spawn_fixture_probe():
    data=profile_e0._WORKER_CONTEXT
    return profile_e0._models_signature(data["models"],data["fit"]["model_sha256"])


class ProfileE0SpawnSignatureTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        profile_e0._WORKER_CONTEXT = None
        profile_e0._THREAD_LIMIT = None
        self.temp.cleanup()

    @staticmethod
    def _models():
        return {
            "synthetic": {
                "S2": {
                    "pipeline": SimpleNamespace(
                        hash_seed_tokens={"feature_" + str(i) for i in range(40)}),
                    "columns": ["left_feature", "right_feature"],
                    "kind": "synthetic", "stage": "S2",
                    "feature_group": "topology", "feature_family": "neighbors",
                    "training_phase": "preaug",
                    "training_rows_sha256": "d" * 64,
                    "artifact_sha256": "e" * 64,
                }
            }
        }

    def _write_package(self, models):
        path = self.root / "model_sets.pkl"
        path.write_bytes(pickle.dumps(models, protocol=pickle.HIGHEST_PROTOCOL))
        return path, hashlib.sha256(path.read_bytes()).hexdigest()

    def _read_under_seed(self, package_path, package_sha, seed):
        child_code = r'''
import hashlib, json, pickle, sys
sys.path.insert(0, sys.argv[2])
import profile_e0
with open(sys.argv[1], "rb") as stream:
    models = pickle.load(stream)
spec = models["synthetic"]["S2"]
legacy_payload = pickle.dumps({
    "pipeline": spec["pipeline"], "columns": list(spec["columns"]),
    "kind": spec.get("kind"), "stage": spec.get("stage"),
    "feature_group": spec.get("feature_group"),
    "feature_family": spec.get("feature_family"),
    "training_phase": spec.get("training_phase"),
    "training_rows_sha256": spec.get("training_rows_sha256"),
}, protocol=pickle.HIGHEST_PROTOCOL)
print(json.dumps({
    "legacy": hashlib.sha256(legacy_payload).hexdigest(),
    "signature": profile_e0._models_signature(models, sys.argv[3]),
}))
'''
        env = os.environ.copy()
        env["PYTHONHASHSEED"] = str(seed)
        pythonpath = [str(CODE_DIR), str(TEST_DIR)]
        if env.get("PYTHONPATH"):
            pythonpath.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(pythonpath)
        completed = subprocess.run(
            [sys.executable, "-c", child_code, str(package_path), str(CODE_DIR), package_sha],
            check=True, capture_output=True, text=True, env=env)
        return json.loads(completed.stdout)

    def _call_init_worker(self, models, actual_sha, expected_sha, expected_signature,
                          package_bytes=None):
        m1_run = self.root / "m1"
        m1_run.mkdir(exist_ok=True)
        if package_bytes is None:
            package_bytes = pickle.dumps(models, protocol=pickle.HIGHEST_PROTOCOL)
        (m1_run / "model_sets.pkl").write_bytes(package_bytes)
        fake_context = {"models": models, "fit": {"model_sha256": actual_sha}}
        fake_threadpoolctl = SimpleNamespace(threadpool_limits=lambda limits: object())
        try:
            with patch.dict(sys.modules, {"threadpoolctl": fake_threadpoolctl}):
                with patch.object(profile_e0, "server_context", return_value=fake_context):
                    return profile_e0._init_worker(
                        "source", str(m1_run), "legacy", "next",
                        expected_sha, expected_signature)
        finally:
            profile_e0._WORKER_CONTEXT = None
            profile_e0._THREAD_LIMIT = None

    def test_old_reserialization_varies_by_hash_seed_but_physical_signature_does_not(self):
        package_path, package_sha = self._write_package(self._models())

        seed_one = self._read_under_seed(package_path, package_sha, 1)
        seed_two = self._read_under_seed(package_path, package_sha, 2)

        self.assertNotEqual(seed_one["legacy"], seed_two["legacy"])
        self.assertEqual(seed_one["signature"], seed_two["signature"])

    def test_real_spawn_pool_starts_with_the_parent_model_signature(self):
        package_path,package_sha=self._write_package(self._models())
        expected=profile_e0._models_signature(self._models(),package_sha)
        with ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context("spawn"),
                                 initializer=_spawn_fixture_initializer,
                                 initargs=(str(package_path),package_sha,expected)) as pool:
            jobs=[pool.submit(_spawn_fixture_probe) for _ in range(2)]
            self.assertEqual([job.result(timeout=30) for job in jobs],[expected,expected])

    def test_worker_rejects_changed_column_order(self):
        models = self._models()
        package_bytes = pickle.dumps(models, protocol=pickle.HIGHEST_PROTOCOL)
        package_sha = hashlib.sha256(package_bytes).hexdigest()
        expected_signature = profile_e0._models_signature(models, package_sha)
        changed = copy.deepcopy(models)
        changed["synthetic"]["S2"]["columns"].reverse()

        with self.assertRaises(ValueError):
            self._call_init_worker(changed, package_sha, package_sha, expected_signature,
                                   package_bytes)

    def test_worker_rejects_changed_model_metadata(self):
        models = self._models()
        package_bytes = pickle.dumps(models, protocol=pickle.HIGHEST_PROTOCOL)
        package_sha = hashlib.sha256(package_bytes).hexdigest()
        expected_signature = profile_e0._models_signature(models, package_sha)
        changed = copy.deepcopy(models)
        changed["synthetic"]["S2"]["feature_family"] = "changed-family"

        with self.assertRaises(ValueError):
            self._call_init_worker(changed, package_sha, package_sha, expected_signature,
                                   package_bytes)

    def test_worker_rejects_changed_physical_package_sha(self):
        models = self._models()
        original_bytes = pickle.dumps(models, protocol=pickle.HIGHEST_PROTOCOL)
        changed_bytes = pickle.dumps(models, protocol=4)
        expected_sha = hashlib.sha256(original_bytes).hexdigest()
        actual_sha = hashlib.sha256(changed_bytes).hexdigest()
        expected_signature = profile_e0._models_signature(models, expected_sha)

        with self.assertRaises(ValueError):
            self._call_init_worker(models, actual_sha, expected_sha, expected_signature,
                                   changed_bytes)

    def test_worker_rejects_file_bytes_that_disagree_with_the_fit_audit(self):
        models=self._models()
        original=pickle.dumps(models,protocol=pickle.HIGHEST_PROTOCOL)
        package_sha=hashlib.sha256(original).hexdigest()
        expected=profile_e0._models_signature(models,package_sha)
        with self.assertRaisesRegex(ValueError,"physical model package changed"):
            self._call_init_worker(models,package_sha,package_sha,expected,original+b"changed")

    def test_worker_and_signature_reject_missing_physical_package_sha(self):
        models = self._models()
        package_bytes = pickle.dumps(models, protocol=pickle.HIGHEST_PROTOCOL)
        valid_sha = hashlib.sha256(package_bytes).hexdigest()
        expected_signature = profile_e0._models_signature(models, valid_sha)

        with self.assertRaises(ValueError):
            profile_e0._models_signature(models, None)
        with self.assertRaises(ValueError):
            self._call_init_worker(models, None, None, expected_signature, package_bytes)


if __name__ == "__main__":
    unittest.main()
