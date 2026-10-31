import csv
import json
import tempfile
import unittest
from pathlib import Path
import sys

import numpy as np
import pandas as pd

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_ROOT))

from common import init_state_db, time_text, write_csv
from online_scoring import _load_active_version, score_anchor
from raw_slots import MIN_ONLINE_RAW_LOOKBACK_HOURS, _read_raw, committed_window, online_raw_lookback_hours
from topology_versions import (_candidate_objects, _pack_pon_batches, bootstrap_from_model_package,
                               parse_uim, _save_version, PersistentRateLimiter)


class OnlineCoreTests(unittest.TestCase):
    def test_online_raw_scan_keeps_one_slot_lag_margin(self):
        self.assertEqual(MIN_ONLINE_RAW_LOOKBACK_HOURS, 24.25)
        self.assertEqual(online_raw_lookback_hours({"runtime": {}}), 24.25)
        self.assertEqual(online_raw_lookback_hours({"runtime": {"raw_lookback_hours": 24}}), 24.25)
        self.assertEqual(online_raw_lookback_hours({"runtime": {"raw_lookback_hours": 25}}), 25)

    def test_uim_global_conflicts_are_quarantined(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "uim.csv"
            rows = [
                {"SERVICENO": "1", "NIDEN": "000000000001", "OLT_ID": "np-trp703", "OLT_SLOT": "01", "OLT_PORT": "0"},
                {"SERVICENO": "2", "NIDEN": "000000000001", "OLT_ID": "NPTRP703", "OLT_SLOT": "1", "OLT_PORT": "0"},
                {"SERVICENO": "3", "NIDEN": "000000000003", "OLT_ID": "NPTRP703", "OLT_SLOT": "1", "OLT_PORT": "0"},
            ]
            write_csv(path, rows)
            eligible, invalid, conflicts, counts = parse_uim(path)
            self.assertEqual([r["bsn"] for r in eligible], ["3"])
            self.assertEqual(len(conflicts), 2)
            self.assertEqual(counts["eligible_onus"], 1)

    def test_batches_never_split_a_pon(self):
        rows = [{"pon_key": "A|0|0", "bsn": "1"}, {"pon_key": "A|0|0", "bsn": "2"},
                {"pon_key": "A|0|1", "bsn": "3"}, {"pon_key": "A|0|2", "bsn": "4"}]
        batches = _pack_pon_batches(rows, 1)
        self.assertEqual([[r["bsn"] for r in b] for b in batches], [["1", "2"], ["3"], ["4"]])

    def test_s3_uses_sibling_s2_controls_when_available(self):
        universe = []
        for n in range(5):
            pon = "OLT|0|0" if n < 4 else "OLT|0|1"
            s2 = "PARENT001S2" if n < 3 else "OTHER001S2"
            s3 = "CHILD001S3" if n == 0 else "SIBLING001S3" if n in (1, 2) else "OTHER001S3"
            universe.append({"raw_address": f"{pon}|{n}", "pon_key": pon, "ont": str(n),
                             "s2_splitter_ids_json": json.dumps([s2]),
                             "s3_splitter_ids_json": json.dumps([s3])})
        objects = _candidate_objects(universe, [])
        child = next(r for r in objects if r["splitter_core_id"] == "CHILD001S3")
        self.assertEqual(child["control_basis"], "same_s2_sibling_s3")
        self.assertEqual(json.loads(child["controls"]), [1, 2])

    def test_raw_duplicate_uni_rows_max_and_bad_value_is_present(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "olt_202610311200_uni_port.csv"
            rows = [
                {"system_name": "NPTRP703_MA5800", "gpon_uni_onu": "0.1.0.126", "gpon_uni_port": "0.1.0", "pmp_gpon_nni_offline_times": "3"},
                {"system_name": "NPTRP703_MA5800", "gpon_uni_onu": "0.1.0.126", "gpon_uni_port": "0.1.0", "pmp_gpon_nni_offline_times": "7"},
                {"system_name": "NPTRP703_MA5800", "gpon_uni_onu": "0.1.0.127", "gpon_uni_port": "0.1.0", "pmp_gpon_nni_offline_times": "bad"},
            ]
            write_csv(path, rows)
            identities = {"NPTRP703|1|0|126": (11, ""), "NPTRP703|1|0|127": (12, "")}
            ids, offline, present, stats = _read_raw(path, identities, {"NPTRP703"},
                "2026-10-31T12:00:00+08:00", "Asia/Shanghai", 1)
            self.assertEqual(ids.tolist(), [11, 12])
            self.assertEqual(offline[0], 7.0)
            self.assertTrue(np.isnan(offline[1]))
            self.assertEqual(present.tolist(), [1, 1])
            self.assertEqual(stats["invalid_offline_cells"], 1)

    def test_raw_rejects_uni_port_that_disagrees_with_onu_address(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "olt_202610311200_uni_port.csv"
            write_csv(path, [{"system_name": "NPTRP703_MA5800", "gpon_uni_onu": "0.1.0.126",
                              "gpon_uni_port": "0.1.1", "pmp_gpon_nni_offline_times": "3"}])
            with self.assertRaisesRegex(ValueError, "does not match"):
                _read_raw(path, {"NPTRP703|1|0|126": (11, "")}, {"NPTRP703"},
                          "2026-10-31T12:00:00+08:00", "Asia/Shanghai", 10)

    def test_strict_window_excludes_missing_slot(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            db = init_state_db(root / "online_state.sqlite3")
            decision = "2026-10-31T12:15:00+08:00"
            from datetime import datetime, timedelta
            from zoneinfo import ZoneInfo
            start = datetime.fromisoformat(decision) - timedelta(hours=24)
            files = []
            import sqlite3
            with sqlite3.connect(db) as conn:
                for i in range(96):
                    sample = (start + timedelta(minutes=15 * i)).isoformat(timespec="seconds")
                    path = root / f"{i}.npz"
                    path.write_bytes(b"x")
                    files.append(path)
                    if i != 42:
                        conn.execute("INSERT INTO raw_slots VALUES(?,?,?,?,?,?,?,?,?)",
                            (sample, str(i), "v1", str(path), "[]", "[]", "{}", "now", "committed"))
            samples, rows, missing = committed_window({"state_dir": str(root), "timezone": "Asia/Shanghai"}, decision)
            self.assertEqual(len(samples), 96)
            self.assertEqual(missing, [samples[42]])

    def test_incomplete_window_does_not_touch_latest_csv(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            init_state_db(root / "online_state.sqlite3")
            cfg = {"state_dir": str(root), "timezone": "Asia/Shanghai"}
            universe = [{"bsn": "1", "pon_key": "OLT|0|0", "onu_id": "000000000001", "ont": "1",
                         "raw_address": "OLT|0|0|1", "s2_splitter_ids_json": '["TEST001S2"]',
                         "s3_splitter_ids_json": "[]"}]
            _save_version(cfg, "bootstrap-test", "bootstrap_existing_topology", universe, [], [], [], "h",
                          extra={"bootstrap_mapping_completeness": "unverified_until_first_complete_api_refresh"})
            out = root / "output"
            out.mkdir()
            (out / "latest.csv").write_text("old ranking\n", encoding="utf-8")
            result = score_anchor(cfg, "2026-10-30T12:15:00+08:00")
            self.assertEqual(result["status"], "waiting_missing_raw")
            self.assertEqual((out / "latest.csv").read_text(encoding="utf-8"), "old ranking\n")

    def test_bootstrap_keeps_frozen_key_and_candidate_order(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            init_state_db(root / "online_state.sqlite3")
            uim = root / "uim.csv"
            write_csv(uim, [
                {"SERVICENO": "B1", "NIDEN": "000000000001", "OLT_ID": "OLT", "OLT_SLOT": "0", "OLT_PORT": "0"},
                {"SERVICENO": "B2", "NIDEN": "000000000002", "OLT_ID": "OLT", "OLT_SLOT": "0", "OLT_PORT": "0"},
            ])
            archive = root / "model.zip"
            archive.write_bytes(b"archive")
            cfg = {"state_dir": str(root), "uim_path": str(uim), "model_package": str(archive),
                   "timezone": "Asia/Shanghai"}
            package = {"keys": [("OLT|0|0", "1"), ("OLT|0|0", "2")],
                       "candidates": [{"object_id": "OLT|0|0::S2::TEST001S2", "pon_key": "OLT|0|0",
                           "stage": "S2", "splitter_core_id": "TEST001S2", "control_basis": "same_pon_other_onus",
                           "affected": np.array([0]), "controls": np.array([1])}],
                       "manifest": {"model_sha256": "model-hash"}}
            manifest = bootstrap_from_model_package(cfg, package)
            active = json.loads((root / "topology" / "active.json").read_text())
            folder = root / "topology" / "versions" / active["version_id"]
            with (folder / "candidates.csv").open(encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(manifest["source"], "bootstrap_model_package_topology")
            with (folder / "universe.csv").open(encoding="utf-8-sig") as f:
                universe_rows = list(csv.DictReader(f))
            self.assertEqual([r["bsn"] for r in universe_rows], ["B1", "B2"])
            self.assertEqual(json.loads(rows[0]["affected"]), [0])
            self.assertEqual(json.loads(rows[0]["controls"]), [1])

    def test_identity_rebind_gets_new_raw_history_id(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            init_state_db(root / "online_state.sqlite3")
            cfg = {"state_dir": str(root), "timezone": "Asia/Shanghai"}
            first = [{"bsn": "OLD", "pon_key": "OLT|0|0", "onu_id": "000000000001", "ont": "1",
                      "raw_address": "OLT|0|0|1", "s2_splitter_ids_json": '["TEST001S2"]',
                      "s3_splitter_ids_json": "[]"}]
            _save_version(cfg, "first", "bootstrap_model_package_topology", first, [], [], [], "old",
                          extra={"bootstrap_mapping_completeness": "frozen_model_package_scope_only"})
            active_path = root / "topology" / "active.json"
            active = json.loads(active_path.read_text())
            version_dir = root / "topology" / "versions" / active["version_id"]
            with (version_dir / "universe.csv").open(encoding="utf-8-sig") as f:
                old_id = int(next(csv.DictReader(f))["raw_identity_id"])
            second = [{"bsn": "NEW", "pon_key": "OLT|0|0", "onu_id": "000000000002", "ont": "1",
                       "raw_address": "OLT|0|0|1", "s2_splitter_ids_json": '["TEST001S2"]',
                       "s3_splitter_ids_json": "[]"}]
            _save_version(cfg, "second", "complete_api_refresh", second, [], [], [], "new")
            active = json.loads(active_path.read_text())
            version_dir = root / "topology" / "versions" / active["version_id"]
            with (version_dir / "universe.csv").open(encoding="utf-8-sig") as f:
                current = next(csv.DictReader(f))
            self.assertNotEqual(int(current["raw_identity_id"]), old_id)
            self.assertEqual(current["history_reset"], "1")
            self.assertTrue(current["identity_start_time"])

    def test_replay_can_pin_an_immutable_topology_version(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            init_state_db(root / "online_state.sqlite3")
            cfg = {"state_dir": str(root), "timezone": "Asia/Shanghai"}
            universe = [{"bsn": "B1", "pon_key": "OLT|0|0", "onu_id": "1", "ont": "1",
                         "raw_address": "OLT|0|0|1", "s2_splitter_ids_json": '["TEST001S2"]',
                         "s3_splitter_ids_json": "[]"}]
            _save_version(cfg, "version-a", "bootstrap_model_package_topology", universe, [], [], [], "a",
                          extra={"bootstrap_mapping_completeness": "frozen_model_package_scope_only"})
            _save_version(cfg, "version-b", "complete_api_refresh", universe, [], [], [], "b")
            pinned, manifest, _, _, _ = _load_active_version(cfg, "version-a")
            active, active_manifest, _, _, _ = _load_active_version(cfg)
            self.assertEqual(pinned["version_id"], "version-a")
            self.assertEqual(manifest["source"], "bootstrap_model_package_topology")
            self.assertEqual(active["version_id"], "version-b")
            self.assertEqual(active_manifest["source"], "complete_api_refresh")

    def test_scoring_writes_phase_timings_and_keeps_zero_observation_candidates(self):
        from datetime import datetime, timedelta
        from zoneinfo import ZoneInfo
        import sqlite3

        class FakeInference:
            def iter_feature_sets(self, offline, present, candidates, batch_size=2048, variants=None):
                yield pd.DataFrame({"object_id": [r["object_id"] for r in candidates]})

            def score_arrays(self, offline, present, candidates, models, batch_size=2048):
                list(self.iter_feature_sets(offline, present, candidates, batch_size=batch_size))
                return {"A": np.asarray([0.7, 0.6])}, np.asarray([0, 0])

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            db_path = init_state_db(root / "online_state.sqlite3")
            cfg = {"state_dir": str(root), "timezone": "Asia/Shanghai",
                   "runtime": {"top_k": 50, "feature_batch_size": 32}}
            universe = [
                {"bsn": "B1", "pon_key": "OLT|0|0", "onu_id": "1", "ont": "1",
                 "raw_address": "OLT|0|0|1", "s2_splitter_ids_json": '["TEST001S2"]',
                 "s3_splitter_ids_json": '["TEST001S3"]'},
                {"bsn": "B2", "pon_key": "OLT|0|0", "onu_id": "2", "ont": "2",
                 "raw_address": "OLT|0|0|2", "s2_splitter_ids_json": '["TEST001S2"]',
                 "s3_splitter_ids_json": '["TEST001S3"]'},
            ]
            _save_version(cfg, "test-score", "complete_api_refresh", universe, [], [], [], "uim")
            active = json.loads((root / "topology" / "active.json").read_text())
            version_dir = root / "topology" / "versions" / active["version_id"]
            with (version_dir / "universe.csv").open(encoding="utf-8-sig") as f:
                identity_ids = [int(r["raw_identity_id"]) for r in csv.DictReader(f)]
            decision = datetime.now(ZoneInfo("Asia/Shanghai")).replace(minute=0, second=0, microsecond=0)
            start = decision - timedelta(hours=24)
            cache_dir = root / "raw_slots"
            cache_dir.mkdir()
            with sqlite3.connect(db_path) as db:
                for i in range(96):
                    sample = (start + timedelta(minutes=15 * i)).isoformat(timespec="seconds")
                    path = cache_dir / f"{i}.npz"
                    np.savez_compressed(path, identity_ids=np.asarray(identity_ids),
                                        offline=np.asarray([i, i], dtype=float),
                                        present=np.asarray([0, 1], dtype=np.uint8))
                    db.execute("INSERT INTO raw_slots VALUES(?,?,?,?,?,?,?,?,?)",
                        (sample, f"f{i}", "v1", str(path), "[]", "[]", "{}", "now", "committed"))
            package = {"models": {"A": {"S2": {}, "S3": {}}}}
            bundle = {"package": package, "inference": FakeInference(),
                      "archive_sha256": "archive", "model_sha256": "model", "model_version": "test"}
            result = score_anchor(cfg, decision.isoformat(timespec="seconds"), model_bundle=bundle)
            self.assertEqual(result["status"], "success")
            for field in ("feature_generation_seconds", "model_scoring_validation_seconds",
                          "publish_seconds", "end_to_end_seconds", "process_peak_rss_mb"):
                self.assertIn(field, result)
            ranking = pd.read_csv(root / "output" / "latest.csv")
            self.assertEqual(set(ranking.stage), {"S2", "S3"})
            self.assertTrue(all("no_onu_observation_in_24h" in mark
                                for mark in ranking.data_quality_mark))

    def test_api_rate_interval_survives_limiter_recreation(self):
        import time
        with tempfile.TemporaryDirectory() as td:
            db_path = init_state_db(Path(td) / "state.sqlite3")
            first = PersistentRateLimiter(db_path, "test-api", 10.0)
            started = time.monotonic()
            first.wait()
            second = PersistentRateLimiter(db_path, "test-api", 10.0)
            second.wait()
            self.assertGreaterEqual(time.monotonic() - started, 0.09)


if __name__ == "__main__":
    unittest.main()
