"""Offline checks with small artificial data. No access to the project run is required."""
import json
import os
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from diagnose import cohort_stats, snapshot, by_onu, older_presence
from frozen_inputs import Slices, current_stamp
from raw_check import inventory, sample_times, scan
from replay_evidence import STEP, rank_summary
from run_diagnostics import input_paths, output_lock, relocate_days, restore, save_checkpoint


class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        files = tempfile.TemporaryDirectory()
        self.addCleanup(files.cleanup)
        self.root = Path(files.name)
        self.end = datetime(2026, 8, 2, 0, 15)

    def caches(self, missing=None):
        days = {}
        for d in ("2026-07-31", "2026-08-01", "2026-08-02"):
            folder = self.root / d
            folder.mkdir()
            slots = list(range(96))
            complete = slots[:]
            if d == "2026-07-31" and missing is not None:
                complete.remove(missing)
            (folder / "manifest.json").write_text(json.dumps(dict(complete_slots=complete, source_slots=slots)))
            values = np.tile(np.arange(96, dtype=float), (3, 1))
            np.save(folder / "offline.npy", np.asfortranarray(values))
            np.save(folder / "present.npy", np.ones_like(values, dtype="uint8"))
            days[d] = dict(folder=str(folder), files=current_stamp(folder))
        return Slices(days, 3)

    def test_cross_day_no_future_and_stamp(self):
        cache = self.caches()
        times, x, _, _ = cache.read(self.end, [1, 2])
        self.assertEqual((times[0], times[-1]), (self.end - STEP*120, self.end - STEP))
        self.assertEqual(x[0, [0, 22, 23, 118, 119]].tolist(), [73, 95, 0, 95, 0])
        path = self.root / "2026-08-02" / "manifest.json"
        path.write_text(path.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "changed"):
            cache.verify()

    def test_project_layout_does_not_merge_duplicate_runs(self):
        project = self.root / "project"
        bundle = project / "workspace/full_network_reverse_relation_store_bundle"
        run = bundle / "run_feature_contract_v1"
        run.mkdir(parents=True)
        (run / "preaug_month_latest.json").touch()
        args = SimpleNamespace(project_root=project, mode="ranks", run=None, cache_root=None, raw_root=None)
        self.assertEqual(input_paths(args), (run.resolve(), (project / "data/uni").resolve(), None))
        args.mode = "all"
        with self.assertRaisesRegex(ValueError, "--cache-root"):
            input_paths(args)
        cache = bundle / "run_original_jun_aug_v2_1/cache"
        cache.mkdir(parents=True)
        self.assertEqual(input_paths(args)[2], cache.resolve())
        another = bundle / "pon-fault-prediction/run_feature_contract_v1"
        another.mkdir(parents=True)
        (another / "preaug_month_latest.json").touch()
        with self.assertRaisesRegex(ValueError, "--run"):
            input_paths(args)
        args.run, args.raw_root, args.cache_root = another, self.root / "raw", self.root / "cache"
        self.assertEqual(input_paths(args), (another.resolve(), args.raw_root.resolve(), args.cache_root.resolve()))
        args.project_root = args.run = args.raw_root = args.cache_root = None
        self.assertEqual(input_paths(args), ((Path.cwd() / "run_feature_contract_v1").resolve(),
                                             Path("/home/dt/pon-fault-prediction/data/uni").resolve(), None))

    def test_migration_preserves_manifest_and_mtime_checks(self):
        original = self.caches()
        before = json.dumps(original.days)
        dest = self.root / "migrated"
        dest.mkdir()
        for day in original.days:
            (self.root / day).rename(dest / day)
        relocated = relocate_days(original.days, dest)
        self.assertEqual(before, json.dumps(original.days))
        self.assertEqual(relocate_days(original.days, None), original.days)
        cache = Slices(relocated, 3)
        _, values, _, _ = cache.read(self.end, [0])
        self.assertEqual(values.shape, (1, 120))
        cache.verify()
        day = "2026-08-02"
        p = dest / day / "present.npy"
        s = p.stat()
        os.utime(p, ns=(s.st_atime_ns, s.st_mtime_ns + 2_000_000_000))
        with self.assertRaisesRegex(ValueError, "present.npy.mtime_ns"):
            cache.day(day, [0])
        with self.assertRaisesRegex(ValueError, "Unexpected cache date"):
            relocate_days({day: original.days["2026-08-01"]}, dest)

    def test_incomplete_prior_history_and_slice_verification(self):
        cache = self.caches()
        summary, history = older_presence(cache, self.end, [0])
        self.assertFalse(summary["prior_history_complete"])
        self.assertEqual(summary["prior_24h_to_7d_slots_checked"], 97)
        self.assertEqual(summary["prior_latest_seen"], str(self.end - STEP * 97))
        self.assertTrue(history)
        proof = cache.trace
        cache.verify_slices(proof)
        proof[0]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "slice content changed"):
            cache.verify_slices(proof)

    def test_missing_extra_history_rejected(self):
        cache = self.caches(missing=73)
        with self.assertRaisesRegex(ValueError, "missing slots"):
            cache.read(self.end, [0])

    def test_empty_control_is_distinct(self):
        x = np.empty((0, 120))
        s = snapshot(x, x.astype(bool), 120)
        self.assertIsNone(s["present_fraction"])
        self.assertIsNone(s["delta_median"])
        self.assertEqual(s["members"], 0)

    def test_counter_decrease_vs_signed_delta_and_absence(self):
        x = np.full((3, 120), np.nan)
        m = np.zeros_like(x, dtype=bool)
        x[0, :96] = 100
        x[0, 96:] = 99
        m[:2] = True
        result = cohort_stats(x, m)
        self.assertEqual(result["negative_cells_6h"], 24)
        self.assertEqual(result["adjacent_decreases_6h"], 1)
        self.assertEqual(result["present_without_counter_24h"], 96)
        self.assertEqual(result["observed_onus_24h"], 2)
        self.assertEqual(result["paired_onus_6h"], 1)
        before = snapshot(x, m, 96)
        x[:, 96:] = 1000
        self.assertEqual(before, snapshot(x, m, 96))
        self.assertEqual(snapshot(x, m, 120)["delta_median"], 900)

    def test_onu_mask_not_numeric(self):
        x = np.full((1, 120), np.nan)
        masks = np.ones_like(x, dtype=bool)
        row = by_onu({}, list(range(120)), x, masks, {"affected": [0], "controls": []}, [25])[0]
        self.assertEqual(row["cache_row"], 25)
        self.assertEqual(row["numeric_mask_120"], "b" + "0" * 120)
        self.assertIsNone(row["last_delta"])
        self.assertEqual(row["present_slots_24h"], 96)

    def test_confirmed_on_second_decision(self):
        pts = [dict(rank=r, within_6h=i > 0, decision_time=str(i), risk_score=0.1, cutoff_score=0.2,
                    score_shortfall=0.1, cutoff_id="c", cutoff_ties=1, lost_cutoff_tie=False, observed_24h=2)
               for i, r in enumerate((1, 15, 50, 130))]
        s = rank_summary(pts)
        self.assertEqual(s["best_rank_6h"], 15)
        self.assertEqual(s["confirmation_6h"], "2")
        self.assertEqual(s["top50_points_6h"], 2)

    def test_raw_uni_rows_and_unknown_keys(self):
        p = self.root / "olt_202608020015_uni_port.csv"
        p.write_text("system_time,system_name,gpon_uni_onu,gpon_uni_port,pmp_gpon_nni_offline_times\n"
                     "2026-08-02 00:15,O-LT_MA,0.01.2.03,0.1.2,NA\n"
                     "2026-08-02 00:15,OLT,0.1.2.3,0.1.2,4\n"
                     "2026-08-02 00:15,OLT,0.1.2.5,0.1.2,8\n"
                     "2026-08-02 00:15,OLT,0.1.3.9,0.1.3,5\n")
        self.assertEqual(len(inventory(self.root, str(self.end))), 1)
        result = scan(p, self.end, "OLT|1|2", {"OLT|1|2|3"}, {"OLT|1|2|3"})
        self.assertEqual(result["raw_target_keys"], 1)
        self.assertEqual(result["raw_numeric_target_keys"], 1)
        self.assertEqual(result["raw_extra_pon_keys"], 1)
        self.assertEqual(result["raw_other_pons_same_olt_keys"], 1)
        self.assertEqual(result["mismatched_olt_times"], 0)
        self.assertEqual(result["raw_target_matching_time_and_port_keys"], 1)
        mismatch = scan(p, self.end - STEP, "OLT|1|2", {"OLT|1|2|3"}, {"OLT|1|2|3"})
        self.assertEqual(mismatch["raw_target_matching_time_and_port_keys"], 0)
        self.assertNotIn("raw_matching_time_and_port_cache_absent", mismatch["evidence"])

    def test_sampling_is_causal(self):
        rows = [dict(in_primary_window=i >= 24, other_same_pon_present=i, other_pons_same_olt_present=0)
                for i in range(120)]
        self.assertEqual(sample_times(rows, 2), [rows[119], rows[71]])
        self.assertEqual(sample_times(rows, 0), [])

    def test_no_output_in_source_and_checkpoint_integrity(self):
        with self.assertRaisesRegex(ValueError, "separate"):
            with output_lock(self.root / "inner", [self.root]):
                self.fail()
        path = self.root / "checkpoint.json"
        save_checkpoint(path, "one", dict(data=42))
        self.assertEqual(restore(path, "one"), dict(data=42))
        self.assertIsNone(restore(path, "two"))
        path.write_text(path.read_text().replace("42", "43"))
        with self.assertRaisesRegex(ValueError, "Damaged"):
            restore(path, "one")


if __name__ == "__main__":
    unittest.main()
