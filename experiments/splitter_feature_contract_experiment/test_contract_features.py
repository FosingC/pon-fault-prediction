"""Portable math and schema tests for the A-D feature contract."""
from __future__ import annotations

import warnings
import unittest

import numpy as np
import pandas as pd

import contract_features as features


BANDS = {
    "0-1h": (-60, 0),
    "1-2h": (-120, -60),
    "2-4h": (-240, -120),
    "4-6h": (-360, -240),
}
SIGNALS = (
    "offline_delta_median",
    "offline_delta_positive_fraction",
    "offline_reset_fraction",
)
STATS = ("last", "median", "max", "min")


def _candidate(object_id, affected, controls, stage="S3"):
    return {
        "object_id": object_id,
        "pon_key": "OLT|1|2|3",
        "stage": stage,
        "splitter_core_id": "SPLITTER" + stage,
        "control_basis": "same_pon_other_onus",
        "affected": np.asarray(affected, dtype=np.int64),
        "controls": np.asarray(controls, dtype=np.int64),
    }


def _old_reference(offline, present, members):
    """Frozen cohort_features math from the old implementation, kept local."""
    members = np.asarray(members, dtype=np.int64)
    expected = len(members)
    rows = offline[members] if expected else np.empty((0, 96), dtype=np.float64)
    seen = present[members].astype(bool) if expected else np.empty((0, 96), dtype=bool)
    out = {}
    out["baseline__coverage_fraction"] = (
        min(1.0, seen[:, :72].sum() / (expected * 72)) if expected else 0.0
    )
    out["baseline__active_onu_fraction"] = (
        float(seen[:, :72].any(axis=1).mean()) if expected else 0.0
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        baseline = np.nanmedian(rows[:, :72], axis=1) if expected else np.empty(0)
    delta = rows - baseline[:, None]
    offsets = np.arange(-96, 0) * 15
    recent = delta[:, 73:]
    recent_counts = seen[:, 73:].sum(axis=0)
    valid_slots = np.isfinite(recent).any(axis=0) & (recent_counts > 0)
    signal_values = np.full((3, 23), np.nan)
    if valid_slots.any():
        values = recent[:, valid_slots]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            signal_values[0, valid_slots] = np.nanmedian(values, axis=0)
        signal_values[1, valid_slots] = (values > 0).sum(axis=0) / recent_counts[valid_slots]
        signal_values[2, valid_slots] = (values < 0).sum(axis=0) / recent_counts[valid_slots]
    for band, (left, right) in BANDS.items():
        columns = np.flatnonzero((offsets > left) & (offsets <= right))
        band_seen = seen[:, columns]
        scheduled = int((right - left) / 15)
        out[f"{band}__coverage_fraction"] = (
            min(1.0, band_seen.sum() / (expected * scheduled)) if expected else 0.0
        )
        out[f"{band}__active_onu_fraction"] = (
            float(band_seen.any(axis=1).mean()) if expected else 0.0
        )
        observed = np.flatnonzero(band_seen.any(axis=0))
        out[f"{band}__latest_age_minutes"] = (
            float(-offsets[columns[observed[-1]]])
            if len(observed) else float(abs(left) + 15)
        )
        for signal, series in zip(SIGNALS, signal_values[:, columns - 73]):
            finite_values = series[np.isfinite(series)]
            for stat in STATS:
                key = f"{band}__{signal}__{stat}"
                if len(finite_values) == 0:
                    out[key] = np.nan
                elif stat == "last":
                    out[key] = finite_values[-1]
                elif stat == "median":
                    out[key] = float(np.median(finite_values))
                elif stat == "max":
                    out[key] = float(max(finite_values))
                else:
                    out[key] = float(min(finite_values))
    return out


def _collect(offline, present, candidates, **kwargs):
    return list(features.iter_feature_sets(offline, present, candidates, **kwargs))


class ContractFeatureTests(unittest.TestCase):
    def test_column_contract_and_manifest(self):
        self.assertEqual(len(features.BASE_COLUMNS), 186)
        self.assertEqual(len(features.QUALITY_COLUMNS), 84)
        self.assertEqual(len(features.columns_for("S2", "A")), 62)
        self.assertEqual(len(features.columns_for("S2", "B")), 62)
        self.assertEqual(len(features.columns_for("S2", "C")), 90)
        self.assertEqual(len(features.columns_for("S2", "D")), 90)
        self.assertEqual(len(features.columns_for("S3", "A")), 186)
        self.assertEqual(len(features.columns_for("S3", "B")), 186)
        self.assertEqual(len(features.columns_for("S3", "C")), 270)
        self.assertEqual(len(features.columns_for("S3", "D")), 270)
        self.assertEqual(features.BASE_COLUMNS[:62], tuple(f"affected__{key}" for key in features.BASE_KEYS))
        self.assertEqual(features.BASE_COLUMNS[62:124], tuple(f"peer__{key}" for key in features.BASE_KEYS))
        self.assertEqual(features.BASE_COLUMNS[124:], tuple(f"contrast__{key}" for key in features.BASE_KEYS))
        manifest = features.schema_manifest()
        self.assertEqual(manifest["raw_inputs"], ["offline", "present"])
        self.assertEqual(manifest["base_columns"], list(features.BASE_COLUMNS))
        self.assertEqual(manifest["quality_columns"], list(features.QUALITY_COLUMNS))
        self.assertEqual(manifest["windows"]["A"]["bands"]["0-1h"]["selected_slots"], 3)
        self.assertEqual(manifest["windows"]["B"]["bands"]["0-1h"]["selected_slots"], 4)
        self.assertEqual(manifest["windows"]["A"]["bands"]["4-6h"]["selected_slots"], 8)
        self.assertEqual(manifest["windows"]["B"]["bands"]["4-6h"]["selected_slots"], 8)
        self.assertEqual(manifest["windows"]["B"]["bands"]["4-6h"]["indices"][0], 72)
        self.assertNotIn(72, manifest["windows"]["A"]["bands"]["4-6h"]["indices"])
        self.assertIn(92, manifest["windows"]["B"]["bands"]["0-1h"]["indices"])
        self.assertNotIn(92, manifest["windows"]["B"]["bands"]["1-2h"]["indices"])

    def test_a_matches_frozen_reference_for_all_186_columns(self):
        n = 5
        offline = np.full((n, 96), np.nan, dtype=np.float64)
        present = np.zeros((n, 96), dtype=np.uint8)
        histories = (
            [10.0, 10.0, 11.0],
            [1.0, 3.0],
            [-2.0, -1.0, 0.0, 4.0],
            [20.0],
            [],
        )
        for onu, values in enumerate(histories):
            for slot, value in enumerate(values):
                offline[onu, slot] = value
                present[onu, slot] = 1
        # Populate all four windows with uneven missingness and signed deltas.
        for onu in range(n):
            for slot in range(72, 96):
                if (slot + onu) % (2 + onu % 3) != 0:
                    baseline = np.nanmedian(offline[onu, :72]) if np.isfinite(offline[onu, :72]).any() else np.nan
                    if np.isfinite(baseline):
                        offline[onu, slot] = baseline + ((slot % 7) - 3) * (onu + 1)
                        present[onu, slot] = 1
        candidate = _candidate("S3::A", [0, 1, 2, 3], [4])
        frames = _collect(offline, present, [candidate])[0]
        row = frames["A"].iloc[0]
        affected_ref = _old_reference(offline, present, candidate["affected"])
        peer_ref = _old_reference(offline, present, candidate["controls"])
        for key in features.BASE_KEYS:
            self.assertEqual(row[f"affected__{key}"], affected_ref[key]) if np.isfinite(affected_ref[key]) else self.assertTrue(np.isnan(row[f"affected__{key}"]))
            self.assertEqual(row[f"peer__{key}"], peer_ref[key]) if np.isfinite(peer_ref[key]) else self.assertTrue(np.isnan(row[f"peer__{key}"]))
            if np.isfinite(affected_ref[key]) and np.isfinite(peer_ref[key]):
                self.assertEqual(row[f"contrast__{key}"], affected_ref[key] - peer_ref[key])
            else:
                self.assertTrue(np.isnan(row[f"contrast__{key}"]))
        self.assertEqual(tuple(frames["A"].columns[8:]), features.BASE_COLUMNS)

    def test_b_uses_complete_left_closed_bands_and_c_is_exact_a_prefix(self):
        offline = np.full((1, 96), np.nan, dtype=np.float64)
        present = np.zeros((1, 96), dtype=np.uint8)
        offline[0, 0] = 0.0
        present[0, 0] = 1
        for slot in range(72, 96):
            offline[0, slot] = float(slot - 71)
            present[0, slot] = 1
        original_offline, original_present = offline.copy(), present.copy()
        candidate = _candidate("S2::boundary", [0], [], stage="S2")
        frames = _collect(offline, present, [candidate])[0]
        a, b, c, d = (frames[name].iloc[0] for name in features.VARIANTS)
        for band in BANDS:
            self.assertEqual(a[f"affected__{band}__coverage_fraction"], .75 if band == "0-1h" else 1.0)
            self.assertEqual(b[f"affected__{band}__coverage_fraction"], 1.0)
        self.assertNotEqual(a["affected__4-6h__offline_delta_median__last"], b["affected__4-6h__offline_delta_median__last"])
        for column in features.BASE_COLUMNS:
            self.assertEqual(c[column], a[column]) if np.isfinite(a[column]) else self.assertTrue(np.isnan(c[column]))
            self.assertEqual(d[column], b[column]) if np.isfinite(b[column]) else self.assertTrue(np.isnan(d[column]))
        self.assertEqual(tuple(frames["C"].columns[8:8 + 186]), features.BASE_COLUMNS)
        self.assertTrue(np.array_equal(offline, original_offline, equal_nan=True))
        self.assertTrue(np.array_equal(present, original_present))

    def test_quality_counts_missing_baselines_pairs_and_single_samples(self):
        offline = np.full((4, 96), np.nan, dtype=np.float64)
        present = np.zeros((4, 96), dtype=np.uint8)
        baseline_values = {0: [10.0], 1: [2.0, 4.0], 2: [], 3: [1.0, 3.0, 5.0]}
        for onu, values in baseline_values.items():
            for slot, value in enumerate(values):
                offline[onu, slot] = value
                present[onu, slot] = 1
        # Latest 0-1h slot: one numeric pair, one present NaN, one numeric
        # counter without a finite baseline, and one absent ONU.
        offline[0, 95], present[0, 95] = 11.0, 1
        present[1, 95] = 1
        offline[2, 95], present[2, 95] = 100.0, 1
        # B's 4-6h left boundary has a valid pair at T-360.
        offline[0, 72], present[0, 72] = 8.0, 1
        candidate = _candidate("S3::quality", [0, 1, 2, 3], [])
        row = _collect(offline, present, [candidate])[0]["D"].iloc[0]
        self.assertAlmostEqual(row["affected__quality__baseline__numeric_coverage_fraction"], 6 / (4 * 72))
        self.assertEqual(row["affected__quality__baseline__finite_baseline_onu_fraction"], 0.75)
        self.assertEqual(row["affected__quality__baseline__finite_samples_median"], 1.5)
        self.assertEqual(row["affected__quality__baseline__single_sample_onu_fraction"], 0.25)
        self.assertAlmostEqual(row["affected__quality__0-1h__numeric_fraction_of_present"], 2 / 3)
        self.assertAlmostEqual(row["affected__quality__0-1h__pair_fraction_of_present"], 1 / 3)
        self.assertEqual(row["affected__quality__0-1h__latest_slot_numeric_onu_fraction"], 0.5)
        self.assertEqual(row["affected__quality__0-1h__latest_slot_pair_onu_fraction"], 0.25)
        self.assertEqual(row["affected__quality__0-1h__latest_counter_age_minutes"], 15.0)
        self.assertEqual(row["affected__quality__0-1h__latest_delta_age_minutes"], 15.0)
        self.assertEqual(row["affected__quality__4-6h__latest_counter_age_minutes"], 360.0)
        self.assertEqual(row["affected__quality__4-6h__latest_delta_age_minutes"], 360.0)
        self.assertTrue(np.isnan(row["affected__quality__1-2h__numeric_fraction_of_present"]))
        self.assertTrue(np.isnan(row["affected__quality__1-2h__pair_fraction_of_present"]))
        self.assertTrue(np.isnan(row["affected__quality__1-2h__latest_counter_age_minutes"]))
        self.assertTrue(np.isnan(row["contrast__quality__1-2h__numeric_fraction_of_present"]))

        row_a = _collect(offline, present, [candidate])[0]["C"].iloc[0]
        self.assertTrue(np.isnan(row_a["affected__quality__4-6h__latest_counter_age_minutes"]))
        self.assertEqual(row_a["affected__quality__4-6h__latest_slot_numeric_onu_fraction"], 0.0)

    def test_negative_deltas_are_preserved_and_empty_cohorts_keep_contract(self):
        offline = np.full((1, 96), np.nan, dtype=np.float64)
        present = np.zeros((1, 96), dtype=np.uint8)
        offline[0, 0] = 10.0
        present[0, 0] = 1
        offline[0, 95] = 8.0
        present[0, 95] = 1
        candidate = _candidate("S2::negative", [0], [], stage="S2")
        row = _collect(offline, present, [candidate])[0]["A"].iloc[0]
        self.assertEqual(row["affected__0-1h__offline_delta_median__last"], -2.0)
        self.assertEqual(row["affected__0-1h__offline_reset_fraction__last"], 1.0)
        self.assertEqual(row["affected__0-1h__offline_delta_positive_fraction__last"], 0.0)
        self.assertEqual(row["peer__baseline__coverage_fraction"], 0.0)
        self.assertEqual(row["peer__baseline__active_onu_fraction"], 0.0)
        self.assertEqual(row["peer__0-1h__latest_age_minutes"], 75.0)
        self.assertTrue(np.isnan(row["peer__0-1h__offline_delta_median__last"]))

        empty = _candidate("empty", [], [])
        zero_offline = np.empty((0, 96), dtype=np.float64)
        zero_present = np.empty((0, 96), dtype=np.uint8)
        empty_row = _collect(zero_offline, zero_present, [empty])[0]["C"].iloc[0]
        self.assertEqual(empty_row["affected__quality__baseline__numeric_coverage_fraction"], 0.0)
        self.assertEqual(empty_row["affected__quality__baseline__finite_samples_median"], 0.0)
        self.assertTrue(np.isnan(empty_row["affected__quality__0-1h__numeric_fraction_of_present"]))
        self.assertTrue(np.isnan(empty_row["affected__quality__0-1h__latest_delta_age_minutes"]))

    def test_ragged_batches_and_cell_budgets_produce_identical_frames(self):
        rng = np.random.default_rng(13)
        offline = np.full((12, 96), np.nan, dtype=np.float64)
        present = np.zeros((12, 96), dtype=np.uint8)
        for onu in range(12):
            history_count = onu % 5
            recent_start = 72 + (onu % 4)
            for slot in range(history_count):
                offline[onu, slot] = float(onu + slot)
                present[onu, slot] = 1
            for slot in range(recent_start, 96):
                if rng.random() < 0.65:
                    present[onu, slot] = 1
                    if rng.random() < 0.8:
                        baseline = np.nanmedian(offline[onu, :72]) if np.isfinite(offline[onu, :72]).any() else np.nan
                        if np.isfinite(baseline):
                            offline[onu, slot] = baseline + float(rng.integers(-5, 6))
        candidates = [
            _candidate("one", [0], [1, 2, 3]),
            _candidate("two", [4, 5, 6, 7, 8], [9]),
            _candidate("three", [10, 11], []),
        ]
        large_batches = _collect(offline, present, candidates, batch_size=16, cell_budget=100_000)
        tiny_batches = _collect(offline, present, candidates, batch_size=1, cell_budget=96)
        for variant in features.VARIANTS:
            large = pd.concat([batch[variant] for batch in large_batches], ignore_index=True)
            tiny = pd.concat([batch[variant] for batch in tiny_batches], ignore_index=True)
            pd.testing.assert_frame_equal(large, tiny, check_exact=True)

    def test_input_and_candidate_contract_rejects_invalid_values(self):
        offline = np.full((2, 96), np.nan, dtype=np.float64)
        present = np.zeros((2, 96), dtype=np.uint8)
        candidate = _candidate("valid", [0], [1])
        with self.assertRaisesRegex(ValueError, "shape"):
            list(features.iter_feature_sets(offline[:, :95], present[:, :95], [candidate]))
        bad_present = present.copy()
        bad_present[0, 0] = 2
        with self.assertRaisesRegex(ValueError, "0/1"):
            list(features.iter_feature_sets(offline, bad_present, [candidate]))
        bad_offline = offline.copy()
        bad_offline[0, 0] = np.inf
        with self.assertRaisesRegex(ValueError, "infinity"):
            list(features.iter_feature_sets(bad_offline, present, [candidate]))
        bad_offline = offline.copy()
        bad_offline[0, 0] = 3.0
        with self.assertRaisesRegex(ValueError, "present == 1"):
            list(features.iter_feature_sets(bad_offline, present, [candidate]))
        with self.assertRaisesRegex(ValueError, "outside"):
            list(features.iter_feature_sets(offline, present, [_candidate("bad", [-1], [])]))
        with self.assertRaisesRegex(ValueError, "integers"):
            list(features.iter_feature_sets(offline, present, [dict(candidate, affected=[0.0])]))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            list(features.iter_feature_sets(offline, present, [_candidate("same", [], []), _candidate("same", [], [])]))
        with self.assertRaisesRegex(ValueError, "duplicate ONU"):
            list(features.iter_feature_sets(offline, present, [_candidate("bad", [0, 0], [])]))


if __name__ == "__main__":
    unittest.main()
