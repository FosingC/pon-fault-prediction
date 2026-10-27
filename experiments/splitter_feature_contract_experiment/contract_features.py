"""Contracted A/B availability features and C/D data-quality extensions.

The extractor operates only on the cached ``offline`` and ``present`` arrays.
It keeps the frozen A formulas and column order, while B moves to complete
left-closed/right-open 15-minute bands. C and D append cohort quality fields
for the corresponding A and B window rules.
"""
from __future__ import annotations

import operator
import warnings
from collections import defaultdict
from collections.abc import Iterable, Mapping

import numpy as np
import pandas as pd

VARIANTS = ("A", "B", "C", "D")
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
SLOT_OFFSETS = (np.arange(96, dtype=np.int16) - 96) * 15
BASE_KEYS = (
    "baseline__coverage_fraction",
    "baseline__active_onu_fraction",
    *(
        key
        for band in BANDS
        for key in (
            f"{band}__coverage_fraction",
            f"{band}__active_onu_fraction",
            f"{band}__latest_age_minutes",
            *(
                f"{band}__{signal}__{stat}"
                for signal in SIGNALS
                for stat in STATS
            ),
        )
    ),
)
BASE_COLUMNS = tuple(
    f"{prefix}__{key}"
    for prefix in ("affected", "peer", "contrast")
    for key in BASE_KEYS
)
QUALITY_KEYS = (
    "quality__baseline__numeric_coverage_fraction",
    "quality__baseline__finite_baseline_onu_fraction",
    "quality__baseline__finite_samples_median",
    "quality__baseline__single_sample_onu_fraction",
    *(
        key
        for band in BANDS
        for key in (
            f"quality__{band}__numeric_fraction_of_present",
            f"quality__{band}__pair_fraction_of_present",
            f"quality__{band}__latest_slot_numeric_onu_fraction",
            f"quality__{band}__latest_slot_pair_onu_fraction",
            f"quality__{band}__latest_counter_age_minutes",
            f"quality__{band}__latest_delta_age_minutes",
        )
    ),
)
QUALITY_COLUMNS = tuple(
    f"{prefix}__{key}"
    for prefix in ("affected", "peer", "contrast")
    for key in QUALITY_KEYS
)
METADATA_COLUMNS = (
    "object_id",
    "pon_key",
    "stage",
    "splitter_core_id",
    "control_basis",
    "affected_onus",
    "control_onus",
    "affected_observed_24h",
)

assert len(BASE_KEYS) == 62
assert len(BASE_COLUMNS) == 186
assert len(QUALITY_KEYS) == 28
assert len(QUALITY_COLUMNS) == 84


def _variant(value: str) -> str:
    if not isinstance(value, str) or value not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}, got {value!r}")
    return value


def columns_for(stage: str, variant: str, base_columns=None) -> list[str]:
    """Resolve model input order separately from the extractor frame layout.

    Frozen pipelines may use key-interleaved affected/peer/contrast columns.
    Keep that exact order; only the feature set is fixed by this module.
    """
    variant = _variant(variant)
    if stage not in ("S2", "S3"):
        raise ValueError(f"stage must be 'S2' or 'S3', got {stage!r}")
    expected = [f"affected__{key}" for key in BASE_KEYS] if stage == "S2" else list(BASE_COLUMNS)
    if base_columns is None:
        columns = list(expected)
    else:
        if isinstance(base_columns, (str, bytes)):
            raise ValueError("Frozen model columns must be an ordered list of names")
        columns = list(base_columns)
        if not all(isinstance(c, str) for c in columns):
            raise ValueError("Frozen model columns must contain only string names")
        if len(columns) != len(set(columns)):
            raise ValueError(f"Duplicate frozen {stage} model columns")
        missing, extra = sorted(set(expected)-set(columns)), sorted(set(columns)-set(expected))
        if missing or extra:
            raise ValueError(f"Frozen {stage} feature set differs: expected={len(expected)}, actual={len(columns)}, "
                             f"missing={missing[:8]}, unexpected={extra[:8]}")
    if variant in ("C", "D"):
        if stage == "S2":
            columns.extend(f"affected__{key}" for key in QUALITY_KEYS)
        else:
            columns.extend(QUALITY_COLUMNS)
    return columns


def _window_columns(variant: str) -> dict[str, np.ndarray]:
    predicate = (lambda offsets, left, right: (offsets > left) & (offsets <= right)) \
        if variant in ("A", "C") else \
        (lambda offsets, left, right: (offsets >= left) & (offsets < right))
    return {
        band: np.flatnonzero(predicate(SLOT_OFFSETS, left, right))
        for band, (left, right) in BANDS.items()
    }


def schema_manifest(base_columns_by_stage=None) -> dict:
    """Describe the exact public schema, formulas, windows, and raw inputs."""
    windows = {}
    for variant in VARIANTS:
        mode = "left_open_right_closed" if variant in ("A", "C") else "left_closed_right_open"
        columns = _window_columns(variant)
        windows[variant] = {
            "interval_rule": mode,
            "bands": {
                band: {
                    "left_minutes": left,
                    "right_minutes": right,
                    "indices": columns[band].astype(int).tolist(),
                    "offset_minutes": SLOT_OFFSETS[columns[band]].astype(int).tolist(),
                    "selected_slots": int(len(columns[band])),
                    "coverage_denominator_slots": int((right - left) // 15),
                }
                for band, (left, right) in BANDS.items()
            },
        }
    return {
        "schema": "splitter_feature_contract_v1",
        "raw_inputs": ["offline", "present"],
        "input_contract": {
            "offline_shape": ["ONU", 96],
            "offline_dtype": "float64",
            "present_shape": ["ONU", 96],
            "present_values": [0, 1],
            "slot_minutes": 15,
            "offset_formula": "(slot_index - 96) * 15",
            "index_0_offset_minutes": -1440,
            "index_95_offset_minutes": -15,
            "baseline_indices": list(range(72)),
            "baseline_rule": "per-ONU nanmedian over offline[:, :72], with no minimum support",
            "unseen_rule": "present == 0 requires offline to be NaN; finite unseen values are rejected",
            "infinity_rule": "offline may contain NaN, but not positive or negative infinity",
        },
        "variants": {
            "A": "frozen open-left/closed-right bands",
            "B": "complete closed-left/open-right bands",
            "C": "A features followed by cohort quality features",
            "D": "B features followed by cohort quality features",
        },
        "windows": windows,
        "base_column_keys": list(BASE_KEYS),
        "base_columns": list(BASE_COLUMNS),
        "quality_column_keys": list(QUALITY_KEYS),
        "quality_columns": list(QUALITY_COLUMNS),
        "public_columns_by_variant": {
            variant: list(BASE_COLUMNS) + (list(QUALITY_COLUMNS) if variant in ("C", "D") else [])
            for variant in VARIANTS
        },
        "model_input_order_source": "extractor_default" if base_columns_by_stage is None else "frozen_source_control",
        "model_input_columns": {
            stage: {variant: columns_for(stage, variant, None if base_columns_by_stage is None else base_columns_by_stage[stage])
                    for variant in VARIANTS}
            for stage in ("S2", "S3")
        },
        "formulae": {
            "baseline_coverage": "present cells in baseline indices / (cohort ONU count * 72); empty cohort is 0",
            "baseline_active": "fraction of cohort ONUs with any present baseline slot; empty cohort is 0",
            "band_coverage": "present cells in selected band / (cohort ONU count * nominal band duration / 15; legacy A/C 0-1h selects 3 slots but divides by 4); empty cohort is 0",
            "band_active": "fraction of cohort ONUs with any present slot in the selected band; empty cohort is 0",
            "band_latest_age": "age in minutes of the latest present band slot; if none, abs(left edge) + 15",
            "per_onu_baseline": "np.nanmedian of finite offline values in indices 0..71; zero samples gives NaN",
            "delta": "offline minus that ONU's per-ONU baseline; negative values are retained",
            "offline_delta_median": "per-slot median of finite cohort deltas",
            "offline_delta_positive_fraction": "count(delta > 0) / present ONU count for that slot",
            "offline_reset_fraction": "count(delta < 0) / present ONU count for that slot",
            "signal_slot_validity": "slot needs at least one present ONU and one finite delta; otherwise signals are NaN",
            "signal_stats": "last finite slot, median, max, and min of valid per-slot cohort signals, in that order",
            "quality_baseline_numeric_coverage": "count(present & finite offline in indices 0..71) / (cohort ONU count * 72); empty cohort is 0",
            "quality_baseline_finite_baseline_fraction": "fraction of cohort ONUs with a finite per-ONU baseline; empty cohort is 0",
            "quality_baseline_finite_samples_median": "median per-ONU finite offline count in indices 0..71; empty cohort is 0",
            "quality_baseline_single_sample_fraction": "fraction of cohort ONUs with exactly one finite baseline sample; empty cohort is 0",
            "quality_band_numeric_fraction": "count(present & finite offline in band) / present count in band; no present cells gives NaN",
            "quality_band_pair_fraction": "count(present & finite offline & finite baseline in band) / present count in band; no present cells gives NaN",
            "quality_band_latest_slot_fractions": "fraction of cohort ONUs finite-and-present (numeric or paired) in the band's final scheduled slot; empty cohort is 0",
            "quality_band_latest_ages": "age of the last finite-and-present counter or finite-baseline pair in the band; no sample gives NaN",
            "contrast": "affected minus peer, only where both cohort values are finite; otherwise NaN",
        },
        "metadata_columns": list(METADATA_COLUMNS),
        "frame_layout": {
            "A_or_B": list(METADATA_COLUMNS) + list(BASE_COLUMNS),
            "C_or_D": list(METADATA_COLUMNS) + list(BASE_COLUMNS) + list(QUALITY_COLUMNS),
        },
    }


def _positive_integer(value, name: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a positive integer")
    try:
        result = operator.index(value)
    except TypeError as error:
        raise ValueError(f"{name} must be a positive integer") from error
    if result < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(result)


def _validate_arrays(offline, present) -> tuple[np.ndarray, np.ndarray]:
    offline = np.asarray(offline)
    present = np.asarray(present)
    if offline.ndim != 2 or offline.shape[1:] != (96,):
        raise ValueError("offline must have shape (ONU, 96)")
    if present.shape != offline.shape:
        raise ValueError("present must have the same (ONU, 96) shape as offline")
    if offline.dtype != np.dtype(np.float64):
        raise ValueError("offline must have dtype float64")
    if not (np.issubdtype(present.dtype, np.number) or np.issubdtype(present.dtype, np.bool_)):
        raise ValueError("present must contain only 0/1 values")
    # Check bounded row slices so validation does not allocate a full-network mask.
    for start in range(0, len(offline), 8192):
        stop = min(len(offline), start + 8192)
        offline_chunk = offline[start:stop]
        present_chunk = present[start:stop]
        if np.isinf(offline_chunk).any():
            raise ValueError("offline cannot contain positive or negative infinity")
        if not np.logical_or(present_chunk == 0, present_chunk == 1).all():
            raise ValueError("present must contain only 0/1 values")
        unseen_finite = (present_chunk == 0) & np.isfinite(offline_chunk)
        if unseen_finite.any():
            raise ValueError("finite offline values require present == 1")
    return offline, present


def _member_indices(value, field: str, n_onus: int) -> np.ndarray:
    members = np.asarray(value)
    if members.ndim != 1:
        raise ValueError(f"candidate {field} must be a one-dimensional ONU index array")
    if members.size == 0:
        return np.empty(0, dtype=np.int64)
    if not np.issubdtype(members.dtype, np.integer) or np.issubdtype(members.dtype, np.bool_):
        raise ValueError(f"candidate {field} indices must be integers")
    if np.any(members < 0) or np.any(members >= n_onus):
        raise ValueError(f"candidate {field} contains an ONU index outside [0, {n_onus})")
    normalized = np.sort(members.astype(np.int64, copy=True))
    if len(normalized) > 1 and np.any(normalized[1:] == normalized[:-1]):
        raise ValueError(f"candidate {field} contains duplicate ONU indices")
    return normalized


def _validate_candidates(candidates, n_onus: int) -> list[dict]:
    try:
        rows = list(candidates)
    except TypeError as error:
        raise ValueError("candidates must be an iterable of candidate mappings") from error
    seen_ids = set()
    normalized = []
    required = (*METADATA_COLUMNS[:5], "affected", "controls")
    for index, candidate in enumerate(rows):
        if not isinstance(candidate, Mapping):
            raise ValueError(f"candidate {index} must be a mapping")
        missing = [key for key in required if key not in candidate]
        if missing:
            raise ValueError(f"candidate {index} is missing required field(s): {missing}")
        object_id = candidate["object_id"]
        if not isinstance(object_id, str) or not object_id:
            raise ValueError(f"candidate {index} object_id must be a non-empty string")
        if object_id in seen_ids:
            raise ValueError(f"duplicate candidate identity object_id: {object_id!r}")
        seen_ids.add(object_id)
        if candidate["stage"] not in ("S2", "S3"):
            raise ValueError(f"candidate {object_id!r} stage must be 'S2' or 'S3'")
        item = dict(candidate)
        item["affected"] = _member_indices(candidate["affected"], "affected", n_onus)
        item["controls"] = _member_indices(candidate["controls"], "controls", n_onus)
        normalized.append(item)
    return normalized


def _baseline_once(offline: np.ndarray, chunk_rows: int = 8192) -> np.ndarray:
    result = np.empty(len(offline), dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for start in range(0, len(offline), chunk_rows):
            result[start:start + chunk_rows] = np.nanmedian(offline[start:start + chunk_rows, :72], axis=1)
    return result


def _safe_fraction(numerator: np.ndarray, denominator: np.ndarray, empty: float = np.nan) -> np.ndarray:
    numerator = np.asarray(numerator, dtype=np.float64)
    denominator = np.asarray(denominator, dtype=np.float64)
    output = np.full(np.broadcast_shapes(numerator.shape, denominator.shape), empty, dtype=np.float64)
    np.divide(numerator, denominator, out=output, where=denominator > 0)
    return output


def _latest_ages(mask: np.ndarray, columns: np.ndarray, fallback: float) -> np.ndarray:
    n_groups = mask.shape[0]
    last = np.max(np.where(mask, np.arange(mask.shape[1])[None, :], -1), axis=1) \
        if mask.shape[1] else np.full(n_groups, -1, dtype=int)
    ages = np.full(n_groups, fallback, dtype=np.float64)
    selected = last >= 0
    if selected.any():
        ages[selected] = -SLOT_OFFSETS[columns[last[selected]]].astype(np.float64)
    return ages


def _window_base_features(
    seen: np.ndarray,
    group_signals: np.ndarray,
    sizes: np.ndarray,
    variant: str,
) -> np.ndarray:
    n_groups = len(sizes)
    denominator = np.maximum(sizes, 1).astype(np.float64)
    values: dict[str, np.ndarray] = {}
    historical_seen = seen[:, :, :72]
    values["baseline__coverage_fraction"] = historical_seen.sum(axis=(1, 2)) / (denominator * 72)
    values["baseline__active_onu_fraction"] = _safe_fraction(
        historical_seen.any(axis=2).sum(axis=1), sizes, empty=0.0
    )
    windows = _window_columns(variant)
    for band, (left, right) in BANDS.items():
        columns = windows[band]
        band_seen = seen[:, :, columns]
        scheduled = len(columns)
        coverage_slots = int((right - left) // 15)
        values[f"{band}__coverage_fraction"] = band_seen.sum(axis=(1, 2)) / (denominator * coverage_slots)
        values[f"{band}__active_onu_fraction"] = _safe_fraction(
            band_seen.any(axis=2).sum(axis=1), sizes, empty=0.0
        )
        values[f"{band}__latest_age_minutes"] = _latest_ages(
            band_seen.any(axis=1), columns, abs(left) + 15
        )
        signal_local = columns - 72
        band_signals = group_signals[:, :, signal_local]
        finite = np.isfinite(band_signals)
        last = np.max(
            np.where(finite, np.arange(scheduled)[None, None, :], -1), axis=2
        )
        safe_last = np.maximum(last, 0)
        last_values = np.take_along_axis(band_signals, safe_last[:, :, None], axis=2)[:, :, 0]
        last_values = np.where(last >= 0, last_values, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            medians = np.nanmedian(band_signals, axis=2)
            maxima = np.nanmax(band_signals, axis=2)
            minima = np.nanmin(band_signals, axis=2)
        medians = np.where(finite.any(axis=2), medians, np.nan)
        maxima = np.where(finite.any(axis=2), maxima, np.nan)
        minima = np.where(finite.any(axis=2), minima, np.nan)
        stats = (last_values, medians, maxima, minima)
        for signal_index, signal in enumerate(SIGNALS):
            for stat_index, stat in enumerate(STATS):
                values[f"{band}__{signal}__{stat}"] = stats[stat_index][:, signal_index]
    return np.column_stack([values[key] for key in BASE_KEYS]).astype(np.float64, copy=False).reshape(n_groups, 62)


def _quality_features(
    counter_recent: np.ndarray,
    seen: np.ndarray,
    baseline: np.ndarray,
    history_finite: np.ndarray,
    history_sample_counts: np.ndarray,
    valid_members: np.ndarray,
    sizes: np.ndarray,
    variant: str,
) -> np.ndarray:
    n_groups, width = valid_members.shape
    values: dict[str, np.ndarray] = {}
    baseline_numeric = history_finite.sum(axis=(1, 2))
    values["quality__baseline__numeric_coverage_fraction"] = _safe_fraction(
        baseline_numeric, sizes * 72, empty=0.0
    )
    finite_baseline = np.isfinite(baseline) & valid_members
    values["quality__baseline__finite_baseline_onu_fraction"] = _safe_fraction(
        finite_baseline.sum(axis=1), sizes, empty=0.0
    )
    sample_medians = np.zeros(n_groups, dtype=np.float64)
    for group_index, size in enumerate(sizes):
        if size:
            sample_medians[group_index] = float(np.median(history_sample_counts[group_index, :size]))
    values["quality__baseline__finite_samples_median"] = sample_medians
    values["quality__baseline__single_sample_onu_fraction"] = _safe_fraction(
        ((history_sample_counts == 1) & valid_members).sum(axis=1), sizes, empty=0.0
    )

    windows = _window_columns(variant)
    for band, (left, right) in BANDS.items():
        columns = windows[band]
        band_seen = seen[:, :, columns]
        counters = counter_recent[:, :, columns - 72]
        numeric = np.isfinite(counters) & band_seen
        paired = numeric & finite_baseline[:, :, None]
        present_count = band_seen.sum(axis=(1, 2))
        values[f"quality__{band}__numeric_fraction_of_present"] = _safe_fraction(
            numeric.sum(axis=(1, 2)), present_count
        )
        values[f"quality__{band}__pair_fraction_of_present"] = _safe_fraction(
            paired.sum(axis=(1, 2)), present_count
        )
        if len(columns):
            latest_numeric = numeric[:, :, -1].sum(axis=1)
            latest_pair = paired[:, :, -1].sum(axis=1)
        else:  # Bands are nonempty by contract; retain a safe implementation guard.
            latest_numeric = np.zeros(n_groups, dtype=np.int64)
            latest_pair = np.zeros(n_groups, dtype=np.int64)
        values[f"quality__{band}__latest_slot_numeric_onu_fraction"] = _safe_fraction(
            latest_numeric, sizes, empty=0.0
        )
        values[f"quality__{band}__latest_slot_pair_onu_fraction"] = _safe_fraction(
            latest_pair, sizes, empty=0.0
        )
        counter_mask = numeric.any(axis=1)
        pair_mask = paired.any(axis=1)
        values[f"quality__{band}__latest_counter_age_minutes"] = _latest_ages(
            counter_mask, columns, np.nan
        )
        values[f"quality__{band}__latest_delta_age_minutes"] = _latest_ages(
            pair_mask, columns, np.nan
        )
    return np.column_stack([values[key] for key in QUALITY_KEYS]).astype(
        np.float64, copy=False
    ).reshape(n_groups, 28)


def _padded_group_features(
    offline: np.ndarray,
    present: np.ndarray,
    groups: list[np.ndarray],
    baseline_all: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    sizes = np.asarray([len(group) for group in groups], dtype=np.int64)
    width = max(1, int(sizes.max(initial=0)))
    indices = np.zeros((len(groups), width), dtype=np.int64)
    valid_members = np.arange(width)[None, :] < sizes[:, None]
    for row, members in enumerate(groups):
        indices[row, :len(members)] = members

    n_groups = len(groups)
    if len(offline):
        seen = (present[indices] != 0) & valid_members[:, :, None]
        group_baseline = baseline_all[indices].astype(np.float64, copy=True)
        group_baseline[~valid_members] = np.nan
        group_offline = offline[indices]
        history_finite = np.isfinite(group_offline[:, :, :72]) & seen[:, :, :72]
        history_sample_counts = history_finite.sum(axis=2)
        delta_recent = group_offline[:, :, 72:] - group_baseline[:, :, None]
        delta_recent[~valid_members] = np.nan
        counter_recent = group_offline[:, :, 72:]
        counter_recent = np.where(valid_members[:, :, None], counter_recent, np.nan)
    else:
        seen = np.zeros((n_groups, width, 96), dtype=bool)
        group_baseline = np.full((n_groups, width), np.nan, dtype=np.float64)
        history_finite = np.zeros((n_groups, width, 72), dtype=bool)
        history_sample_counts = np.zeros((n_groups, width), dtype=np.int64)
        delta_recent = np.full((n_groups, width, 24), np.nan, dtype=np.float64)
        counter_recent = np.full((n_groups, width, 24), np.nan, dtype=np.float64)

    present_recent_count = seen[:, :, 72:].sum(axis=1)
    has_delta = np.isfinite(delta_recent).any(axis=1)
    valid_slots = has_delta & (present_recent_count > 0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        median_delta = np.nanmedian(delta_recent, axis=1)
    positive_fraction = (delta_recent > 0).sum(axis=1) / np.maximum(present_recent_count, 1)
    reset_fraction = (delta_recent < 0).sum(axis=1) / np.maximum(present_recent_count, 1)
    group_signals = np.stack((median_delta, positive_fraction, reset_fraction), axis=1)
    group_signals = np.where(valid_slots[:, None, :], group_signals, np.nan)

    base_a = _window_base_features(seen, group_signals, sizes, "A")
    base_b = _window_base_features(seen, group_signals, sizes, "B")
    quality_a = _quality_features(
        counter_recent, seen, group_baseline, history_finite, history_sample_counts,
        valid_members, sizes, "A"
    )
    quality_b = _quality_features(
        counter_recent, seen, group_baseline, history_finite, history_sample_counts,
        valid_members, sizes, "B"
    )
    observed = seen.any(axis=2).sum(axis=1).astype(np.int64, copy=False)
    return base_a, base_b, quality_a, quality_b, observed


def _group_features(
    offline: np.ndarray,
    present: np.ndarray,
    groups: list[np.ndarray],
    baseline: np.ndarray,
    cell_budget: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    count = len(groups)
    base_a = np.empty((count, 62), dtype=np.float64)
    base_b = np.empty((count, 62), dtype=np.float64)
    quality_a = np.empty((count, 28), dtype=np.float64)
    quality_b = np.empty((count, 28), dtype=np.float64)
    observed = np.empty(count, dtype=np.int64)
    buckets: dict[int, list[int]] = defaultdict(list)
    for index, group in enumerate(groups):
        width = max(1, len(group))
        bucket_width = 1 << (width - 1).bit_length()
        buckets[bucket_width].append(index)
    for width, group_indices in buckets.items():
        rows_per_batch = max(1, cell_budget // (width * 96))
        for start in range(0, len(group_indices), rows_per_batch):
            chosen = group_indices[start:start + rows_per_batch]
            result = _padded_group_features(
                offline, present, [groups[index] for index in chosen], baseline
            )
            base_a[chosen], base_b[chosen], quality_a[chosen], quality_b[chosen], observed[chosen] = result
    return base_a, base_b, quality_a, quality_b, observed


def _contrasts(affected: np.ndarray, peer: np.ndarray) -> np.ndarray:
    return np.where(np.isfinite(affected) & np.isfinite(peer), affected - peer, np.nan)


def iter_feature_sets(
    offline,
    present,
    candidates,
    batch_size: int = 2048,
    cell_budget: int = 2_000_000,
    variants: Iterable[str] = VARIANTS,
):
    """Yield one dict of variant-to-DataFrame batches.

    Each yielded DataFrame has the legacy metadata columns first. A and B then
    contain the 186 public base columns; C and D append the 84 quality columns.
    Model-specific subsets are available from :func:`columns_for`.
    """
    offline, present = _validate_arrays(offline, present)
    batch_size = _positive_integer(batch_size, "batch_size")
    cell_budget = _positive_integer(cell_budget, "cell_budget")
    if isinstance(variants, str):
        raise ValueError("variants must be an iterable of variant names, not a string")
    requested = tuple(_variant(value) for value in variants)
    if not requested:
        raise ValueError("variants must not be empty")
    if len(set(requested)) != len(requested):
        raise ValueError("variants must not contain duplicates")
    candidate_rows = _validate_candidates(candidates, len(offline))
    baseline = _baseline_once(offline)
    for start in range(0, len(candidate_rows), batch_size):
        batch = candidate_rows[start:start + batch_size]
        membership: dict[bytes, int] = {}
        groups: list[np.ndarray] = []
        pairs = np.empty((len(batch), 2), dtype=np.int64)
        for row, candidate in enumerate(batch):
            for side, key in enumerate(("affected", "controls")):
                members = candidate[key]
                signature = members.tobytes()
                if signature not in membership:
                    membership[signature] = len(groups)
                    groups.append(members)
                pairs[row, side] = membership[signature]
        grouped_a, grouped_b, grouped_quality_a, grouped_quality_b, observed = _group_features(
            offline, present, groups, baseline, cell_budget
        )
        affected_indices, peer_indices = pairs[:, 0], pairs[:, 1]
        affected_a, peer_a = grouped_a[affected_indices], grouped_a[peer_indices]
        affected_b, peer_b = grouped_b[affected_indices], grouped_b[peer_indices]
        contrast_a, contrast_b = _contrasts(affected_a, peer_a), _contrasts(affected_b, peer_b)
        affected_quality_a = grouped_quality_a[affected_indices]
        peer_quality_a = grouped_quality_a[peer_indices]
        affected_quality_b = grouped_quality_b[affected_indices]
        peer_quality_b = grouped_quality_b[peer_indices]
        contrast_quality_a = _contrasts(affected_quality_a, peer_quality_a)
        contrast_quality_b = _contrasts(affected_quality_b, peer_quality_b)
        metadata = pd.DataFrame([
            {
                "object_id": candidate["object_id"],
                "pon_key": candidate["pon_key"],
                "stage": candidate["stage"],
                "splitter_core_id": candidate["splitter_core_id"],
                "control_basis": candidate["control_basis"],
                "affected_onus": len(candidate["affected"]),
                "control_onus": len(candidate["controls"]),
                "affected_observed_24h": int(observed[affected_indices[row]]),
            }
            for row, candidate in enumerate(batch)
        ], columns=METADATA_COLUMNS)
        variant_frames = {}
        for variant in requested:
            if variant in ("A", "C"):
                base_parts = (affected_a, peer_a, contrast_a)
                quality_parts = (affected_quality_a, peer_quality_a, contrast_quality_a)
            else:
                base_parts = (affected_b, peer_b, contrast_b)
                quality_parts = (affected_quality_b, peer_quality_b, contrast_quality_b)
            feature_values = np.concatenate(base_parts, axis=1)
            feature_columns = list(BASE_COLUMNS)
            if variant in ("C", "D"):
                feature_values = np.concatenate((feature_values, *quality_parts), axis=1)
                feature_columns.extend(QUALITY_COLUMNS)
            frame = pd.DataFrame(feature_values, columns=feature_columns)
            yield_frame = pd.concat((metadata.reset_index(drop=True), frame), axis=1)
            # Assemble the complete variant dict below so a caller can consume
            # aligned A-D outputs from the same cached feature pass.
            variant_frames[variant] = yield_frame
        yield variant_frames
        del variant_frames
