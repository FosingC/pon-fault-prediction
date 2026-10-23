"""Exact full-universe rank fusion; Top-50 unions are never used as inputs."""
from __future__ import annotations

import numpy as np

from followup_common import require, value_digest

WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)


def ranks(values, identifiers):
    values, identifiers = np.asarray(values, dtype=float), np.asarray(identifiers, dtype=str)
    require(values.ndim == identifiers.ndim == 1 and len(values) == len(identifiers), "Rank dimensions differ")
    require(np.isfinite(values).all() and len(set(identifiers)) == len(identifiers), "Invalid full-universe scores/identities")
    order = np.lexsort((identifiers, -values))
    result = np.empty(len(values), dtype=np.int64)
    result[order] = np.arange(1, len(values) + 1)
    return result


def identity_digest(candidates):
    return value_digest(sorted((str(x["object_id"]), str(x["stage"])) for x in candidates))


def blend(lr, mlp, identifiers, weight, expected_count=None):
    require(float(weight) in WEIGHTS, "Undeclared fusion weight")
    require(len(lr) == len(mlp) == len(identifiers), "Fusion inputs must have the same complete universe")
    require(expected_count is None or len(identifiers) == expected_count, "Truncated fusion universe")
    a, b = ranks(lr, identifiers), ranks(mlp, identifiers)
    # Preserve endpoint scores, not merely their ranks, for exact control parity.
    if float(weight) == 0:
        return np.asarray(lr, dtype=float).copy()
    if float(weight) == 1:
        return np.asarray(mlp, dtype=float).copy()
    denominator = max(len(identifiers) - 1, 1)
    return (1 - float(weight)) * (len(a) - a) / denominator + float(weight) * (len(b) - b) / denominator


def compose(base_scores, candidates, weight=None, use_histgb=False):
    """S2 and S3 remain separate competitions; all no-observation objects stay."""
    stages = np.asarray([x["stage"] for x in candidates])
    identifiers = np.asarray([x["object_id"] for x in candidates], dtype=str)
    result = np.asarray(base_scores["selected"], dtype=float).copy()
    s2, s3 = stages == "S2", stages == "S3"
    if use_histgb:
        result[s2] = base_scores["s2_histgb"][s2]
    if weight is not None:
        result[s3] = blend(base_scores["selected"][s3], base_scores["s3_mlp"][s3], identifiers[s3], weight,
                           expected_count=int(s3.sum()))
    require(np.isfinite(result).all(), "Derived scores are non-finite")
    return result


def all_comparisons(base_scores, candidates):
    result = {name: np.asarray(scores).copy() for name, scores in base_scores.items()}
    for w in (0.25, 0.5, 0.75):
        result[f"s3_rank_w{int(w*100):03d}"] = compose(base_scores, candidates, w)
    return result


def selected_comparisons(base_scores, candidates, selection):
    w, hist = float(selection["S3"]["weight"]), bool(selection["S2"]["use_histgb"])
    return dict(selected=np.asarray(base_scores["selected"]).copy(),
                s3_m2_selected=compose(base_scores, candidates, w),
                s2_m2_selected=compose(base_scores, candidates, use_histgb=hist),
                combined_m2_selected=compose(base_scores, candidates, w, hist))
