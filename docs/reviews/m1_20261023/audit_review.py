#!/usr/bin/env python3
"""Read the supplied review exports; never load models or mutate experiment data."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import re
import zipfile
from pathlib import Path

import pandas as pd


ARCHIVES = [
    "run_splitter_next_d1_v1_review.zip",
    "run_splitter_next_a1_v1_review.zip",
    "run_splitter_next_m1_v1_review.zip",
    "run_splitter_next_m1_v1_policy_review.zip",
]
LOGS = ["run_next_m1_screen.txt", "run_next_m1_leads.txt", "run_next_m1_month.txt"]
MODES = ["events", "leads", "month"]
CORE_MODELS = ["selected_preaug", "same_samples_c_0p001", "s3_counter_lr_preaug", "s3_mlp_preaug"]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def jread(z, name):
    return json.loads(z.read(name))


def csvread(z, name):
    data = z.read(name)
    if name.endswith(".gz"):
        data = gzip.decompress(data)
    return pd.read_csv(io.BytesIO(data))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, default=Path(__file__).resolve().parent.parent)
    p.add_argument("--output", type=Path, default=Path(__file__).with_name("audit_results.json"))
    p.add_argument("--source", type=Path, default=Path(__file__).resolve().parent.parent / "splitter_next_experiments_v1_bundle/splitter_next_experiments")
    p.add_argument("--deep", action="store_true", help="Also stream all ranking exports and compare shared rows")
    args = p.parse_args()
    out = {"audit_date": "2026-10-23", "scope": "read-only exported evidence; no server disk or model weights available", "inputs": {}, "archives": {}, "logs": {}}
    for name in ARCHIVES + LOGS:
        path = args.inputs / name
        out["inputs"][name] = {"bytes": path.stat().st_size, "sha256": file_sha(path)}
    for name in ARCHIVES:
        with zipfile.ZipFile(args.inputs / name) as z:
            manifest = jread(z, "REVIEW_MANIFEST.json")
            errors = []
            assert len(z.namelist()) == len(set(z.namelist())), "Duplicate ZIP members"
            for member, meta in manifest.items():
                data = z.read(member)  # Also verifies CRC; hash gzip bytes, not uncompressed CSV.
                if len(data) != meta["bytes"] or sha(data) != meta["sha256"]:
                    errors.append(member)
            unlisted = sorted(set(z.namelist()) - set(manifest) - {"REVIEW_MANIFEST.json"})
            out["archives"][name] = {"members": len(z.namelist()), "manifest_members": len(manifest), "hash_errors": errors, "unlisted": unlisted}
            assert not errors and not unlisted
    for name in LOGS:
        text = (args.inputs / name).read_text()
        scored = re.findall(r"\[M1 score\] (\d+)/(\d+) ([\d\-: ]+) seconds=([\d.]+)", text)
        out["logs"][name] = {
            "fit_lines": [x for x in text.splitlines() if "[fit M1]" in x],
            "new_scored_anchors": len(scored),
            "summary_lines": [x for x in text.splitlines() if "[M1 summary]" in x or "[policy summary]" in x],
            "model_hashes": sorted(set(re.findall(r"model_sha256[\"': =]+([a-f0-9]{64})", text))),
            "tracebacks": text.count("Traceback (most recent call last)"),
        }
    with zipfile.ZipFile(args.inputs / ARCHIVES[2]) as z:
        contract = jread(z, "next_contract.json")
        fit = jread(z, "fit_audit.json")
        out["model_sha256"] = fit["model_sha256"]
        out["frozen_training"] = {"rows": contract["frozen_rows"], "training_rows_sha256": fit["training_rows_sha256"], "original_selection_unchanged": fit["original_selection_unchanged"]}
        out["source_byte_comparison"] = {}
        for name, expected in contract["next_code"].items():
            path = args.source / name
            if path.exists():
                raw = path.read_bytes()
                lf = raw.replace(b"\r\n", b"\n")
                out["source_byte_comparison"][name] = {"raw_equal": sha(raw) == expected, "local_lf_converted_to_crlf_equal": sha(lf.replace(b"\n", b"\r\n")) == expected}
        phases, prefixes, manifests = {}, {}, {}
        for mode in MODES:
            prefix = next(x.rsplit("/", 1)[0] for x in z.namelist() if x.startswith(f"scores/{mode}/") and x.endswith("score_audit.json"))
            prefixes[mode] = prefix
            audit = jread(z, prefix + "/score_audit.json")
            definition = jread(z, prefix + "/score_contract.json")
            pointer = jread(z, f"m1_{mode}_latest.json")
            digest = sha(json.dumps(definition, sort_keys=True, default=str).encode())
            m = csvread(z, prefix + "/replay_manifest.csv")
            manifests[mode] = m.set_index("anchor")
            w = csvread(z, prefix + "/window_audit.csv")
            assert not m.anchor.duplicated().any()
            assert set(m.anchor) == set(definition["anchors"])
            assert pointer["directory"].endswith(prefix)
            assert digest[:20] == prefix.rsplit("/", 1)[1]
            assert audit["model_hashes"]["model_sets.pkl"] == fit["model_sha256"]
            phases[mode] = {
                "prefix": prefix, "complete": audit["complete"],
                "expected_anchors": audit["expected_anchors"], "actual_manifest_anchors": len(m),
                "signature": audit["signature"], "directory_digest_verified": True,
                "window_status_counts": w.status.value_counts().to_dict(),
                "trajectory_complete": audit["trajectory_complete"],
                "calendar_source_events": audit["calendar_source_events"],
                "formal_source_events": audit["source_events"],
                "model_sha256": audit["model_hashes"]["model_sets.pkl"],
                "per_anchor_seconds_p50": audit["per_anchor_seconds_p50"],
                "per_anchor_seconds_p95": audit["per_anchor_seconds_p95"],
                "per_anchor_seconds_max": audit["per_anchor_seconds_max"],
                "peak_worker_rss_mb": audit["peak_worker_rss_mb"],
                "meets_15m_compute_budget": audit["meets_15m_compute_budget"],
                "anchors_over_900s": m.loc[m.seconds > 900, ["anchor", "seconds"]].to_dict("records"),
            }
        out["phases"] = phases
        out["checkpoint_overlap"] = []
        for a, b in [("events", "leads"), ("events", "month"), ("leads", "month")]:
            common = manifests[a].index.intersection(manifests[b].index)
            columns = ["signature", "cache_stamps", "sha256", "seconds", "worker_peak_rss_mb"]
            pd.testing.assert_frame_equal(manifests[a].loc[common, columns], manifests[b].loc[common, columns])
            out["checkpoint_overlap"].append({"first": a, "second": b, "shared_anchors": len(common), "all_checkpoint_fields_identical": True})
        out["event_metrics_comparison"] = []
        event_data = {m: csvread(z, prefixes[m] + "/event_metrics.csv") for m in MODES}
        keys = ["model_name", "board", "stage", "event_id"]
        for mode in ["leads", "month"]:
            a, b = [event_data[m].sort_values(keys).reset_index(drop=True) for m in ["events", mode]]
            differing = []
            for col in a.columns:
                try:
                    pd.testing.assert_series_equal(a[col], b[col])
                except AssertionError:
                    differing.append(col)
            out["event_metrics_comparison"].append({"first": "events", "second": mode, "rows_each": len(a), "differing_columns": differing})
        if args.deep:
            common_times = set(manifests["events"].index)
            out["shared_ranking_comparison"] = {}
            for filename, keys in [
                ("target_trajectories.csv.gz", ["decision_time", "model_name", "board", "stage", "event_id", "object_id"]),
                ("top50.csv.gz", ["decision_time", "model_name", "board", "stage", "object_id"]),
            ]:
                frames, total_rows = {}, {}
                for mode in MODES:
                    parts, count = [], 0
                    with z.open(prefixes[mode] + "/" + filename) as raw, gzip.GzipFile(fileobj=raw) as stream:
                        for chunk in pd.read_csv(stream, chunksize=100000,
                                                 dtype={"object_id": str, "pon_key": str, "splitter_core_id": str}):
                            count += len(chunk)
                            part = chunk[chunk.decision_time.isin(common_times)]
                            if len(part):
                                parts.append(part)
                    frames[mode] = pd.concat(parts, ignore_index=True).sort_values(keys).reset_index(drop=True)
                    total_rows[mode] = count
                    assert not frames[mode].duplicated(keys).any()
                for mode in ["leads", "month"]:
                    pd.testing.assert_frame_equal(frames["events"], frames[mode], rtol=1e-12, atol=1e-12)
                out["shared_ranking_comparison"][filename] = {
                    "shared_anchors": len(common_times), "identical_rows_each": len(frames["events"]),
                    "entire_export_row_counts": total_rows, "all_columns_equal": True,
                }
        month = event_data["month"]
        rows = []
        for model in CORE_MODELS:
            sub = month[(month.model_name == model) & (month.board == "all_objects")]
            for stage in ["S2", "S3", "combined"]:
                d = sub if stage == "combined" else sub[sub.stage == stage]
                row = {"model_name": model, "stage": stage, "formal_source_events": 84, "mapped_events": int(d.groupby("event_id").mapped_objects.sum().gt(0).sum())}
                for k in [10, 20, 50]:
                    row[f"any_hits_top{k}"] = int(d.groupby("event_id")[f"any_hit_top{k}"].any().sum())
                    positive = d[d.mapped_objects > 0]
                    row[f"all_mapped_hits_top{k}"] = int(positive.groupby("event_id")[f"all_mapped_hit_top{k}"].all().sum())
                rows.append(row)
        out["nearest_preom_metrics"] = rows
        ci = csvread(z, prefixes["month"] + "/paired_confidence_intervals.csv")
        out["mlp_paired_intervals"] = ci[(ci.model_name == "s3_mlp_preaug") &
            (ci.reference_model == "selected_preaug") & (ci.board == "all_objects") &
            (ci.stage == "either_stage")].to_dict("records")
        out["export_snapshot_note"] = {
            "control_parity_scope_anchors": jread(z, "control_parity_audit.json")["anchors"],
            "control_parity_max_difference": jread(z, "control_parity_audit.json")["max_score_difference"],
            "control_parity_stored_top50_sha256": jread(z, "control_parity_audit.json")["new_top50_sha256"],
            "final_events_top50_sha256": sha(z.read(prefixes["events"] + "/top50.csv.gz")),
            "explanation": "Parity ran on a two-anchor snapshot before re-exporting the 63-anchor events file; its whole-file hash is not a final-export integrity hash.",
        }
        with zipfile.ZipFile(args.inputs / ARCHIVES[3]) as policy:
            pc = jread(policy, "input_contract.json")
            out["policy_binding"] = {}
            for member, expected in pc["input_sha256_uncompressed_members"].items():
                data = z.read(member)
                if member.endswith(".gz"):
                    data = gzip.decompress(data)
                out["policy_binding"][member] = sha(data) == expected
            assert all(out["policy_binding"].values())
            with zipfile.ZipFile(args.inputs / ARCHIVES[1]) as a1:
                comparisons = {}
                for name, keys in [
                    ("policy_summary.csv", ["model_name", "stage", "K", "policy"]),
                    ("daily_policy_workload.csv", ["day", "model_name", "stage", "K", "policy"]),
                    ("policy_event_metrics.csv", ["event_id", "board", "scope", "model_name", "stage", "K", "policy"]),
                ]:
                    before = csvread(a1, name)
                    after = csvread(policy, name)
                    after = after[after.model_name.isin(before.model_name.unique())]
                    before = before.sort_values(keys).reset_index(drop=True)
                    after = after.sort_values(keys).reset_index(drop=True)
                    pd.testing.assert_frame_equal(before, after, check_dtype=False)
                    comparisons[name] = {"rows_each": len(before), "all_columns_identical": True}
                out["original_policy_comparison"] = comparisons
    args.output.write_text(json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"output": str(args.output), "archives": out["archives"], "phases": out["phases"], "checkpoint_overlap": out["checkpoint_overlap"], "event_metrics_comparison": out["event_metrics_comparison"], "nearest_preom_metrics": [x for x in rows if x["stage"] == "combined"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
