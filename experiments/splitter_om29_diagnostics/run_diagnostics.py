"""Read-only August OM diagnostics. Run from the project root with python3 -B."""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import os
import shutil
import sys
import time
import zipfile
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
from replay_evidence import (AUDIT_SHA, ZERO, OBSERVED, SMOKE, STEP, PACKAGE_MANIFEST_SHA, SELECTION_SHA,
                             check, digest, load_replay, rank_summary, read_json, sha)

HERE = Path(__file__).resolve().parent
SCHEMA = "august_om29_v1"
PACKAGE = "preaug_7f6674b6f1be5009.zip"


def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def csv_file(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


@contextmanager
def output_lock(out, protected):
    out = out.resolve()
    for folder in protected:
        folder = Path(folder).resolve()
        check(folder != out and folder not in out.parents and out not in folder.parents,
              f"Choose a separate diagnostics directory outside {folder}")
    out.mkdir(parents=True, exist_ok=True)
    check((out / "diagnosis_contract.json").is_file() or
          all(p.name in {".om29.lock", "diagnosis_contract.pending"} for p in out.iterdir()),
          "Existing directory is not an OM29 diagnosis output")
    with (out / ".om29.lock").open("a+") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("Another OM29 run is writing this directory") from exc
        yield


def save_checkpoint(path, signature, data):
    atomic_json(path, dict(signature=signature, result_hash=digest(data), result=data))


def restore(path, signature):
    if not path.exists():
        return None
    saved = read_json(path)
    check(digest(saved["result"]) == saved["result_hash"], "Damaged diagnostic checkpoint " + str(path))
    if signature == saved["signature"]:
        return saved["result"]
    return None


def rank_tables(cases):
    rows, curves = [], []
    for case in cases.values():
        for t in case["targets"]:
            common = dict(case["meta"], **t["identity"])
            rows.append(dict(common, **rank_summary(t["points"])))
            curves.extend(dict(common, **point) for point in t["points"])
    return dict(rank_summary=rows, rank_trajectory=curves)


def event_table(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["event_id"]].append(r)
    events = []
    for items in groups.values():
        first = items[0]
        event = {k: first[k] for k in ("event_id", "reference_no", "event_group", "primary_time", "detected_time",
                                        "formal_eligible", "complete_stage_mapping", "mapped_objects", "observed_objects_24h")}
        event.update(primary_best_rank=min(r["primary_rank"] for r in items),
                     best_rank_6h=min(r["best_rank_6h"] for r in items),
                     any_earlier_hit_6h=any(r["top50_points_6h"] for r in items),
                     same_object_confirmed_6h=any(r["confirmation_6h"] for r in items),
                     zero_observation_targets=sum(r["observed_24h"] == 0 for r in items),
                     evidence_flags="|".join(sorted({f for r in items for f in r.get("evidence_flags", "").split("|") if f})),
                     raw_scanned=sum(r.get("raw_scanned", 0) for r in items))
        check(len(items) == event["mapped_objects"], "Event missing a target")
        events.append(event)
    return events


def publish(out, mode, tables, provenance):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    folder = out / "reports" / f"{mode}_{stamp}"
    folder.mkdir(parents=True)
    for name, rows in tables.items():
        if rows:
            csv_file(folder / (name + ".csv"), rows)
    atomic_json(folder / "diagnosis_audit.json", dict(provenance, table_rows={k: len(v) for k, v in tables.items()}))
    members = {p.name: sha(p) for p in sorted(folder.iterdir())}
    atomic_json(folder / "review_manifest.json", {"files": members, "contains_raw_files": False,
                                                "contains_model_weights": False, "contains_bsn": False})
    dest = out / f"om29_{mode}_review_{stamp}.zip"
    tmp = dest.with_suffix(".pending")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(folder.iterdir()):
            z.write(p, p.name)
    with zipfile.ZipFile(tmp) as z:
        check(z.testzip() is None and all(hashlib.sha256(z.read(n)).hexdigest() == d for n, d in members.items()),
              "Review ZIP verification failed")
    tmp.replace(dest)
    print(f'[review] {dest}', flush=True)
    return dest


def diagnose_events(runtime, cache, cases, out, signature):
    from diagnose import diagnose_target
    tables = defaultdict(list)
    for i, (ref, case) in enumerate(cases.items(), 1):
        start = time.perf_counter()
        path = out / "checkpoints" / (case["meta"]["event_id"] + ".json")
        key = digest([signature, case])
        saved = restore(path, key)
        status = "reused"
        if saved is not None:
            cache.verify_slices(saved["slices"])
            result = saved["tables"]
        else:
            cache.trace = []
            status = "checked"
            result = defaultdict(list)
            for t in case["targets"]:
                parts = diagnose_target(runtime, cache, case["meta"], t)
                for name, rows in parts.items():
                    result[name].extend(rows)
            cache.verify()
            save_checkpoint(path, key, dict(slices=cache.trace, tables=result))
        tables["slice_hashes"].append(dict(event_id=case["meta"]["event_id"], reference_no=ref,
                                           slice_count=len(cache.trace), slices_sha256=digest(cache.trace)))
        for name, rows in result.items():
            tables[name].extend(rows)
        print(f"[cache] {i}/{len(cases)} {ref} {status} {time.perf_counter()-start:.1f}s", flush=True)
        if i == 4:
            print("[smoke] 2 no-observation + 2 observed events passed score and membership checks", flush=True)
    return tables


def scan_raw(runtime, tables, out, raw_root, count, signature):
    from raw_check import inventory, probe, sample_times
    slots_by_target = defaultdict(list)
    for s in tables["slot_evidence"]:
        slots_by_target[s["event_id"], s["object_id"]].append(s)
    for row in tables["objects"]:
        if row["observed_24h"]:
            row["raw_status"] = "not_targeted"
            continue
        slots = slots_by_target[row["event_id"], row["object_id"]]
        results = []
        for slot in sample_times(slots, count):
            sources = inventory(raw_root, slot["sample_time"])
            token = digest([signature, row["event_id"], row["object_id"], slot, sources])
            path = out / "raw_checkpoints" / (token + ".json")
            result = restore(path, token)
            if result is None:
                print(f'[raw] {row["reference_no"]} {slot["sample_time"]}', flush=True)
                result = probe(raw_root, runtime, row, slot, sources)
                if result["status"] == "scanned":
                    save_checkpoint(path, token, result)
            results.append(result)
        tables["raw_probes"].extend(results)
        row["raw_scanned"] = sum(r["status"] == "scanned" for r in results)
        row["raw_status"] = ("not_requested" if not count else
                             "complete" if row["raw_scanned"] == count else "partial_or_unavailable")
        flags = sorted({f for r in results for f in r.get("evidence", "").split("|") if f})
        row["raw_flags"] = "|".join(flags)
        if flags:
            row["evidence_flags"] += "|" + row["raw_flags"]


def preflight_cache(cache, cases):
    # Recheck slot completeness and the original file stamps even on checkpoint reuse.
    slots = defaultdict(set)
    for case in cases.values():
        end = datetime.fromisoformat(case["meta"]["primary_time"])
        case["used_days"] = set()
        for i in range(1, 121):
            t = end - STEP * i
            slots[str(t.date())].add(t.hour * 4 + t.minute // 15)
            case["used_days"].add(str(t.date()))
    for day, selected in sorted(slots.items()):
        cache.day(day, sorted(selected))
    cache.verify()


def choose_directory(bundle, relative, marker, option):
    # Old runs may live alongside the checkout or inside the checkout. Never
    # select a run by recency or combine dates from two different cache roots.
    candidates = [bundle / relative, bundle / "pon-fault-prediction" / relative]
    found = {p.resolve() for p in candidates if p.is_dir() and (p / marker).exists()}
    check(len(found) == 1, f"Expected one {relative} under {bundle} or its pon-fault-prediction "
          f"checkout, found {len(found)}. Specify {option} explicitly.")
    return found.pop()


def input_paths(args):
    project = getattr(args, "project_root", None)
    run, raw = args.run, args.raw_root
    cache = getattr(args, "cache_root", None)
    if project is not None:
        project = project.resolve()
        bundle = project / "workspace/full_network_reverse_relation_store_bundle"
        run = run or choose_directory(bundle, "run_feature_contract_v1", "preaug_month_latest.json", "--run")
        raw = raw or project / "data/uni"
        if args.mode != "ranks" and cache is None:
            cache = choose_directory(bundle, "run_original_jun_aug_v2_1/cache", ".", "--cache-root")
    return ((run or Path("run_feature_contract_v1")).resolve(),
            (raw or Path("/home/dt/pon-fault-prediction/data/uni")).resolve(),
            cache.resolve() if cache is not None else None)


def relocate_days(days, cache_root):
    """Map only after checking the frozen manifest. Preserve every original stamp."""
    if cache_root is None:
        return days
    check(cache_root.is_dir(), f"Missing cache root {cache_root}")
    mapped = {}
    for day, record in days.items():
        check(datetime.fromisoformat(day).date().isoformat() == day and
              Path(record["folder"]).name == day, f"Unexpected cache date {day}")
        mapped[day] = dict(record, folder=str(cache_root / day))
    return mapped


def execute(args):
    root, raw, cache_root = input_paths(args)
    out = args.output.resolve()
    print(f"[paths] replay={root} output={out}", flush=True)
    print("[check] verifying frozen selection, month, target trajectories and rank-50 scores", flush=True)
    all_cases, days, contract, audit = load_replay(root)
    original_days = days
    if args.mode != "ranks":
        days = relocate_days(days, cache_root)
    order = list(SMOKE) + sorted((ZERO | OBSERVED) - set(SMOKE), key=lambda r: int(r.split("/")[1]))
    cases = {r: all_cases[r] for r in (SMOKE if args.mode == "smoke" else order)}
    package = (args.package or (root / "inference_packages" / PACKAGE)).resolve()
    if args.mode != "ranks":
        print(f"[paths] model={package} cache={cache_root or 'original manifest'} raw={raw}", flush=True)
        check(package.is_file(), f"Missing model archive {package}. Supply --package with the published {PACKAGE}.")
        if args.raw_samples:
            if not raw.is_dir():
                print("[warning] Missing UNI directory. Raw probes will be incomplete. Check --raw-root.", flush=True)
            if not shutil.which("lzop"):
                print("[warning] lzop not found. Compressed UNI probes cannot be read.", flush=True)
    defs = dict(schema=SCHEMA, monthly_audit=AUDIT_SHA, selection=SELECTION_SHA, model=audit["model_sha256"],
                package_manifest=PACKAGE_MANIFEST_SHA, run=str(root), raw_root=str(raw), package=str(package),
                source={p.name: sha(p) for p in sorted(HERE.glob("*.py")) if not p.name.startswith("test_")})
    parents = [HERE, root, raw, contract["source_run"], contract["m1_run"],
               contract["legacy_dir"], contract["next_dir"], contract["followup_dir"]]
    parents.extend(Path(s["folder"]).parent.parent for s in original_days.values())
    if cache_root is not None and args.mode != "ranks":
        defs["cache_root"] = str(cache_root)
        parents.append(cache_root)
        parents.extend(Path(s["folder"]).resolve() for s in days.values())
    with output_lock(out, parents):
        path = out / "diagnosis_contract.json"
        if path.exists():
            check(read_json(path) == defs, "Diagnostic inputs or code changed. Choose a new --output.")
        else:
            atomic_json(path, defs)
        provenance = dict(schema=SCHEMA, mode=args.mode, audit_sha256=AUDIT_SHA, selection_sha256=SELECTION_SHA,
                          full_network_universe=audit["full_network_universe"], package_model_sha256=audit["model_sha256"],
                          code_sha256=defs["source"], event_count=len(cases), object_count=sum(len(c["targets"]) for c in cases.values()),
                          groups=dict(Counter(c["meta"]["event_group"] for c in cases.values())),
                          limitations=["development month", "current topology proxy", "raw samples are not exhaustive",
                                       "offline is a counter; presence is an observed row; unknown does not imply normal"],
                          strict_before_detection=True, last_sample="T-15 min", board="A/all_objects", daily_cap=None)
        if args.mode == "ranks":
            tables = rank_tables(cases)
            tables["events"] = event_table(tables["rank_summary"])
            publish(out, args.mode, tables, dict(provenance, cache_checked=False, raw_checked=False))
            return
        from frozen_inputs import Slices, load_package, versions
        print("[check] loading published model and frozen topology", flush=True)
        provenance.update(cache_root_override=cache_root is not None,
                          cache_locations_sha256=digest({d: x["folder"] for d, x in days.items()}),
                          cache_stamp_policy="strict_size_and_mtime_ns")
        if versions() != contract["runtime_versions"]:
            print("[environment] cross-version diagnosis. Enforcing archived score parity at every target and cutoff.",
                  flush=True)
        runtime = load_package(package, contract, audit, cases)
        cache = Slices(days, len(runtime["keys"]))
        preflight_cache(cache, cases)
        signature = digest([defs, versions(), sha(package)])
        # Bind optional history availability separately from the required 30 hours.
        for case in cases.values():
            selected = sorted(case.pop("used_days"))
            case["cache_proof"] = {day: cache.days_used[day] for day in selected}
            if any(not t["points"][-1]["observed_24h"] for t in case["targets"]):
                from diagnose import older_presence
                # Include the optional lookback state in the checkpoint identity.
                end = datetime.fromisoformat(case["meta"]["primary_time"])
                history = {}
                for target in case["targets"]:
                    if not target["points"][-1]["observed_24h"]:
                        obj = target["identity"]["object_id"]
                        history[obj] = older_presence(cache, end, runtime["groups"][obj]["affected"])
                case["prior_proof"] = history
        tables = diagnose_events(runtime, cache, cases, out, signature)
        rows = tables["objects"]
        check(len(rows) == provenance["object_count"] and len(tables["trajectory"]) == 25 * len(rows)
              and len(tables["slot_evidence"]) == 120 * len(rows), "Incomplete object evidence")
        unseen = sum(r["observed_24h"] == 0 for r in rows)
        check(unseen == (3 if args.mode == "smoke" else 8), "Wrong zero-observation target count")
        scan_raw(runtime, tables, out, raw, args.raw_samples, signature)
        cache.verify()
        from diagnose import interpretation
        for r in rows:
            r["diagnostic_note"], r["follow_up"] = interpretation(r)
        tables["events"] = event_table(rows)
        tables["no_observation_objects"] = [r for r in rows if r["observed_24h"] == 0]
        tables["observed_event_objects"] = [r for r in rows if r["event_group"] == "observed_miss"]
        scanned = sum(r["status"] == "scanned" for r in tables["raw_probes"])
        expected = unseen * args.raw_samples
        raw_status = "skipped" if expected == 0 else "complete" if scanned == expected else "partial"
        provenance.update(cache_checked=True, raw_status=raw_status, raw_scanned=scanned, raw_expected=expected,
                          raw_quality_flags=dict(Counter(f for r in tables["raw_probes"] for f in
                                                        r.get("evidence", "").split("|") if f)),
                          raw_samples_per_unseen_object=args.raw_samples, cache_stamps=cache.days_used,
                          zero_observation_targets=unseen, feature_package_manifest=PACKAGE_MANIFEST_SHA,
                          runtime=versions(), training_runtime=contract["runtime_versions"],
                          runtime_match=versions() == contract["runtime_versions"],
                          runtime_validation=("frozen_versions" if versions() == contract["runtime_versions"]
                                              else "cross_version_score_parity_only"),
                          score_parity_passed=True, tolerance=1e-10,
                          max_score_error=max(r["max_score_error"] for r in rows),
                          max_cutoff_error=max(r["cutoff_score_error"] for r in rows),
                          complete_29=args.mode == "all", completed_utc=datetime.now(timezone.utc).isoformat())
        check(len(tables["events"]) == len(cases), "Missing event summary")
        publish(out, args.mode, tables, provenance)
        print(f'[done] mode={args.mode} events={len(cases)} objects={len(rows)} zero_targets={unseen} '
              f'scores={len(tables["trajectory"])} raw={scanned}/{expected} raw_status={raw_status}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["ranks", "smoke", "all"], help="ranks uses only the replay exports")
    parser.add_argument("--project-root", type=Path, help="Migrated project containing workspace/ and data/uni/")
    parser.add_argument("--run", type=Path, help="Replay directory (default: run_feature_contract_v1)")
    parser.add_argument("--cache-root", type=Path, help="Migrated cache directory containing YYYY-MM-DD folders")
    parser.add_argument("--output", type=Path, default=Path("run_om29_diagnostics_v1"))
    parser.add_argument("--package", type=Path, help="Override the published preaug inference ZIP location")
    parser.add_argument("--raw-root", type=Path, help="UNI directory containing YYYYMM folders")
    parser.add_argument("--raw-samples", choices=range(4), type=int, default=2, help="0 disables raw probes")
    args = parser.parse_args()
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    execute(args)


if __name__ == "__main__":
    main()
