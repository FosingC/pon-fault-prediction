from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from common import (PARSER_VERSION, atomic_json, canonical_hash, init_state_db, now_local,
                    parse_time, read_csv, require, sha256_file, time_text)

RAW_NAME = re.compile(r"^olt_(\d{12})_uni_port\.csv(?:\.lzo)?$")
RAW_COLUMNS = {"system_name", "gpon_uni_onu", "gpon_uni_port", "pmp_gpon_nni_offline_times"}
# The 96 slots for decision T start at T-24h; the newest file is usually
# available at T-15m. A wall-clock "last 24h" scan can therefore omit the
# first required sample when file arrival is a few minutes late.
MIN_ONLINE_RAW_LOOKBACK_HOURS = 24.25


def online_raw_lookback_hours(cfg):
    configured = float(cfg.get("runtime", {}).get("raw_lookback_hours", MIN_ONLINE_RAW_LOOKBACK_HOURS))
    return max(MIN_ONLINE_RAW_LOOKBACK_HOURS, configured)


def _sample_time(path, tz_name):
    match = RAW_NAME.fullmatch(Path(path).name)
    if not match:
        return None
    dt = datetime.strptime(match.group(1), "%Y%m%d%H%M")
    if dt.minute not in (0, 15, 30, 45):
        return None
    return dt.replace(tzinfo=ZoneInfo(tz_name))


def discover_raw(raw_root, tz_name):
    root = Path(raw_root)
    candidates = defaultdict(list)
    if not root.is_dir():
        raise FileNotFoundError(f"raw_root is not a directory: {root}")
    for folder in root.iterdir():
        if not folder.is_dir() or not re.fullmatch(r"\d{6}", folder.name):
            continue
        for path in folder.glob("olt_*_uni_port.csv*"):
            sample = _sample_time(path, tz_name)
            if sample and path.parent.name == sample.strftime("%Y%m"):
                candidates[time_text(sample)].append(path)
    for values in candidates.values():
        values.sort(key=lambda p: p.name)
    return candidates


def _stable(path, stability_file, stability_seconds, marker_suffix=""):
    now = now_local("UTC").timestamp()
    stat = path.stat()
    key = str(path.resolve())
    try:
        seen = json.loads(Path(stability_file).read_text(encoding="utf-8"))
    except FileNotFoundError:
        seen = {}
    previous = seen.get(key)
    marker = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "first_seen": now}
    if previous and previous.get("size") == stat.st_size and previous.get("mtime_ns") == stat.st_mtime_ns:
        marker["first_seen"] = previous.get("first_seen", now)
    seen[key] = marker
    atomic_json(stability_file, seen)
    stable_file = (now - marker["first_seen"] >= stability_seconds and
                   now - stat.st_mtime >= stability_seconds)
    if marker_suffix:
        marker_path = Path(str(path) + marker_suffix)
        if not marker_path.is_file() or now - marker_path.stat().st_mtime < stability_seconds:
            return False
    return stable_file


def _content_sha(path):
    h = hashlib.sha256()
    path = Path(path)
    process = None
    reader = None
    if path.name.endswith(".lzo"):
        lzop = shutil.which("lzop")
        require(lzop is not None, "Raw .lzo input requires the lzop executable on PATH")
        process = subprocess.Popen([lzop, "-dc", str(path)], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        stream = process.stdout
    else:
        stream = path.open("rb")
    try:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
        if process:
            stream.close()
            stderr = process.stderr.read().decode("utf-8", errors="replace")
            require(process.wait() == 0, f"lzop content hash failed for {path}: {stderr[:300]}")
        else:
            stream.close()
    finally:
        if process:
            if process.poll() is None:
                process.kill()
                process.wait()
            process.stderr.close()
    return h.hexdigest()


def _read_identity_index(cfg):
    active = json.loads((Path(cfg["state_dir"]) / "topology" / "active.json").read_text(encoding="utf-8"))
    folder = Path(cfg["state_dir"]) / "topology" / "versions" / active["version_id"]
    identity_by_address = {}
    mapped_olts = set()
    for row in read_csv(folder / "universe.csv"):
        address = row["raw_address"]
        if address in identity_by_address:
            raise ValueError("Duplicate raw address in active topology: " + address)
        start = row.get("identity_start_time", "")
        identity_by_address[address] = (int(row["raw_identity_id"]), start)
        mapped_olts.add(row["pon_key"].split("|")[0])
    return active, identity_by_address, mapped_olts


def _read_raw(path, index_by_address, mapped_olts, sample_time, tz_name, chunk_rows):
    source = Path(path)
    process = None
    if source.name.endswith(".lzo"):
        lzop = shutil.which("lzop")
        require(lzop is not None, "Raw .lzo input requires the lzop executable on PATH")
        process = subprocess.Popen([lzop, "-dc", str(source)], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        input_source = process.stdout
    else:
        input_source = source
    ids_parts, value_parts = [], []
    scanned = selected = invalid = pre_identity_skipped = 0
    try:
        reader = pd.read_csv(input_source, dtype=str, keep_default_na=False,
                             usecols=lambda name: name in RAW_COLUMNS, chunksize=chunk_rows)
        for chunk in reader:
            require(RAW_COLUMNS <= set(chunk.columns), "Required raw columns missing: " + str(source))
            scanned += len(chunk)
            olt = chunk["system_name"].str.strip().str.replace(r"_.*$", "", regex=True).str.replace(
                r"[^A-Za-z0-9]", "", regex=True).str.upper()
            chosen = olt.isin(mapped_olts)
            if not chosen.any():
                continue
            subset = chunk.loc[chosen]
            address_parts = subset["gpon_uni_onu"].str.extract(r"(\d+)\D+(\d+)\D+(\d+)$")
            require(address_parts.notna().all().all(), "Malformed ONU address in " + str(source))
            numeric_address = address_parts.astype(int).astype(str)
            pon_keys = olt.loc[chosen] + "|" + numeric_address[0] + "|" + numeric_address[1]
            raw_addresses = pon_keys + "|" + numeric_address[2]
            mapped = raw_addresses.map(index_by_address)
            keep = mapped.notna()
            if not keep.any():
                continue
            port_parts = subset.loc[keep, "gpon_uni_port"].str.extract(r"(\d+)\D+(\d+)\D+(\d+)$")
            require(port_parts.notna().all().all(), "Malformed UNI port for matched ONU in " + str(source))
            onu_port_parts = numeric_address.loc[keep, [0, 1]].reset_index(drop=True)
            expected_port_parts = port_parts.iloc[:, [1, 2]].astype(int).astype(str).reset_index(drop=True)
            require(np.array_equal(onu_port_parts.to_numpy(dtype=str), expected_port_parts.to_numpy(dtype=str)),
                    "gpon_uni_port does not match the slot/port encoded in gpon_uni_onu: " + str(source))
            kept_addresses = raw_addresses.loc[keep]
            sample = parse_time(sample_time, tz_name)
            valid_start = np.ones(len(kept_addresses), dtype=bool)
            starts = [index_by_address[a][1] for a in kept_addresses.tolist()]
            for i, value in enumerate(starts):
                if value and sample < parse_time(value, tz_name):
                    valid_start[i] = False
            pre_identity_skipped += int((~valid_start).sum())
            identity_ids = np.asarray([index_by_address[a][0] for a in kept_addresses.tolist()], dtype=np.int64)
            raw_counter = subset.loc[keep, "pmp_gpon_nni_offline_times"].str.strip()
            numeric = pd.to_numeric(raw_counter, errors="coerce").to_numpy(dtype=np.float64)
            finite = np.isfinite(numeric)
            invalid += int((~finite & raw_counter.ne("").to_numpy()).sum())
            numeric[~finite] = np.nan
            selected += len(identity_ids)
            ids_parts.append(identity_ids[valid_start])
            value_parts.append(numeric[valid_start])
        if process:
            input_source.close()
            stderr = process.stderr.read().decode("utf-8", errors="replace")
            require(process.wait() == 0, f"lzop decompression failed for {source}: {stderr[:500]}")
    except BaseException:
        if process and process.poll() is None:
            process.kill()
            process.wait()
        raise
    finally:
        if reader is not None:
            reader.close()
        if process:
            process.stderr.close()
    if ids_parts:
        ids = np.concatenate(ids_parts)
        values = np.concatenate(value_parts)
        order = np.argsort(ids, kind="stable")
        ids, values = ids[order], values[order]
        unique, starts = np.unique(ids, return_index=True)
        grouped = np.fmax.reduceat(values, starts)
        present = np.ones(len(unique), dtype=np.uint8)
    else:
        unique = np.empty(0, dtype=np.int64)
        grouped = np.empty(0, dtype=np.float64)
        present = np.empty(0, dtype=np.uint8)
    return unique.astype(np.int32), grouped.astype(np.float64), present, {
        "scanned_rows": scanned, "matched_uni_rows": selected, "matched_onus": len(unique),
        "invalid_offline_cells": invalid, "pre_identity_window_rows_skipped": pre_identity_skipped}


def _current_slot_rows(db_path):
    import sqlite3
    with sqlite3.connect(db_path) as db:
        return {row[0]: row[1] for row in db.execute("SELECT sample_time,fingerprint FROM raw_slots WHERE status='committed'")}


def _invalidate_existing_slot(db_path, sample_time, status, detail):
    import sqlite3
    with sqlite3.connect(db_path) as db:
        db.execute("UPDATE raw_slots SET status=?,stats_json=? WHERE sample_time=?",
                   (status, json.dumps({"invalidated_reason": detail}, ensure_ascii=False), sample_time))


def _invalidate_if_sources_changed(db_path, sample_time, paths):
    import sqlite3
    with sqlite3.connect(db_path) as db:
        row = db.execute("SELECT source_paths_json,source_stats_json FROM raw_slots WHERE sample_time=? AND status='committed'",
                         (sample_time,)).fetchone()
        if not row:
            return False
        prior_paths = set(json.loads(row[0]))
        current_paths = {str(p) for p in paths}
        changed = prior_paths != current_paths
        prior_stats = {r["path"]: (r["size"], r["mtime_ns"]) for r in json.loads(row[1])}
        for path in paths:
            try:
                stat = path.stat()
                if prior_stats.get(str(path)) != (stat.st_size, stat.st_mtime_ns):
                    changed = True
            except FileNotFoundError:
                changed = True
        if changed:
            db.execute("UPDATE raw_slots SET status='waiting_file_revision',stats_json=? WHERE sample_time=?",
                       (json.dumps({"invalidated_reason": "raw_source_set_or_file_state_changed"}), sample_time))
        return changed


def _commit_slot(cfg, sample_time, paths, identity_index, mapped_olts, content_hashes, expected_stats):
    import sqlite3
    sample_dt = parse_time(sample_time, cfg["timezone"])
    # Byte-level source state is checked both before and after parsing. The uncompressed
    # digest is used only for duplicate-content equality across CSV/LZO encodings.
    before_stats = {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in paths}
    require(before_stats == expected_stats, "Input file changed after digest; slot not committed: " + sample_time)
    selected = paths[0]
    parse_started = time.perf_counter()
    ids, offline, present, stats = _read_raw(selected, identity_index, mapped_olts, sample_time,
        cfg["timezone"], int(cfg["runtime"].get("chunk_rows", 200000)))
    parse_seconds = time.perf_counter() - parse_started
    after_stats = {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in paths}
    require(before_stats == after_stats, "Input file changed during read; slot not committed: " + sample_time)
    fingerprint = canonical_hash({"sample_time": sample_time, "content_sha256": content_hashes[0],
                                  "parser_version": PARSER_VERSION})
    folder = Path(cfg["state_dir"]) / "raw_slots"
    folder.mkdir(parents=True, exist_ok=True)
    cache_path = folder / (sample_dt.strftime("%Y%m%dT%H%M") + "_" + fingerprint[:12] + ".npz")
    fd, temp_name = tempfile.mkstemp(prefix=cache_path.name + ".", suffix=".tmp", dir=folder)
    os.close(fd)
    try:
        with open(temp_name, "wb") as f:
            np.savez_compressed(f, identity_ids=ids, offline=offline, present=present)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp_name, cache_path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)
    source_stats = [{"path": str(p), "size": before_stats[str(p)][0],
                     "mtime_ns": before_stats[str(p)][1], "uncompressed_sha256": h}
                    for p, h in zip(paths, content_hashes)]
    import sqlite3
    with sqlite3.connect(Path(cfg["state_dir"]) / "online_state.sqlite3") as db:
        db.execute("""INSERT INTO raw_slots(sample_time,fingerprint,parser_version,cache_path,
            source_paths_json,source_stats_json,stats_json,committed_at,status) VALUES(?,?,?,?,?,?,?,?,?)
            ON CONFLICT(sample_time) DO UPDATE SET fingerprint=excluded.fingerprint,
            parser_version=excluded.parser_version,cache_path=excluded.cache_path,
            source_paths_json=excluded.source_paths_json,source_stats_json=excluded.source_stats_json,
            stats_json=excluded.stats_json,committed_at=excluded.committed_at,status=excluded.status""",
            (sample_time, fingerprint, PARSER_VERSION, str(cache_path),
             json.dumps([str(p) for p in paths]), json.dumps(source_stats), json.dumps(stats),
             time_text(now_local(cfg["timezone"])), "committed"))
    committed_at = now_local(cfg["timezone"])
    expected_ready_at = parse_time(sample_time, cfg["timezone"]) + timedelta(minutes=15)
    latest_source_mtime = max(datetime.fromtimestamp(v[1] / 1e9, ZoneInfo(cfg["timezone"]))
                              for v in before_stats.values())
    return {"sample_time": sample_time, "fingerprint": fingerprint, "status": "committed",
            "cache_path": str(cache_path), "parse_seconds": round(parse_seconds, 3),
            "file_ready_lateness_seconds": round(max(0.0, (committed_at - expected_ready_at).total_seconds()), 3),
            "file_mtime_to_commit_seconds": round(max(0.0, (committed_at - latest_source_mtime).total_seconds()), 3),
            **stats}


def ingest_ready(cfg, only_recent_hours=None, sample_start=None, sample_end=None, cleanup=True):
    import sqlite3
    from common import atomic_json
    ingest_started = time.perf_counter()
    state_db = init_state_db(Path(cfg["state_dir"]) / "online_state.sqlite3")
    active, identity_index, mapped_olts = _read_identity_index(cfg)
    now = now_local(cfg["timezone"])
    cutoff = now - timedelta(hours=only_recent_hours) if only_recent_hours is not None else \
             now - timedelta(days=float(cfg["runtime"].get("cache_retention_days", 7)))
    start_bound = parse_time(sample_start, cfg["timezone"]) if sample_start else None
    end_bound = parse_time(sample_end, cfg["timezone"]) if sample_end else None
    files = discover_raw(cfg["raw_root"], cfg["timezone"])
    stability_file = Path(cfg["state_dir"]) / "file_stability.json"
    stability_seconds = float(cfg["runtime"].get("stability_seconds", 60))
    blocked, committed, skipped, errors = [], [], [], []
    existing = _current_slot_rows(state_db)
    ready = []
    for sample_time in sorted(files):
        sample_dt = parse_time(sample_time, cfg["timezone"])
        if (start_bound and sample_dt < start_bound) or (end_bound and sample_dt > end_bound):
            continue
        if start_bound is None and sample_dt < cutoff:
            continue
        paths = files[sample_time]
        _invalidate_if_sources_changed(state_db, sample_time, paths)
        states = [_stable(path, stability_file, stability_seconds,
                          str(cfg["runtime"].get("completion_marker_suffix") or "")) for path in paths]
        if not all(states):
            blocked.append({"sample_time": sample_time, "reason": "input_not_stable_for_required_duration",
                            "paths": [str(p) for p in paths]})
            continue
        ready.append((sample_time, paths))

    def process_one(sample_time, paths):
        try:
            digest_started = time.perf_counter()
            before = {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in paths}
            content_hashes = [_content_sha(p) for p in paths]
            digest_seconds = time.perf_counter() - digest_started
            after = {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in paths}
            require(before == after, "File changed while calculating content digest")
            if len(set(content_hashes)) > 1:
                _invalidate_existing_slot(state_db, sample_time, "blocked_conflict",
                                          "multiple_raw_files_for_slot_have_different_content")
                return "blocked", {"sample_time": sample_time, "reason": "conflicting_raw_files_for_same_slot",
                                    "paths": [str(p) for p in paths], "content_sha256": content_hashes}
            fingerprint = canonical_hash({"sample_time": sample_time, "content_sha256": content_hashes[0],
                                          "parser_version": PARSER_VERSION})
            if existing.get(sample_time) == fingerprint:
                return "skipped", {"sample_time": sample_time, "reason": "already_committed_identical_fingerprint"}
            result = _commit_slot(cfg, sample_time, paths, identity_index, mapped_olts,
                                  content_hashes, after)
            result["digest_seconds"] = round(digest_seconds, 3)
            return "committed", result
        except Exception as exc:
            _invalidate_existing_slot(state_db, sample_time, "blocked_read_error",
                                      f"{type(exc).__name__}: {exc}")
            return "error", {"sample_time": sample_time, "reason": f"{type(exc).__name__}: {exc}",
                              "paths": [str(p) for p in paths]}

    worker_count = max(1, min(2, int(cfg["runtime"].get("workers", 2))))
    with ThreadPoolExecutor(max_workers=worker_count) as pool:
        futures = [pool.submit(process_one, sample_time, paths) for sample_time, paths in ready]
        for future in as_completed(futures):
            status, result = future.result()
            {"committed": committed, "skipped": skipped, "blocked": blocked,
             "error": errors}[status].append(result)
    for collection in (committed, skipped, blocked, errors):
        collection.sort(key=lambda r: r.get("sample_time", ""))
    if cleanup:
        _cleanup_cache(cfg)
    report = {"scanned_slots": len(files), "committed": committed, "skipped": skipped,
              "blocked": blocked, "errors": errors, "topology_version": active["version_id"],
              "checked_at": time_text(now_local(cfg["timezone"])),
              "ingest_elapsed_seconds": round(time.perf_counter() - ingest_started, 3),
              "parse_seconds_committed_total": round(sum(r.get("parse_seconds", 0) for r in committed), 3),
              "digest_seconds_committed_total": round(sum(r.get("digest_seconds", 0) for r in committed), 3),
              "max_file_ready_lateness_seconds": round(max((r.get("file_ready_lateness_seconds", 0)
                                                               for r in committed), default=0), 3)}
    atomic_json(Path(cfg["state_dir"]) / "last_raw_ingest.json", report)
    return report


def _cleanup_cache(cfg):
    cutoff = now_local(cfg["timezone"]) - timedelta(days=float(cfg["runtime"].get("cache_retention_days", 7)))
    folder = Path(cfg["state_dir"]) / "raw_slots"
    import sqlite3
    with sqlite3.connect(Path(cfg["state_dir"]) / "online_state.sqlite3") as db:
        rows = db.execute("SELECT sample_time,cache_path FROM raw_slots").fetchall()
        referenced = {str(Path(path).resolve()) for _, path in rows if path}
        for sample_time, path in rows:
            try:
                if parse_time(sample_time, cfg["timezone"]) < cutoff:
                    Path(path).unlink(missing_ok=True)
                    db.execute("DELETE FROM raw_slots WHERE sample_time=?", (sample_time,))
            except (ValueError, OSError):
                continue
    for path in folder.glob("*.npz"):
        if str(path.resolve()) not in referenced:
            try:
                if now_local(cfg["timezone"]).timestamp() - path.stat().st_mtime > \
                        float(cfg["runtime"].get("cache_retention_days", 7)) * 86400:
                    path.unlink(missing_ok=True)
            except OSError:
                pass


def committed_window(cfg, decision_time):
    import sqlite3
    decision = parse_time(decision_time, cfg["timezone"])
    oldest = decision - timedelta(hours=24)
    samples = [time_text(oldest + timedelta(minutes=15 * i)) for i in range(96)]
    with sqlite3.connect(Path(cfg["state_dir"]) / "online_state.sqlite3") as db:
        rows = {row[0]: row[1] for row in db.execute(
            "SELECT sample_time,cache_path FROM raw_slots WHERE status='committed' AND sample_time IN (" +
            ",".join("?" for _ in samples) + ")", samples)}
    missing = [s for s in samples if s not in rows or not Path(rows[s]).is_file()]
    return samples, rows, missing


def load_window(cfg, decision_time, universe):
    samples, cache_rows, missing = committed_window(cfg, decision_time)
    if missing:
        return None, None, missing
    n = len(universe)
    work = Path(cfg["state_dir"]) / "scratch"
    work.mkdir(parents=True, exist_ok=True)
    tag = parse_time(decision_time, cfg["timezone"]).strftime("%Y%m%dT%H%M")
    offline_path, present_path = work / f"offline_{tag}.npy", work / f"present_{tag}.npy"
    offline = np.lib.format.open_memmap(offline_path, mode="w+", dtype=np.float64, shape=(n, 96))
    present = np.lib.format.open_memmap(present_path, mode="w+", dtype=np.uint8, shape=(n, 96))
    offline[:] = np.nan
    present[:] = 0
    position = {int(row["raw_identity_id"]): i for i, row in enumerate(universe)}
    for col, sample in enumerate(samples):
        with np.load(cache_rows[sample]) as data:
            ids = data["identity_ids"].astype(np.int64, copy=False)
            vals = data["offline"]
            pres = data["present"]
            row_ids = np.fromiter((position.get(int(identity_id), -1) for identity_id in ids),
                                  dtype=np.int64, count=len(ids))
            valid = row_ids >= 0
            offline[row_ids[valid], col] = vals[valid]
            present[row_ids[valid], col] = pres[valid]
    offline.flush()
    present.flush()
    return offline, present, []

