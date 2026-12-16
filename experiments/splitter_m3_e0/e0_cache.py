"""Read trusted local v2/legacy caches or UNI snapshots. All new writes stay in the E0 run."""
from __future__ import annotations

import contextlib
import zipfile
import shutil
import subprocess
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from e0_inputs import ISSUES, STEP, WEEK, check, csvrows, digest, get_json, hashfile, pinned, write_json

METRICS = {
    "rx": ("pmp_gpon_nni_optics_rx_power", "median"),
    "tx": ("pmp_gpon_uni_optics_tx_power", "median"),
    "ds": ("pmp_gpon_uni_ds_rate", "sum"),
    "us": ("pmp_gpon_uni_us_rate", "sum"),
    "offline": ("pmp_gpon_nni_offline_times", "max"),
    "recv_error": ("pmp_gpon_uni_recv_error_packets", "sum"),
    "tx_discard": ("pmp_gpon_uni_tx_discard_packets", "sum"),
    "err_ratio": ("pmp_gpon_uni_err_pkt_ratio", "max"),
}
NAMES = list(METRICS)
COLS = [n for n, op in METRICS.values()]
ID = ["system_time", "system_name", "gpon_uni_onu", "gpon_uni_port"]
AGG = {n: op for n, op in METRICS.values()}
SUMS = [n for n, op in AGG.items() if op == "sum"]
NEEDED = {str((t-2*WEEK+timedelta(days=i)).date()) for t in ISSUES for i in range(14)}

# The first eight-metric writer omitted scope_sha256 from cache_summary.json.
# These are digests of the original sorted unique pon_key lists, not file bytes.
# Counts only select a reference. They never authenticate a candidate CSV.
HISTORICAL_SCOPE_DIGESTS = {
    214: "cafaef25de9dd74f692e444261b476093728bb1de1b08196c1f3a6d1aeaa72ea",
    279: "0690c9b0df5a4a1ec24882f9b0ecfe6820c0e5b9504bdd481e1a550a964d5d2c",
}


def stamp(p):
    stat = p.stat()
    return dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns)


def unique_rows(path):
    rows = csvrows(path.read_bytes())
    check(len({x["day"] for x in rows}) == len(rows), f"Duplicate cache date in {path}")
    return {r["day"]: r for r in rows}


def resolve_v2_scope(meta, scope_paths, root):
    count = int(meta["scope_pons"])
    if "scope_sha256" in meta:
        expected = meta["scope_sha256"]
        check(isinstance(expected,str) and len(expected)==64, f"Invalid scope_sha256 in {root}")
        method = "summary_sha256"
    else:
        expected = HISTORICAL_SCOPE_DIGESTS.get(count)
        check(expected is not None, f"No scope_sha256 or frozen scope for {count} PONs in {root}")
        method = "historical_csv_no_summary_hash"
    for file in dict.fromkeys(scope_paths):
        if not file.is_file():
            continue
        scope = {r["pon_key"] for r in csvrows(file.read_bytes())}
        if len(scope)==count and digest(sorted(scope))==expected:
            return scope, method, expected
    raise ValueError(f"Cache scope digest not matched for {root} ({count} PONs, {method}). "
                     "Supply the original --scope-csv.")


def v2_sources(root, scope_paths):
    meta = get_json(root / "cache_summary.json")
    check(meta["status"] == "complete", f"Unfinished cache: {root}")
    scope, method, fingerprint = resolve_v2_scope(meta, scope_paths, root)
    if method == "historical_csv_no_summary_hash":
        print(f"[cache8] {root.name} scope_sha256 absent; matched frozen {len(scope)}-PON list. "
              "Checking observed PON keys before filtering each loaded day.",flush=True)
    rows = {}
    for day, r in unique_rows(root / "daily_cache_manifest.csv").items():
        if day not in NEEDED:
            continue
        file = root / "days" / (day+".pkl.gz")
        if int(r["source_files"]) != 96 or int(r["missing_snapshots"]) or not file.is_file():
            continue
        proof = get_json(file.with_name(day+".json"))
        check(all(str(proof[k]) == r[k] for k in ("day", "sha256", "source_files", "signature",
              "cache_bytes", "output_onu_rows")) and file.stat().st_size == int(r["cache_bytes"])
              and int(proof.get("missing_snapshots",0))==0,
              "V2 day seal mismatch: " + day)
        rows[day] = dict(kind="v2", path=str(file), stamp=stamp(file), sha=r["sha256"],
                         rows=int(r["output_onu_rows"]), scope_verification=method,
                         scope_digest=fingerprint, source_scope=sorted(scope))
    return scope, rows


def legacy_sources(root, plan):
    """The older all-35 format has no day hash. Only use on explicit trusted-root opt-in."""
    scope = {r["pon_key"] for r in csvrows(pinned((plan/"legacy_scope_pons.csv").read_bytes(),
                                                "legacy_scope_pons.csv"))}
    manifest = csvrows(pinned((plan/"legacy_cache_manifest.csv").read_bytes(), "legacy_cache_manifest.csv"))
    rows = {}
    for r in manifest:
        day, sig = r["day"], r["signature"]
        if day not in NEEDED:
            continue
        p = root / day / (sig+".pkl.gz")
        if int(r["source_files"]) != 96 or not p.is_file():
            continue
        proof = get_json(root / day / (sig+".json"))
        check(proof["day"] == day and proof["signature"] == sig and proof["source_files"] == 96
              and p.stat().st_size == int(r["cache_bytes"]) == proof["cache_bytes"]
              and int(proof["counts"]["output_physical_rows"]) == int(r["output_physical_rows"]),
              f"All-35 identity mismatch {day}")
        valid = {x["metric"] for x in proof["schema"] if x["present_files"] == 96}
        if set(COLS) <= valid:
            rows[day] = dict(kind="all35", path=str(p), stamp=stamp(p), sha=hashfile(p),
                             rows=int(r["output_physical_rows"]))
    return scope, rows


def inventory(raw, day):
    found = {}
    date = day.replace("-", "")
    for root in {raw / date[:6], raw}:
        for suffix in (".csv", ".csv.lzo"):
            for p in sorted(root.glob("olt_" + date + "????_uni_port" + suffix)):
                t = datetime.strptime(p.name[4:16], "%Y%m%d%H%M")
                i = t.hour * 4 + t.minute // 15
                check(t.minute % 15 == 0 and i not in found, f"Duplicate/off-grid file for {t}")
                check(p.stat().st_size > 0, "Empty source: " + str(p))
                found[i] = dict(path=str(p.resolve()), stamp=stamp(p))
    return [found.get(i) for i in range(96)]


@contextlib.contextmanager
def stream(path):
    if path.suffix != ".lzo":
        with path.open("rb") as f:
            yield f
        return
    check(shutil.which("lzop"), "Install lzop or put its directory on PATH for .lzo files")
    with tempfile.TemporaryFile() as err, subprocess.Popen(
            ["lzop", "-dc", str(path)], stdout=subprocess.PIPE, stderr=err) as proc:
        try:
            yield proc.stdout
            proc.stdout.close()
            check(proc.wait() == 0, f"lzop failed for {path}")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


def numeric(df):
    for name in COLS:
        x = pd.to_numeric(df[name], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan, copy=True)
        x[~np.isfinite(x)] = np.nan
        df[name] = x


def aggregate(frame, by):
    gb = frame.groupby(by, sort=False, observed=True)
    result = gb[COLS].agg(AGG)
    result[SUMS] = gb[SUMS].sum(min_count=1)
    return result.reset_index()


def read_raw(source, when, index, olts, chunksize=120000):
    path = Path(source["path"])
    check(stamp(path) == source["stamp"], f"Source changed before reading {path}")
    frames = []
    n = 0
    with stream(path) as f:
        with pd.read_csv(f, dtype=str, keep_default_na=False, chunksize=chunksize,
                         usecols=ID + COLS, encoding="utf-8-sig") as reader:
            for chunk in reader:
                n += len(chunk)
                # Cheap prefix filter before the address regex on the selected OLTs.
                name = (chunk.system_name.str.strip().str.replace(r"_.*$", "", regex=True)
                        .str.replace(r"[^A-Za-z0-9]", "", regex=True).str.upper())
                subset = chunk.loc[name.isin(olts)]
                if subset.empty:
                    continue
                addr = subset.gpon_uni_onu.str.strip().str.extract(r"(\d+)\D+(\d+)\D+(\d+)$")
                check(not addr.isna().any().any(), "Unparseable address for monitored OLT: " + path.name)
                addr = addr.astype(int).astype(str)
                keys = name.loc[subset.index] + "|" + addr[0] + "|" + addr[1] + "|" + addr[2]
                ids = keys.map(index).dropna().astype(int)
                if ids.empty:
                    continue
                selected = subset.loc[ids.index].copy()
                ts = pd.to_datetime(selected.system_time, format="mixed", errors="coerce")
                check(ts.eq(when).all(), "Source time mismatch in " + path.name)
                selected["row"] = ids
                selected["port"] = selected.gpon_uni_port.str.strip()
                check(selected.port.ne("").all(), "Missing port in " + path.name)
                frames.append(selected[["row", "port"] + COLS])
    check(n > 0 and stamp(path) == source["stamp"], f"Empty or modified file {path}")
    if not frames:
        return np.empty(0, dtype=np.int64), np.empty((0, len(COLS)))
    df = pd.concat(frames, ignore_index=True).drop_duplicates()
    check(not df.duplicated(["row","port"]).any(), "Conflicting physical rows in " + path.name)
    numeric(df)
    final = aggregate(df, ["row"])
    return final.row.to_numpy(int), final[COLS].to_numpy(float)


def read_cache(item, day, index, coverage=None):
    p = Path(item["path"])
    check(stamp(p) == item["stamp"] and hashfile(p) == item["sha"], f"Cache changed {p}")
    # Project-owned pandas pickle caches only. Never accept pickle data from a review ZIP.
    df = pd.read_pickle(p, compression="gzip")
    check(stamp(p) == item["stamp"] and len(df) == item["rows"], f"Cache row count changed {day}")
    check(set(["pon_key","ont","sample_time"]+COLS) <= set(df.columns), "Incomplete metric schema")
    if item["kind"]=="v2":
        # Before restricting to training keys, check the source's entire scope, including
        # keys outside the pilot and keys covered by another higher priority cache.
        declared = set(item["source_scope"])
        check(digest(sorted(declared))==item["scope_digest"], f"Scope changed for {day}")
        pon = df.pon_key.drop_duplicates()
        observed = set(pon.astype(str))
        check(not pon.isna().any() and observed and observed <= declared,
              f"Unexpected PON keys outside the verified cache scope: {day} {p}")
        if coverage is not None:
            coverage.append(dict(day=day,source=p.parent.parent.name,
                                 scope_verification=item["scope_verification"],
                                 scope_digest=item["scope_digest"],declared_pons=len(declared),
                                 observed_pons=len(observed),assigned_pons=len(item["pons"]),
                                 assigned_without_rows=len(set(item["pons"])-observed)))
    times = pd.to_datetime(df.sample_time, format="mixed", errors="raise")
    check(times.dt.tz is None and times.dt.normalize().eq(pd.Timestamp(day)).all()
          and times.dt.floor("15min").eq(times).all(), f"Cache time mismatch {day}")
    slots = times.dt.hour * 4 + times.dt.minute // 15
    check(set(slots) == set(range(96)), f"Cache lacks evidence for one or more time slots {day}. Use --raw-only.")
    key = df.pon_key.astype(str) + "|" + df.ont.astype(str)
    ids = key.map(index).dropna().astype(int)
    physical = item["kind"] == "all35"
    df = df.loc[ids.index, COLS + (["uni_port"] if physical else [])].copy()
    df["row"] = ids
    df["slot"] = slots.loc[ids.index]
    check(not df.duplicated(["row","slot"] + (["uni_port"] if physical else [])).any(),
          "Duplicate cache identity at " + day)
    numeric(df)
    if physical:
        df = aggregate(df, ["row", "slot"])
    return df.row.to_numpy(int), df.slot.to_numpy(int), df[COLS].to_numpy(float)


def atomic_array(path, **arrays):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".pending")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    tmp.replace(path)


def checked_npz(path, sig):
    try:
        with np.load(path, allow_pickle=False) as z:
            check(z["signature"].item() == sig, f"Changed input for {path}")
            return {k: z[k] for k in z.files if k != "signature"}
    except (OSError, EOFError, KeyError, ValueError, zipfile.BadZipFile):
        raise ValueError("Unreadable or changed checkpoint: " + str(path))


def metric_audit(keys, data):
    # Equal readings are descriptive. Zero traffic, rounding and shared collection can all cause ties.
    pons = np.array([p for p,_ in keys])
    order = pons.argsort(kind="stable")
    sorted_pons = pons[order]
    starts = np.flatnonzero(np.r_[True, sorted_pons[1:] != sorted_pons[:-1]])
    result = {}
    for j,name in enumerate(NAMES):
        x = data[order,:,j]
        ok = np.isfinite(x)
        multiple = np.add.reduceat(ok,starts,axis=0)>=3
        lo = np.fmin.reduceat(x,starts,axis=0)
        hi = np.fmax.reduceat(x,starts,axis=0)
        equal = multiple & (lo==hi)
        result[name] = dict(finite_rows=int(ok.sum()),zero_rows=int((x==0).sum()),
                            negative_rows=int((x<0).sum()),pon_slots_3plus=int(multiple.sum()),
                            all_equal=int(equal.sum()),all_equal_nonzero=int((equal & (lo!=0)).sum()),
                            min_value=float(np.nanmin(x)) if ok.any() else None,
                            max_value=float(np.nanmax(x)) if ok.any() else None)
    return result


def build_day(plan, keys, folder, key_sig, smoke=False):
    day = plan["day"]
    sig = digest([plan, key_sig])
    result = folder / "days" / (day+".npz")
    audit = result.with_suffix(".json")
    if result.is_file() and audit.is_file():
        info = get_json(audit)
        check(info["signature"] == sig and info["sha256"] == hashfile(result),
              f"Day checkpoint changed {day}. Preserve results and choose a separate --output.")
        return info, True
    n = len(keys)
    data = np.full((n, 96, len(COLS)), np.nan)
    seen = np.zeros((n, 96), dtype=np.uint8)
    sources = plan["caches"]
    coverage = []
    for item in sources:
        covered = set(item["pons"])
        index = {p+"|"+ont: i for i,(p,ont) in enumerate(keys) if p in covered}
        rows, slots, values = read_cache(item, day, index, coverage)
        seen[rows, slots] = 1
        data[rows, slots] = values
    nraw, nreuse = 0, 0
    pending = set(plan["raw_pons"])
    if pending:
        index = {p+"|"+ont: i for i,(p,ont) in enumerate(keys) if p in pending}
        olts = {p.split("|")[0] for p in pending}
        for slot, source in enumerate(plan["raw"]):
            if smoke and slot != 0:
                break
            check(source, f"Missing raw slot {day}/{slot}")
            path = folder/"slots"/day/f"{slot:02d}.npz"
            slot_sig = digest([source, day, slot, key_sig, sorted(pending)])
            if path.exists():
                recovered = checked_npz(path, slot_sig)
                rows, values = recovered["rows"], recovered["values"]
                nreuse += 1
            else:
                when = datetime.fromisoformat(day) + slot * STEP
                rows, values = read_raw(source, when, index, olts)
                check(values.shape == (len(rows), len(COLS)), "Bad raw shape")
                atomic_array(path, rows=rows, values=values, signature=slot_sig)
                nraw += 1
            seen[rows, slot] = 1
            data[rows, slot] = values
            if slot % 12 == 11:
                print(f"[raw] {day} {slot+1}/96 new={nraw} reused={nreuse}", flush=True)
    if smoke:
        if pending and not seen[list(index.values()),0].any():
            print(f"[warning] First raw slot matched no selected ONU: {day}. Check identifiers.",flush=True)
        return dict(day=day, raw_new=nraw, raw_reused=nreuse, matched=int(seen.sum())), False
    check(seen.any(axis=0).all(), f"No matched ONU for a whole slot {day}. Inspect inputs.")
    raw_counts = seen[list(index.values())].sum(axis=0) if pending else np.zeros(96,dtype=int)
    if pending and len(pending)>=10:
        check(raw_counts.any(),f"No match in the raw portion of the day {day}. Check source and identifiers.")
    atomic_array(result, seen=seen, data=data, signature=sig)
    info = dict(day=day, signature=sig, sha256=hashfile(result), raw_new=nraw, raw_reused=nreuse,
                matched=int(seen.sum()), cached_pons=sum(len(x["pons"]) for x in sources),
                raw_pons=len(pending), raw_matched=int(raw_counts.sum()),
                raw_slots_without_match=int((raw_counts==0).sum()) if pending else 0,
                slots=96, metrics=metric_audit(keys,data),cache_scope=coverage,
                finite={field:int(np.isfinite(data[:,:,j]).sum()) for j,field in enumerate(NAMES)})
    write_json(audit, info)
    return info, False
