"""Read only representative UNI snapshots. No raw rows or subscriber IDs are exported."""
from __future__ import annotations

import contextlib
import math
import re
import shutil
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path

import pandas as pd

from replay_evidence import check

OFFLINE = "pmp_gpon_nni_offline_times"
COLUMNS = {"system_name", "gpon_uni_onu", "gpon_uni_port", OFFLINE}
ADDRESS = re.compile(r"(\d+)\D+(\d+)\D+(\d+)$")


def sample_times(slots, count):
    current = [s for s in slots if s["in_primary_window"]]
    check(len(current) == 96, "Expected 96 primary slots")
    if not count:
        return []
    chosen = [current[-1]]
    if count >= 2:
        # Prefer a strong comparison slot far from T-15, using cache presence only.
        chosen.append(max(current[:48], key=lambda s: (s["other_same_pon_present"], s["other_pons_same_olt_present"] or 0)))
    if count == 3:
        chosen.append(max(current[48:95], key=lambda s: (s["other_same_pon_present"], s["other_pons_same_olt_present"] or 0)))
    return chosen


def inventory(root, time_text):
    stamp = datetime.fromisoformat(time_text).strftime("%Y%m%d%H%M")
    name = f"olt_{stamp}_uni_port.csv"
    paths = {p.resolve() for folder in (root / stamp[:6], root) for p in (folder / name, folder / (name+".lzo")) if p.is_file()}
    result = []
    for path in sorted(paths):
        stat = path.stat()
        result.append(dict(path=str(path), size=stat.st_size, mtime_ns=stat.st_mtime_ns))
    return result


@contextlib.contextmanager
def open_data(path):
    if path.suffix != ".lzo":
        with path.open("rb") as f:
            yield f
        return
    program = shutil.which("lzop")
    check(program, "Missing lzop executable")
    with tempfile.TemporaryFile() as err:
        with subprocess.Popen([program, "-dc", str(path)], stdout=subprocess.PIPE, stderr=err) as proc:
            try:
                yield proc.stdout
                proc.stdout.close()
                if proc.wait() != 0:
                    raise ValueError("lzop decompression failed")
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()


def scan(path, when, pon, addresses, known):
    olt = pon.split("|")[0]
    target, numeric, other, new, elsewhere = set(), set(), set(), set(), set()
    valid_port, time_valid, time_and_port = set(), set(), set()
    scanned = selected = malformed = empty_port = mismatch_port = mismatch_time = unknown_time = 0
    time_available = None
    with open_data(path) as stream:
        with pd.read_csv(stream, usecols=lambda c: c in COLUMNS or c == "system_time",
                         dtype=str, keep_default_na=False, chunksize=100000, encoding="utf-8-sig") as reader:
            for chunk in reader:
                check(COLUMNS <= set(chunk.columns), "UNI snapshot lacks required columns")
                time_available = "system_time" in chunk
                scanned += len(chunk)
                normalized = (chunk.system_name.str.strip().str.replace(r"_.*$", "", regex=True)
                              .str.replace(r"[^A-Za-z0-9]", "", regex=True).str.upper())
                chosen = chunk.loc[normalized.eq(olt)]
                selected += len(chosen)
                if chosen.empty:
                    continue
                if time_available:
                    parsed = pd.to_datetime(chosen.system_time, errors="coerce", format="mixed")
                    unknown_time += int(parsed.isna().sum())
                    mismatch_time += int((parsed.notna() & parsed.ne(when)).sum())
                    chosen = chosen.assign(time_matches=parsed.eq(when))
                else:
                    chosen = chosen.assign(time_matches=False)
                for r in chosen.itertuples(index=False):
                    match = ADDRESS.search(r.gpon_uni_onu)
                    if not match:
                        malformed += 1
                        continue
                    slot, port, ont = map(int, match.groups())
                    prefix = f"{olt}|{slot}|{port}"
                    key = f"{prefix}|{ont}"
                    if prefix != pon:
                        elsewhere.add(key)
                        continue
                    if key not in known:
                        new.add(key)
                    if key not in addresses:
                        other.add(key)
                        continue
                    target.add(key)
                    if not r.gpon_uni_port.strip():
                        empty_port += 1
                    port_info = ADDRESS.search(r.gpon_uni_port)
                    if port_info and tuple(map(int, port_info.groups()[-2:])) != (slot, port):
                        mismatch_port += 1
                    elif port_info:
                        valid_port.add(key)
                        if r.time_matches:
                            time_and_port.add(key)
                    if r.time_matches:
                        time_valid.add(key)
                    try:
                        if math.isfinite(float(getattr(r, OFFLINE))):
                            numeric.add(key)
                    except (TypeError, ValueError):
                        pass
    check(scanned > 0, "Empty UNI snapshot")
    flags = []
    if not time_available:
        flags.append("time_column_unavailable")
    if mismatch_time or unknown_time:
        flags.append("olt_time_unverified_or_mismatch")
    if malformed or empty_port or mismatch_port:
        flags.append("address_or_port_quality")
    if target:
        flags.append("raw_target_address_seen")
        if time_and_port:
            flags.append("raw_matching_time_and_port_cache_absent")
        else:
            flags.append("verify_target_timestamp_or_port")
    elif other:
        flags.append("raw_other_onus_visible_target_keys_absent")
    elif elsewhere:
        flags.append("raw_pon_absent_other_pons_visible")
    elif not selected:
        flags.append("raw_olt_absent")
    else:
        flags.append("no_parseable_olt_keys")
    if new:
        flags.append("raw_pon_keys_outside_frozen_topology")
    return dict(scanned_rows=scanned, olt_rows=selected, raw_target_keys=len(target), raw_numeric_target_keys=len(numeric),
                raw_target_valid_port_keys=len(valid_port), raw_target_matching_time_keys=len(time_valid),
                raw_target_matching_time_and_port_keys=len(time_and_port),
                raw_other_pon_members=len(other), raw_extra_pon_keys=len(new), raw_known_other_pon_members=len(other & known),
                raw_other_pons_same_olt_keys=len(elsewhere), malformed_olt_rows=malformed, empty_target_ports=empty_port,
                inconsistent_target_ports=mismatch_port, time_column=time_available, mismatched_olt_times=mismatch_time,
                unparsed_olt_times=unknown_time, evidence="|".join(flags))


def probe(root, runtime, summary, slot, sources):
    row = {k: summary[k] for k in ("event_id", "reference_no", "object_id", "stage", "pon_key")}
    row.update(sample_time=slot["sample_time"], cache_target_present=slot["target_present"],
               cache_other_same_pon_present=slot["other_same_pon_present"],
               cache_other_pons_same_olt_present=slot["other_pons_same_olt_present"])
    check(not row["cache_target_present"], "Raw absence check called on a visible target")
    if len(sources) != 1:
        return dict(row, status="ambiguous_files" if sources else "missing_file")
    pon = row["pon_key"]
    group = runtime["groups"][row["object_id"]]
    keys = runtime["keys"]

    def address(i):
        p, ont = keys[i]
        return f"{p}|{int(ont)}"

    addresses = {address(int(i)) for i in group["affected"]}
    known = {address(i) for i in runtime["pon_rows"][pon]}
    src = sources[0]
    path = Path(src["path"])
    row.update(raw_filename=path.name, size=src["size"], mtime_ns=src["mtime_ns"])
    try:
        result = scan(path, datetime.fromisoformat(row["sample_time"]), pon, addresses, known)
        check(inventory(root, row["sample_time"]) == sources, "Raw file changed during scan")
    except (OSError, ValueError, EOFError, subprocess.SubprocessError) as exc:
        print(f'[raw unavailable] {row["reference_no"]} {path.name}: {exc}', flush=True)
        return dict(row, status="scan_error", error_type=type(exc).__name__)
    if result["raw_known_other_pon_members"] != row["cache_other_same_pon_present"]:
        result["evidence"] += "|other_pon_members_count_differs_from_cache"
    return dict(row, status="scanned", **result)
