#!/usr/bin/env python3
"""Resolve January OM splitter labels to ONU BSNs through two HTTP APIs.

The program deliberately separates local preparation, remote collection, and
normalisation. Successful HTTP responses are stored in SQLite, so interrupted
runs continue without repeating completed calls.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import re
import sqlite3
import ssl
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


DEFAULT_FIELDS = {
    "api1": {
        "exchange1": ["exchange1", "exchange_1", "fromexchange", "exchangea"],
        "exchange2": ["exchange2", "exchange_2", "toexchange", "exchangeb"],
        "cable_code": ["cablecode", "cable_code", "cable", "cableno", "cableid"],
        "core_start": ["corestart", "core_start", "fromcore", "startcore"],
        "core_end": ["coreend", "core_end", "tocore", "endcore"],
    },
    "api2": {
        "splitter_id": ["splitterid", "splitter_id", "splittercode", "splitter_code", "splitter"],
        "s1_id": ["s1", "s1id", "s1_id", "s1code", "s1_code", "s1splitterid"],
        "s2_id": ["s2", "s2id", "s2_id", "s2code", "s2_code", "s2splitterid"],
        "s3_id": ["s3", "s3id", "s3_id", "s3code", "s3_code", "s3splitterid"],
        "s1_port_id": ["s1portid", "s1_port_id", "s1port"],
        "s2_port_id": ["s2portid", "s2_port_id", "s2port"],
        "s3_port_id": ["s3portid", "s3_port_id", "s3port"],
        "bsn": ["bsn", "serviceno", "service_no", "serviceid", "service_id"],
        "onu_id": ["niden", "onuid", "onu_id", "onu", "ontid", "ont_id"],
    },
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def clean(value: Any) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def json_list(value: str) -> list[str]:
    try:
        result = json.loads(value or "[]")
    except json.JSONDecodeError:
        return []
    return [clean(v) for v in result if clean(v)] if isinstance(result, list) else []


def canonical_splitter(value: Any) -> str:
    """Normalise punctuation/case while retaining S2/S3 and SS/LL suffixes."""
    return re.sub(r"[^A-Z0-9]", "", clean(value).upper())


def looks_like_splitter(value: Any) -> bool:
    # API topology also contains RZ and other named splitter families.  The
    # OM-label parser remains narrower; a valid cable response must not fail
    # because one neighbouring splitter uses a different naming convention.
    return bool(re.fullmatch(r"[A-Z0-9]{4,}S[123](?:SS|LL)?", canonical_splitter(value)))


def splitter_values(value: Any) -> list[str]:
    """Split a response cell that may contain one or several splitter IDs."""
    text = clean(value)
    if not text:
        return []
    values = re.split(r"[,;|/\n]+", text)
    result = []
    for item in values:
        item = canonical_splitter(item)
        if item and item not in result:
            result.append(item)
    return result


def pon_key(olt: str, slot: str, port: str) -> str:
    try:
        return f"{clean(olt).upper()}|{int(clean(slot))}|{int(clean(port))}"
    except (TypeError, ValueError):
        return ""


def read_csv_rows(path: Path) -> Iterable[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        yield from csv.DictReader(handle)


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def prepare(args: argparse.Namespace) -> None:
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    labels = list(read_csv_rows(Path(args.labels)))
    events = list(read_csv_rows(Path(args.events)))
    january_events = {r["event_id"]: r for r in events if clean(r.get("detected_time", "")).startswith("2026-01")}
    labels = [r for r in labels if r.get("event_id") in january_events]

    target_rows: list[dict[str, str]] = []
    targets_by_pon: dict[str, dict[str, set[str]]] = {}
    for label in labels:
        pons = json_list(label.get("confirmed_pons_json", ""))
        if not pons:
            target_rows.append({
                "event_id": label["event_id"], "reference_no": label.get("reference_no", ""),
                "detected_time": label.get("detected_time", ""), "splitter_id": label.get("splitter_id", ""),
                "splitter_core_id": label.get("splitter_core_id", ""), "pon_key": "",
                "target_status": "no_confirmed_pon",
            })
        for pkey in pons:
            row = {
                "event_id": label["event_id"], "reference_no": label.get("reference_no", ""),
                "detected_time": label.get("detected_time", ""), "splitter_id": label.get("splitter_id", ""),
                "splitter_core_id": label.get("splitter_core_id", ""), "pon_key": pkey,
                "target_status": "ready",
            }
            target_rows.append(row)
            bucket = targets_by_pon.setdefault(pkey, {"events": set(), "references": set(), "splitters": set()})
            bucket["events"].add(row["event_id"])
            bucket["references"].add(row["reference_no"])
            bucket["splitters"].add(row["splitter_core_id"] or row["splitter_id"])

    write_csv(output / "january_om_splitter_pon_targets.csv", target_rows)

    no_splitter = []
    label_event_ids = {r["event_id"] for r in labels}
    for event_id, event in january_events.items():
        if event_id not in label_event_ids:
            no_splitter.append(event)
    write_csv(output / "january_om_without_splitter.csv", no_splitter, list(events[0]) if events else [])

    wanted_pons = set(targets_by_pon)
    candidate_map: dict[tuple[str, str], dict[str, Any]] = {}
    source_rows = 0
    with Path(args.uim).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"SERVICENO", "CARD_NAME", "NIDEN", "OLT_ID", "OLT_SLOT", "OLT_PORT"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"UIM is missing columns: {sorted(missing)}")
        for row in reader:
            source_rows += 1
            bsn = clean(row.get("SERVICENO"))
            pkey = pon_key(row.get("OLT_ID", ""), row.get("OLT_SLOT", ""), row.get("OLT_PORT", ""))
            if not bsn or pkey not in wanted_pons:
                continue
            key = (bsn, pkey)
            item = candidate_map.setdefault(key, {
                "bsn": bsn, "serviceno": bsn, "card_names": set(), "niden_raw_values": set(),
                "pon_key": pkey, "olt_id": clean(row.get("OLT_ID")).upper(),
                "olt_slot": str(int(clean(row.get("OLT_SLOT")))),
                "olt_port": str(int(clean(row.get("OLT_PORT")))), "uim_row_count": 0,
            })
            item["uim_row_count"] += 1
            if clean(row.get("CARD_NAME")):
                item["card_names"].add(clean(row.get("CARD_NAME")))
            if clean(row.get("NIDEN")):
                item["niden_raw_values"].add(clean(row.get("NIDEN")))

    candidates: list[dict[str, Any]] = []
    for (_, pkey), item in sorted(candidate_map.items()):
        target = targets_by_pon[pkey]
        card_splitters = sorted({canonical_splitter(v) for v in item["card_names"] if looks_like_splitter(v)})
        candidates.append({
            "bsn": item["bsn"], "serviceno": item["serviceno"],
            "card_names_json": json.dumps(sorted(item["card_names"]), ensure_ascii=False),
            "uim_card_splitter_ids_json": json.dumps(card_splitters, ensure_ascii=False),
            "niden_raw_values_json": json.dumps(sorted(item["niden_raw_values"]), ensure_ascii=False),
            "pon_key": pkey, "olt_id": item["olt_id"], "olt_slot": item["olt_slot"],
            "olt_port": item["olt_port"], "uim_row_count": item["uim_row_count"],
            "target_event_ids_json": json.dumps(sorted(target["events"]), ensure_ascii=False),
            "target_reference_nos_json": json.dumps(sorted(target["references"]), ensure_ascii=False),
            "target_splitter_ids_json": json.dumps(sorted(target["splitters"]), ensure_ascii=False),
        })
    direct_by_pon: dict[str, set[str]] = {}
    for candidate in candidates:
        direct_by_pon.setdefault(candidate["pon_key"], set()).update(
            re.sub(r"(?:SS|LL)$", "", value)
            for value in json_list(candidate["uim_card_splitter_ids_json"])
        )
    target_splitters_by_pon = {
        pkey: {canonical_splitter(value) for value in values["splitters"]}
        for pkey, values in targets_by_pon.items()
    }
    api_required_pons = {
        pkey for pkey, values in target_splitters_by_pon.items()
        if not values.issubset(direct_by_pon.get(pkey, set()))
    }
    for candidate in candidates:
        candidate["api_required"] = str(candidate["pon_key"] in api_required_pons)
        candidate["api_reason"] = (
            "pon_has_target_not_resolved_by_uim_card_name"
            if candidate["pon_key"] in api_required_pons else "all_pon_targets_resolved_by_uim_card_name"
        )
    write_csv(output / "january_candidate_onus.csv", candidates)
    api_candidates = [r for r in candidates if r["pon_key"] in api_required_pons]
    write_csv(output / "api_candidate_onus.csv", api_candidates, list(candidates[0]) if candidates else [])

    candidates_by_pon: dict[str, list[dict[str, Any]]] = {}
    for candidate in candidates:
        candidates_by_pon.setdefault(candidate["pon_key"], []).append(candidate)
    direct_matches: list[dict[str, Any]] = []
    for target in target_rows:
        target_core = canonical_splitter(target.get("splitter_core_id", ""))
        if not target.get("pon_key") or not target_core:
            continue
        for candidate in candidates_by_pon.get(target["pon_key"], []):
            card_values = json_list(candidate["uim_card_splitter_ids_json"])
            matched_cards = [v for v in card_values if re.sub(r"(?:SS|LL)$", "", v) == target_core]
            for matched_card in matched_cards:
                direct_matches.append({
                    **target, "bsn": candidate["bsn"], "serviceno": candidate["serviceno"],
                    "card_name_splitter_id": matched_card, "pon_key": candidate["pon_key"],
                    "card_names_json": candidate["card_names_json"],
                    "niden_raw_values_json": candidate["niden_raw_values_json"],
                    "match_source": "uim_card_name_exact",
                })
    write_csv(output / "january_om_onu_direct_matches.csv", direct_matches)

    covered = {r["pon_key"] for r in candidates}
    summary = {
        "generated_at": utc_now(), "uim_source_rows": source_rows,
        "january_events": len(january_events), "january_splitter_label_rows": len(labels),
        "january_splitter_pon_target_rows": len(target_rows), "target_pons": len(wanted_pons),
        "covered_target_pons": len(covered), "missing_target_pons": sorted(wanted_pons - covered),
        "candidate_uim_rows_after_bsn_pon_dedup": len(candidates),
        "unique_candidate_bsns": len({r["bsn"] for r in candidates}),
        "direct_uim_card_name_match_rows": len(direct_matches),
        "fully_resolved_pons_from_uim_card_name": len(wanted_pons - api_required_pons),
        "api_required_pons": len(api_required_pons),
        "unique_bsns_requiring_api1": len({r["bsn"] for r in api_candidates}),
        "events_without_parsed_splitter": len(no_splitter),
        "warning": "NIDEN is retained only as source text because the supplied CSV stores many values in scientific notation.",
    }
    (output / "prepare_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def expand_env(value: Any) -> Any:
    if isinstance(value, str):
        def replace(match: re.Match[str]) -> str:
            name = match.group(1)
            if name not in os.environ:
                raise ValueError(f"Environment variable {name} is required by config")
            return os.environ[name]
        return re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}", replace, value)
    if isinstance(value, dict):
        return {k: expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [expand_env(v) for v in value]
    return value


def load_config(path: Path) -> dict[str, Any]:
    return expand_env(json.loads(path.read_text(encoding="utf-8")))


def render(value: Any, context: dict[str, Any]) -> Any:
    # Typed placeholders preserve JSON types required by strict APIs.
    # Example: {"coreStart": {"$int": "core_start"}}.
    if isinstance(value, dict) and set(value) == {"$int"}:
        return int(clean(context[value["$int"]]))
    if isinstance(value, dict) and set(value) == {"$str"}:
        return clean(context[value["$str"]])
    if isinstance(value, dict) and set(value) == {"$value"}:
        return context[value["$value"]]
    if isinstance(value, str):
        return value.format_map(context)
    if isinstance(value, dict):
        return {k: render(v, context) for k, v in value.items()}
    if isinstance(value, list):
        return [render(v, context) for v in value]
    return value


def normal_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.lower())


def path_get(data: Any, path: str) -> Any:
    current = data
    if not path:
        return current
    for part in path.split("."):
        if isinstance(current, list):
            current = current[int(part)]
        elif isinstance(current, dict):
            current = current[part]
        else:
            raise KeyError(path)
    return current


def flatten_leaves(data: Any, prefix: str = "") -> list[tuple[str, str, Any]]:
    result: list[tuple[str, str, Any]] = []
    if isinstance(data, dict):
        for key, value in data.items():
            path = f"{prefix}.{key}" if prefix else key
            if isinstance(value, (dict, list)):
                result.extend(flatten_leaves(value, path))
            else:
                result.append((path, normal_key(key), value))
    elif isinstance(data, list):
        for index, value in enumerate(data):
            result.extend(flatten_leaves(value, f"{prefix}.{index}" if prefix else str(index)))
    return result


def field_value(record: Any, selectors: str | list[str]) -> str:
    selectors = [selectors] if isinstance(selectors, str) else selectors
    for selector in selectors:
        if "." in selector:
            try:
                value = path_get(record, selector)
            except (KeyError, IndexError, ValueError, TypeError):
                continue
            if clean(value):
                return clean(value)
    aliases = {normal_key(v) for v in selectors}
    leaves = flatten_leaves(record)
    matches = [(path.count("."), path, value) for path, key, value in leaves if key in aliases and clean(value)]
    if matches:
        return clean(sorted(matches)[0][2])
    return ""


def record_list(response: Any, records_path: str) -> list[Any]:
    if records_path:
        selected = path_get(response, records_path)
        return selected if isinstance(selected, list) else [selected]
    # Automatic mode: use the first non-empty list of dictionaries, otherwise root.
    queue = [response]
    while queue:
        value = queue.pop(0)
        if isinstance(value, list) and value and all(isinstance(v, dict) for v in value):
            return value
        if isinstance(value, dict):
            queue.extend(value.values())
        elif isinstance(value, list):
            queue.extend(value)
    return [response]


def record_matches(record: Any, spec: dict[str, Any] | None) -> bool:
    if not spec:
        return True
    actual = field_value(record, spec.get("field", ""))
    if "equals" in spec:
        return clean(actual).casefold() == clean(spec["equals"]).casefold()
    if "in" in spec:
        allowed = {clean(v).casefold() for v in spec["in"]}
        return clean(actual).casefold() in allowed
    return True


def response_fields(api_cfg: dict[str, Any], stage: str) -> dict[str, str | list[str]]:
    configured = api_cfg.get("response", {}).get("fields", {})
    result = dict(DEFAULT_FIELDS[stage])
    result.update(configured)
    return result


def normalise_api1(response: Any, cfg: dict[str, Any], bsn: str) -> list[dict[str, str]]:
    fields = response_fields(cfg, "api1")
    response_cfg = cfg.get("response", {})
    records = record_list(response, response_cfg.get("records_path", ""))
    rows = []
    seen = set()
    for record in records:
        if not record_matches(record, response_cfg.get("record_filter")):
            continue
        row = {
            name: field_value(record, selectors) or field_value(response, selectors)
            for name, selectors in fields.items()
        }
        if not row["cable_code"] or not row["core_start"] or not row["core_end"]:
            continue
        row["bsn"] = bsn
        key = tuple(row.get(k, "") for k in ["exchange1", "exchange2", "cable_code", "core_start", "core_end"])
        if key not in seen:
            seen.add(key)
            rows.append(row)
    # Root fallback is useful when records_path auto-selected a child list lacking parent fields.
    if not rows:
        row = {name: field_value(response, selectors) for name, selectors in fields.items()}
        if row["cable_code"] and row["core_start"] and row["core_end"]:
            row["bsn"] = bsn
            rows.append(row)
    return rows


def normalise_api2(response: Any, cfg: dict[str, Any], cable_key: str) -> list[dict[str, str]]:
    fields = response_fields(cfg, "api2")
    response_cfg = cfg.get("response", {})
    records = record_list(response, response_cfg.get("records_path", ""))
    result: list[dict[str, str]] = []
    seen = set()
    for ordinal, record in enumerate(records, 1):
        values = {
            name: field_value(record, selectors) or field_value(response, selectors)
            for name, selectors in fields.items()
        }
        splitters: list[tuple[str, str, str]] = []
        for stage_field, port_field, stage in [
            ("s1_id", "s1_port_id", "S1"), ("s2_id", "s2_port_id", "S2"),
            ("s3_id", "s3_port_id", "S3"),
        ]:
            splitters.extend(
                (value, stage, values.get(port_field, ""))
                for value in splitter_values(values.get(stage_field, ""))
            )
        for value in splitter_values(values.get("splitter_id", "")):
            match = re.search(r"S([123])(?:SS|LL)?$", value)
            splitters.append((value, f"S{match.group(1)}" if match else "", ""))
        for splitter, stage, port_id in splitters:
            key = (splitter, port_id, values.get("bsn", ""), values.get("onu_id", ""))
            if key in seen:
                continue
            seen.add(key)
            result.append({
                "cable_key": cable_key, "response_record_ordinal": str(ordinal),
                "splitter_id": splitter, "splitter_core_id": re.sub(r"(?:SS|LL)$", "", splitter),
                "splitter_stage": stage, "splitter_port_id": port_id,
                "response_bsn": values.get("bsn", ""),
                "response_onu_id": values.get("onu_id", ""),
            })
    if not result:
        values = {name: field_value(response, selectors) for name, selectors in fields.items()}
        for field, stage in [("s1_id", "S1"), ("s2_id", "S2"), ("s3_id", "S3"), ("splitter_id", "")]:
            for splitter in splitter_values(values.get(field, "")):
                inferred = re.search(r"S([123])(?:SS|LL)?$", splitter)
                result.append({
                    "cable_key": cable_key, "response_record_ordinal": "1", "splitter_id": splitter,
                    "splitter_core_id": re.sub(r"(?:SS|LL)$", "", splitter),
                    "splitter_stage": stage or (f"S{inferred.group(1)}" if inferred else ""),
                    "splitter_port_id": "",
                    "response_bsn": values.get("bsn", ""), "response_onu_id": values.get("onu_id", ""),
                })
    return result


def request_key(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


class Cache:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.lock = threading.Lock()
        with self.connect() as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS api_cache (
                    stage TEXT NOT NULL, request_key TEXT NOT NULL, subject TEXT NOT NULL,
                    payload_json TEXT NOT NULL, status TEXT NOT NULL, http_status INTEGER,
                    response_json TEXT, error TEXT, attempts INTEGER NOT NULL, updated_at TEXT NOT NULL,
                    PRIMARY KEY(stage, request_key)
                )
            """)

    def connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=60)

    def successful(self, stage: str) -> set[str]:
        with self.connect() as db:
            return {r[0] for r in db.execute(
                "SELECT request_key FROM api_cache WHERE stage=? AND status='success'", (stage,)
            )}

    def put(self, stage: str, key: str, subject: str, payload: dict[str, Any], result: dict[str, Any]) -> None:
        with self.lock, self.connect() as db:
            db.execute("""
                INSERT INTO api_cache(stage,request_key,subject,payload_json,status,http_status,response_json,error,attempts,updated_at)
                VALUES(?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(stage,request_key) DO UPDATE SET
                  subject=excluded.subject,payload_json=excluded.payload_json,status=excluded.status,
                  http_status=excluded.http_status,response_json=excluded.response_json,error=excluded.error,
                  attempts=api_cache.attempts+excluded.attempts,updated_at=excluded.updated_at
            """, (stage, key, subject, json.dumps(payload, ensure_ascii=False, sort_keys=True),
                  result["status"], result.get("http_status"), result.get("response_json", ""),
                  result.get("error", ""), result.get("attempts", 1), utc_now()))

    def rows(self, stage: str, only_success: bool = False) -> list[sqlite3.Row]:
        with self.connect() as db:
            db.row_factory = sqlite3.Row
            sql = "SELECT * FROM api_cache WHERE stage=?"
            params: tuple[Any, ...] = (stage,)
            if only_success:
                sql += " AND status='success'"
            return list(db.execute(sql, params))


class RateLimiter:
    def __init__(self, rps: float):
        self.interval = 1.0 / rps if rps > 0 else 0.0
        self.next_at = 0.0
        self.lock = threading.Lock()

    def wait(self) -> None:
        with self.lock:
            now = time.monotonic()
            delay = max(0.0, self.next_at - now)
            self.next_at = max(now, self.next_at) + self.interval
        if delay:
            time.sleep(delay)


def http_call(api_cfg: dict[str, Any], payload: dict[str, Any], retries: int, limiter: RateLimiter) -> dict[str, Any]:
    method = api_cfg.get("method", "POST").upper()
    headers = {str(k): str(v) for k, v in api_cfg.get("headers", {}).items()}
    headers.setdefault("Content-Type", "application/json")
    headers.setdefault("Accept", "application/json")
    timeout = float(api_cfg.get("timeout_seconds", 30))
    context = None
    if api_cfg.get("verify_tls", True) is False:
        context = ssl._create_unverified_context()  # noqa: SLF001 - explicit opt-in in config
    last_error = ""
    last_status = None
    for attempt in range(1, retries + 2):
        limiter.wait()
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(api_cfg["url"], data=body, headers=headers, method=method)
        try:
            with urllib.request.urlopen(request, timeout=timeout, context=context) as response:
                raw = response.read().decode("utf-8-sig", errors="replace")
                parsed = json.loads(raw)
                response_cfg = api_cfg.get("response", {})
                success_path = response_cfg.get("success_path", "")
                if success_path:
                    try:
                        logical_status = clean(path_get(parsed, success_path))
                    except (KeyError, IndexError, ValueError, TypeError):
                        logical_status = ""
                    success_values = {clean(v) for v in response_cfg.get("success_values", ["000000"])}
                    if logical_status not in success_values:
                        return {
                            "status": "failed", "http_status": response.status,
                            "response_json": json.dumps(parsed, ensure_ascii=False),
                            "error": f"API logical status {success_path}={logical_status!r}",
                            "attempts": attempt,
                        }
                return {"status": "success", "http_status": response.status,
                        "response_json": json.dumps(parsed, ensure_ascii=False), "attempts": attempt}
        except urllib.error.HTTPError as exc:
            last_status = exc.code
            raw = exc.read().decode("utf-8", errors="replace")[:4000]
            last_error = f"HTTP {exc.code}: {raw}"
            if exc.code < 500 and exc.code != 429:
                break
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
        if attempt <= retries:
            time.sleep(min(30.0, (2 ** (attempt - 1)) + random.random()))
    return {"status": "failed", "http_status": last_status, "response_json": "",
            "error": last_error, "attempts": min(retries + 1, attempt)}


def run_requests(stage: str, tasks: list[tuple[str, str, dict[str, Any]]], api_cfg: dict[str, Any],
                 cache: Cache, workers: int, rps: float, retries: int, limit: int | None) -> None:
    done = cache.successful(stage)
    pending = [task for task in tasks if task[0] not in done]
    if limit is not None:
        pending = pending[:limit]
    print(f"[{stage}] total={len(tasks)} cached_success={len(done)} pending_this_run={len(pending)}")
    limiter = RateLimiter(rps)
    completed = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(http_call, api_cfg, payload, retries, limiter): (key, subject, payload)
            for key, subject, payload in pending
        }
        for future in as_completed(futures):
            key, subject, payload = futures[future]
            try:
                result = future.result()
            except Exception as exc:  # retain unexpected per-request failures and continue
                result = {"status": "failed", "error": f"{type(exc).__name__}: {exc}", "attempts": 1}
            cache.put(stage, key, subject, payload, result)
            completed += 1
            if completed % 25 == 0 or completed == len(pending):
                print(f"[{stage}] committed {completed}/{len(pending)}")


def build_api1_tasks(candidates: list[dict[str, str]], cfg: dict[str, Any]) -> list[tuple[str, str, dict[str, Any]]]:
    template = cfg.get("payload_template", {
        "bsn_cia": {"bsn": [{"id": 1, "bsn": "{bsn}"}]}
    })
    tasks = []
    for bsn in sorted({r["bsn"] for r in candidates if r.get("bsn")}):
        payload = render(template, {"bsn": bsn, "id": bsn})
        tasks.append((request_key(payload), bsn, payload))
    return tasks


def export_api1(cache: Cache, cfg: dict[str, Any], output: Path) -> list[dict[str, str]]:
    result: list[dict[str, str]] = []
    unparsed: list[dict[str, str]] = []
    for row in cache.rows("api1", only_success=True):
        response = json.loads(row["response_json"])
        parsed = normalise_api1(response, cfg, row["subject"])
        if not parsed:
            unparsed.append({"bsn": row["subject"], "request_key": row["request_key"],
                             "response_json": row["response_json"]})
        for item in parsed:
            payload = {k: item.get(k, "") for k in ["exchange1", "exchange2", "cable_code", "core_start", "core_end"]}
            item["cable_key"] = request_key(payload)
            result.append(item)
    write_csv(output / "bsn_cable_segments.csv", result,
              ["bsn", "exchange1", "exchange2", "cable_code", "core_start", "core_end", "cable_key"])
    write_csv(output / "api1_unparsed_responses.csv", unparsed,
              ["bsn", "request_key", "response_json"])
    return result


def build_api2_tasks(cables: list[dict[str, str]], cfg: dict[str, Any]) -> list[tuple[str, str, dict[str, Any]]]:
    default = {
        "maincable_cia": {
            "exchange1": "{exchange1}", "exchange2": "{exchange2}",
            "cableCode": "{cable_code}", "coreStart": {"$int": "core_start"},
            "coreEnd": {"$int": "core_end"},
        }
    }
    template = cfg.get("payload_template", default)
    unique: dict[str, tuple[str, str, dict[str, Any]]] = {}
    for cable in cables:
        payload = render(template, cable)
        key = request_key(payload)
        unique[key] = (key, cable["cable_key"], payload)
    return sorted(unique.values(), key=lambda item: item[1])


def export_api2(cache: Cache, cfg: dict[str, Any], cables: list[dict[str, str]], output: Path) -> list[dict[str, str]]:
    cable_by_request: dict[str, str] = {}
    for cable in cables:
        payload = render(cfg.get("payload_template", {
            "maincable_cia": {
                "exchange1": "{exchange1}", "exchange2": "{exchange2}",
                "cableCode": "{cable_code}", "coreStart": {"$int": "core_start"},
                "coreEnd": {"$int": "core_end"},
            }
        }), cable)
        cable_by_request[request_key(payload)] = cable["cable_key"]
    topology: list[dict[str, str]] = []
    unparsed: list[dict[str, str]] = []
    for row in cache.rows("api2", only_success=True):
        response = json.loads(row["response_json"])
        cable_key = cable_by_request.get(row["request_key"], row["subject"])
        parsed = normalise_api2(response, cfg, cable_key)
        if not parsed:
            unparsed.append({"cable_key": cable_key, "request_key": row["request_key"],
                             "response_json": row["response_json"]})
        topology.extend(parsed)
    write_csv(output / "cable_splitter_relations.csv", topology,
              ["cable_key", "response_record_ordinal", "splitter_id", "splitter_core_id",
               "splitter_stage", "splitter_port_id", "response_bsn", "response_onu_id"])
    write_csv(output / "api2_unparsed_responses.csv", unparsed,
              ["cable_key", "request_key", "response_json"])
    return topology


def build_final_outputs(output: Path, candidates: list[dict[str, str]], cables: list[dict[str, str]],
                        topology: list[dict[str, str]]) -> dict[str, Any]:
    candidate_by_bsn: dict[str, list[dict[str, str]]] = {}
    for row in candidates:
        candidate_by_bsn.setdefault(row["bsn"], []).append(row)
    cables_by_key: dict[str, list[dict[str, str]]] = {}
    for row in cables:
        cables_by_key.setdefault(row["cable_key"], []).append(row)

    relations: list[dict[str, str]] = []
    seen = set()
    # API relations are authoritative and retain port IDs. CARD_NAME fills BSNs
    # that have not yet been returned by the sampled/full API run.
    for topo in topology:
        for cable in cables_by_key.get(topo["cable_key"], []):
            bsn = topo.get("response_bsn") or cable["bsn"]
            for candidate in candidate_by_bsn.get(bsn, []):
                key = (bsn, candidate["pon_key"], topo["splitter_core_id"])
                if key in seen:
                    continue
                seen.add(key)
                relations.append({
                    "bsn": bsn, "serviceno": candidate["serviceno"], "pon_key": candidate["pon_key"],
                    "card_names_json": candidate["card_names_json"],
                    "niden_raw_values_json": candidate["niden_raw_values_json"],
                    "splitter_id": topo["splitter_id"], "splitter_core_id": topo["splitter_core_id"],
                    "splitter_stage": topo["splitter_stage"],
                    "splitter_port_id": topo.get("splitter_port_id", ""),
                    "response_onu_id": topo["response_onu_id"],
                    "exchange1": cable["exchange1"], "exchange2": cable["exchange2"],
                    "cable_code": cable["cable_code"], "core_start": cable["core_start"],
                    "core_end": cable["core_end"], "cable_key": topo["cable_key"],
                    "relation_source": "cable_api_chain",
                })
    for candidate in candidates:
        for splitter in json_list(candidate.get("uim_card_splitter_ids_json", "[]")):
            core = re.sub(r"(?:SS|LL)$", "", splitter)
            match = re.search(r"S([123])(?:SS|LL)?$", splitter)
            key = (candidate["bsn"], candidate["pon_key"], core)
            if key in seen:
                continue
            seen.add(key)
            relations.append({
                "bsn": candidate["bsn"], "serviceno": candidate["serviceno"],
                "pon_key": candidate["pon_key"], "card_names_json": candidate["card_names_json"],
                "niden_raw_values_json": candidate["niden_raw_values_json"],
                "splitter_id": splitter, "splitter_core_id": core,
                "splitter_stage": f"S{match.group(1)}" if match else "", "splitter_port_id": "",
                "response_onu_id": "", "exchange1": "", "exchange2": "", "cable_code": "",
                "core_start": "", "core_end": "", "cable_key": "",
                "relation_source": "uim_card_name_exact",
            })
    write_csv(output / "onu_splitter_relations.csv", relations)

    # One row per ONU/BSN is easier to consume than the long relation table.
    wide_rows: list[dict[str, str]] = []
    relation_groups: dict[tuple[str, str], list[dict[str, str]]] = {}
    for relation in relations:
        relation_groups.setdefault((relation["bsn"], relation["pon_key"]), []).append(relation)
    for (bsn, pkey), group in sorted(relation_groups.items()):
        def stage_values(stage: str, field: str) -> list[str]:
            return sorted({r.get(field, "") for r in group if r.get("splitter_stage") == stage and r.get(field, "")})
        s2_ids, s3_ids = stage_values("S2", "splitter_id"), stage_values("S3", "splitter_id")
        wide_rows.append({
            "bsn": bsn, "serviceno": group[0]["serviceno"], "pon_key": pkey,
            "s2_splitter_ids_json": json.dumps(s2_ids, ensure_ascii=False),
            "s2_port_ids_json": json.dumps(stage_values("S2", "splitter_port_id"), ensure_ascii=False),
            "s3_splitter_ids_json": json.dumps(s3_ids, ensure_ascii=False),
            "s3_port_ids_json": json.dumps(stage_values("S3", "splitter_port_id"), ensure_ascii=False),
            "topology_status": "S2+S3" if s2_ids and s3_ids else "S2_only" if s2_ids else "S3_only" if s3_ids else "none",
            "relation_sources_json": json.dumps(sorted({r["relation_source"] for r in group}), ensure_ascii=False),
            "cable_keys_json": json.dumps(sorted({r["cable_key"] for r in group if r.get("cable_key")}), ensure_ascii=False),
            "card_names_json": group[0]["card_names_json"],
            "niden_raw_values_json": group[0]["niden_raw_values_json"],
        })
    write_csv(output / "onu_s2_s3_topology.csv", wide_rows)

    relation_index: dict[tuple[str, str], list[dict[str, str]]] = {}
    for relation in relations:
        relation_index.setdefault((relation["pon_key"], relation["splitter_core_id"]), []).append(relation)
    targets = list(read_csv_rows(output / "january_om_splitter_pon_targets.csv"))
    matches: list[dict[str, str]] = []
    unmatched: list[dict[str, str]] = []
    for target in targets:
        key = (target["pon_key"], canonical_splitter(target["splitter_core_id"]))
        found = relation_index.get(key, [])
        if not found:
            unmatched.append(target)
        for relation in found:
            matches.append({**target, **relation, "match_rule": "pon_key+splitter_core_id"})
    write_csv(output / "january_om_onu_matches.csv", matches)
    write_csv(output / "unmatched_om_splitter_targets.csv", unmatched,
              list(targets[0]) if targets else [])
    summary = {
        "generated_at": utc_now(), "candidate_bsns": len({r["bsn"] for r in candidates}),
        "bsns_with_cable": len({r["bsn"] for r in cables}), "unique_cable_queries": len({r["cable_key"] for r in cables}),
        "normalised_cable_splitter_rows": len(topology), "onu_splitter_relation_rows": len(relations),
        "onu_topology_rows": len(wide_rows),
        "onu_rows_with_s2_and_s3": sum(r["topology_status"] == "S2+S3" for r in wide_rows),
        "matched_event_splitter_onu_rows": len(matches), "unmatched_event_splitter_targets": len(unmatched),
    }
    (output / "run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def command_run(args: argparse.Namespace) -> None:
    output = Path(args.work_dir)
    config = load_config(Path(args.config))
    candidates = list(read_csv_rows(output / "january_candidate_onus.csv"))
    api_candidate_path = output / "api_candidate_onus.csv"
    api_candidates = (
        list(read_csv_rows(api_candidate_path))
        if args.use_card_name_shortcut and api_candidate_path.exists() else candidates
    )
    cache = Cache(Path(args.cache or output / "api_cache.sqlite3"))

    api1 = config["api1"]
    tasks1 = build_api1_tasks(api_candidates, api1)
    run_requests("api1", tasks1, api1, cache, args.workers, args.rps, args.retries, args.limit)
    cables = export_api1(cache, api1, output)

    if args.stop_after_api1:
        print(f"Stopped after API1; parsed cable rows={len(cables)}")
        return

    if args.limit is not None:
        print("Limited/API probe run: API2 and final matching use only currently cached API1 successes.")
    api2 = config["api2"]
    tasks2 = build_api2_tasks(cables, api2)
    run_requests("api2", tasks2, api2, cache, args.workers, args.rps, args.retries, args.limit)
    topology = export_api2(cache, api2, cables, output)
    summary = build_final_outputs(output, candidates, cables, topology)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def command_inspect(args: argparse.Namespace) -> None:
    cache = Cache(Path(args.cache))
    rows = cache.rows(args.stage, only_success=True)[:args.samples]
    report = []
    for row in rows:
        response = json.loads(row["response_json"])
        report.append({
            "stage": args.stage, "subject": row["subject"], "request_key": row["request_key"],
            "leaf_paths": [{"path": p, "value": clean(v)[:200]} for p, _, v in flatten_leaves(response)],
            "response": response,
        })
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
        print(args.output)
    else:
        print(text)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare", help="Create January candidate BSNs without calling APIs")
    prep.add_argument("--uim", required=True)
    prep.add_argument("--labels", required=True)
    prep.add_argument("--events", required=True)
    prep.add_argument("--output", required=True)
    prep.set_defaults(func=prepare)

    run = sub.add_parser("run", help="Run/resume both APIs and build ONU-to-splitter matches")
    run.add_argument("--config", required=True)
    run.add_argument("--work-dir", required=True)
    run.add_argument("--cache", default="")
    run.add_argument("--workers", type=int, default=4)
    run.add_argument("--rps", type=float, default=4.0, help="Combined request starts per second, per stage")
    run.add_argument("--retries", type=int, default=3)
    run.add_argument("--limit", type=int, help="Probe with at most N pending calls in each stage")
    run.add_argument("--stop-after-api1", action="store_true",
                     help="Collect/export API1 only, useful while learning the response schema")
    run.add_argument("--use-card-name-shortcut", action="store_true",
                     help="Skip API calls for PONs whose January targets all match UIM CARD_NAME")
    run.set_defaults(func=command_run)

    inspect = sub.add_parser("inspect", help="Export raw cached responses and JSON leaf paths")
    inspect.add_argument("--cache", required=True)
    inspect.add_argument("--stage", choices=["api1", "api2"], required=True)
    inspect.add_argument("--samples", type=int, default=3)
    inspect.add_argument("--output")
    inspect.set_defaults(func=command_inspect)
    return p


def main() -> None:
    args = parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
