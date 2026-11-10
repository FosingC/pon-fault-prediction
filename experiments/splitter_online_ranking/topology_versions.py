from __future__ import annotations

import csv
import gzip
import hashlib
import json
import re
import shutil
import sqlite3
import sys
import threading
import time
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

from common import (TOPOLOGY_VERSION, atomic_json, canonical_hash, dirs, now_local,
                    parse_time, read_csv, require, sha256_file, time_text, write_csv)


def _canonical(value):
    return re.sub(r"[^A-Z0-9]", "", str(value or "").upper())


def _topology_code_sha256():
    vendor = Path(__file__).parent / "vendor" / "topology"
    components = [Path(__file__), vendor / "topology_collect.py", vendor / "legacy_mapper.py",
                  vendor / "splitter_parser.py"]
    return canonical_hash({p.name: sha256_file(p) for p in components})


class PersistentRateLimiter:
    """One aggregate API start per interval, persisted across resumed rounds/process restarts."""
    def __init__(self, db_path, namespace, rps):
        require(rps > 0, "global_rps must be positive")
        self.db_path = Path(db_path)
        self.namespace = str(namespace)
        self.interval = 1.0 / float(rps)
        self.lock = threading.Lock()

    def wait(self):
        with self.lock:
            while True:
                now = time.time()
                with sqlite3.connect(self.db_path, timeout=30) as db:
                    row = db.execute("SELECT next_allowed_epoch FROM api_rate_limit_state WHERE namespace=?",
                                     (self.namespace,)).fetchone()
                    next_allowed = float(row[0]) if row else 0.0
                    delay = max(0.0, next_allowed - now)
                    if delay <= 0:
                        db.execute("INSERT INTO api_rate_limit_state(namespace,next_allowed_epoch) VALUES(?,?) "
                                   "ON CONFLICT(namespace) DO UPDATE SET next_allowed_epoch=excluded.next_allowed_epoch",
                                   (self.namespace, now + self.interval))
                        return
                time.sleep(delay)


def _splitter_values(value):
    if not value:
        return []
    try:
        raw = json.loads(value)
        values = raw if isinstance(raw, list) else [raw]
    except (TypeError, ValueError):
        values = re.split(r"[,;|/\n]+", str(value))
    out = set()
    for item in values:
        value = _canonical(item)
        value = re.sub(r"(?:SS|LL)$", "", value)
        if re.fullmatch(r"[A-Z0-9]{4,}S[23]", value):
            out.add(value)
    return sorted(out)


def _pon_key(olt, slot, port):
    try:
        normalized_olt = re.sub(r"[^A-Z0-9]", "", str(olt or "").upper())
        slot, port = int(str(slot).strip()), int(str(port).strip())
        if not normalized_olt or slot < 0 or port < 0:
            return ""
        return f"{normalized_olt}|{slot}|{port}"
    except (TypeError, ValueError):
        return ""


def _raw_address(pon, ont):
    return f"{pon}|{int(ont)}"


def resolve_uim_path(path):
    """Resolve one dated UIM snapshot from a file path or a daily snapshot directory."""
    path = Path(path)
    if path.is_dir():
        dated = []
        for candidate in path.glob("uim_????????.csv.gz"):
            match = re.fullmatch(r"uim_(\d{8})\.csv\.gz", candidate.name, flags=re.IGNORECASE)
            if not match or not candidate.is_file():
                continue
            try:
                snapshot_date = datetime.strptime(match.group(1), "%Y%m%d").date()
            except ValueError:
                continue
            dated.append((snapshot_date, candidate))
        require(dated, "No dated UIM files matching uim_YYYYMMDD.csv.gz in: " + str(path))
        return max(dated, key=lambda item: item[0])[1]
    require(path.is_file(), "UIM path is neither an existing file nor a directory: " + str(path))
    return path


def parse_uim(path):
    """Canonicalize the whole UIM and quarantine global BSN/address conflicts."""
    path = Path(path)
    unique = {}
    invalid = []
    if path.suffix.lower() == ".gz":
        source = gzip.open(path, "rt", encoding="utf-8-sig", newline="")
    else:
        source = path.open("r", encoding="utf-8-sig", newline="")
    with source as f:
        for line_no, row in enumerate(csv.DictReader(f), 2):
            bsn = str(row.get("SERVICENO") or "").strip()
            niden = str(row.get("NIDEN") or "").strip()
            pon = _pon_key(row.get("OLT_ID"), row.get("OLT_SLOT"), row.get("OLT_PORT"))
            if not bsn or not pon or not re.fullmatch(r"\d{12}", niden):
                invalid.append({"line": line_no, "bsn": bsn, "pon_key": pon, "niden": niden,
                                "reason": "missing_bsn_pon_or_exact_12_digit_niden"})
                continue
            ont = str(int(niden[-3:]))
            item = {"bsn": bsn, "serviceno": bsn, "pon_key": pon, "onu_id": niden,
                    "ont": ont, "raw_address": _raw_address(pon, ont),
                    "uim_card_name": str(row.get("CARD_NAME") or "").strip()}
            unique[(bsn, pon, niden)] = item
    rows = list(unique.values())
    bsn_counts = Counter(r["bsn"] for r in rows)
    address_identities = defaultdict(set)
    for row in rows:
        address_identities[(row["pon_key"], row["ont"])].add((row["bsn"], row["onu_id"]))
    conflicts = []
    for row in rows:
        if bsn_counts[row["bsn"]] > 1:
            conflicts.append({**row, "reason": "bsn_maps_to_multiple_uim_identities"})
        elif len(address_identities[row["pon_key"], row["ont"]]) > 1:
            conflicts.append({**row, "reason": "pon_ont_maps_to_multiple_uim_identities"})
    conflicted_bsns = {r["bsn"] for r in conflicts}
    conflicted_addresses = {(r["pon_key"], r["ont"]) for r in conflicts}
    eligible = [r for r in rows if r["bsn"] not in conflicted_bsns and
                (r["pon_key"], r["ont"]) not in conflicted_addresses]
    eligible.sort(key=lambda r: (r["pon_key"], int(r["ont"]), r["bsn"]))
    return eligible, invalid, conflicts, {"uim_rows_unique": len(rows), "eligible_onus": len(eligible),
                                           "invalid_rows": len(invalid), "conflict_rows": len(conflicts),
                                           "pon_count": len({r["pon_key"] for r in eligible})}


def _load_active(cfg):
    root = Path(cfg["state_dir"]) / "topology"
    pointer = root / "active.json"
    if not pointer.exists():
        return None, None
    active = json.loads(pointer.read_text(encoding="utf-8"))
    folder = root / "versions" / active["version_id"]
    universe = list(read_csv(folder / "universe.csv"))
    return active, universe


def _save_version(cfg, version_id, source, universe, relations, invalid, conflicts,
                  uim_sha, activated_at=None, extra=None, activate=True, relation_review=None,
                  candidate_override=None):
    root = Path(cfg["state_dir"]) / "topology"
    folder = root / "versions" / version_id
    require(not folder.exists(), f"Topology version already exists: {version_id}")
    folder.mkdir(parents=True, exist_ok=False)
    activated_at = activated_at or time_text(now_local(cfg["timezone"]))
    active, old_universe = _load_active(cfg)
    old_by_address = {r["raw_address"]: r for r in (old_universe or [])}
    old_by_bsn = {r["bsn"]: r for r in (old_universe or [])}
    db_path = Path(cfg["state_dir"]) / "online_state.sqlite3"
    version_rows = []
    identity_resets = []
    with sqlite3.connect(db_path) as db:
        for row in universe:
            before = old_by_address.get(row["raw_address"])
            same = before is not None and before["bsn"] == row["bsn"] and before["onu_id"] == row["onu_id"]
            if same:
                identity_id = int(before["raw_identity_id"])
                identity_start = before.get("identity_start_time", "")
                reset = False
            else:
                created_version = version_id
                cur = db.execute("INSERT INTO raw_identities(raw_address,bsn,onu_id,created_version) VALUES(?,?,?,?)",
                                 (row["raw_address"], row["bsn"], row["onu_id"], created_version))
                identity_id = int(cur.lastrowid)
                identity_start = "" if source.startswith("bootstrap_") else activated_at
                reset = before is not None or row["bsn"] in old_by_bsn
                if reset:
                    identity_resets.append({"raw_address": row["raw_address"], "bsn": row["bsn"],
                                            "previous_raw_address": before.get("raw_address", "") if before else
                                            old_by_bsn[row["bsn"]].get("raw_address", ""),
                                            "previous_bsn": before.get("bsn", "") if before else row["bsn"],
                                            "reason": "identity_rebound_or_address_reused",
                                            "history_reset": True})
            version_rows.append({**row, "raw_identity_id": str(identity_id),
                                 "identity_start_time": identity_start,
                                 "history_reset": int(reset)})
    objects = candidate_override if candidate_override is not None else _candidate_objects(version_rows, relations)
    old_members = {}
    if old_universe:
        old_rel = defaultdict(lambda: {"S2": set(), "S3": set()})
        for row in old_universe:
            for stage in ("S2", "S3"):
                for split in _splitter_values(row.get(stage.lower() + "_splitter_ids_json", "[]")):
                    old_rel[row["raw_address"]][stage].add(split)
        old_members = _object_members(old_universe, old_rel)
    new_members = _object_members(version_rows, _relation_map(version_rows))
    changes = []
    for obj in sorted(set(old_members) | set(new_members)):
        before, after = old_members.get(obj, set()), new_members.get(obj, set())
        if before != after:
            changes.append({"object_id": obj, "change_type": "added" if not before else "removed" if not after else "membership_changed",
                            "before_members": json.dumps(sorted(before)), "after_members": json.dumps(sorted(after)),
                            "history_transition_until": time_text(parse_time(activated_at, cfg["timezone"]) + timedelta(hours=24))})
    changed_objects = {r["object_id"] for r in changes}
    transition_until = time_text(parse_time(activated_at, cfg["timezone"]) + timedelta(hours=24))
    for obj in objects:
        if obj["object_id"] in changed_objects:
            obj["topology_transition_until"] = transition_until
    write_csv(folder / "universe.csv", version_rows)
    write_csv(folder / "relations.csv", relations)
    write_csv(folder / "candidates.csv", objects)
    write_csv(folder / "identity_resets.csv", identity_resets,
              ["raw_address", "bsn", "previous_raw_address", "previous_bsn", "reason", "history_reset"])
    write_csv(folder / "topology_changes.csv", changes,
              ["object_id", "change_type", "before_members", "after_members", "history_transition_until"])
    write_csv(folder / "uim_review.csv", invalid + conflicts,
              ["line", "bsn", "pon_key", "ont", "onu_id", "niden", "raw_address", "reason"])
    write_csv(folder / "relation_review.csv", relation_review or [])
    write_csv(folder / "unmapped_onus_review.csv",
              [r for r in version_rows if not r.get("s2_splitter_ids_json") and not r.get("s3_splitter_ids_json")])
    manifest = {"schema": TOPOLOGY_VERSION, "version_id": version_id, "source": source,
                "created_at": time_text(now_local(cfg["timezone"])), "activated_at": activated_at,
                "uim_sha256": uim_sha, "eligible_uim_onus": len(version_rows),
                "pon_count": len({r["pon_key"] for r in version_rows}),
                "relation_rows": len(relations), "candidate_objects": len(objects),
                "candidate_by_stage": {s: sum(o["stage"] == s for o in objects) for s in ("S2", "S3")},
                "unresolved_uim_rows": sum(not r.get("s2_splitter_ids_json") and not r.get("s3_splitter_ids_json")
                                            for r in version_rows),
                "identity_reset_rows": len(identity_resets), "membership_change_rows": len(changes),
                "uim_invalid_rows": len(invalid), "uim_conflict_rows": len(conflicts), **(extra or {})}
    for path in sorted(folder.iterdir()):
        if path.is_file():
            manifest.setdefault("file_sha256", {})[path.name] = sha256_file(path)
    atomic_json(folder / "manifest.json", manifest)
    if activate:
        atomic_json(root / "active.json", {"version_id": version_id, "activated_at": activated_at,
                                            "manifest_sha256": sha256_file(folder / "manifest.json"),
                                            "source": source})
    return manifest


def _relation_map(universe):
    result = defaultdict(lambda: {"S2": set(), "S3": set()})
    for row in universe:
        for stage in ("S2", "S3"):
            result[row["raw_address"]][stage].update(_splitter_values(row.get(stage.lower() + "_splitter_ids_json", "[]")))
    return result


def _object_members(universe, by_address):
    result = defaultdict(set)
    for row in universe:
        for stage in ("S2", "S3"):
            for splitter in by_address[row["raw_address"]][stage]:
                result["::".join((row["pon_key"], stage, splitter))].add(row["raw_address"])
    return result


def _candidate_objects(universe, relations):
    by_address = _relation_map(universe)
    positions = {r["raw_address"]: i for i, r in enumerate(universe)}
    by_pon = defaultdict(set)
    groups = defaultdict(set)
    for i, row in enumerate(universe):
        by_pon[row["pon_key"]].add(i)
        for stage in ("S2", "S3"):
            for splitter in by_address[row["raw_address"]][stage]:
                groups[row["pon_key"], stage, splitter].add(i)
    objects = []
    for (pon, stage, splitter), affected in sorted(groups.items()):
        controls = by_pon[pon] - affected
        basis = "same_pon_other_onus"
        if stage == "S3":
            parents = set().union(*(by_address[universe[i]["raw_address"]]["S2"] for i in affected))
            if len(parents) == 1:
                siblings = groups.get((pon, "S2", next(iter(parents))), set()) - affected
                if len(siblings) >= 2:
                    controls, basis = siblings, "same_s2_sibling_s3"
        objects.append({"pon_key": pon, "stage": stage, "splitter_core_id": splitter,
                        "object_id": "::".join((pon, stage, splitter)), "control_basis": basis,
                        "affected": json.dumps(sorted(affected)), "controls": json.dumps(sorted(controls)),
                        "affected_onus": len(affected), "control_onus": len(controls),
                        "topology_transition_until": ""})
    return objects


def bootstrap_from_model_package(cfg, package):
    """Use only the model archive's frozen keys and groups until a full API refresh."""
    import numpy as np
    uim_path = resolve_uim_path(cfg["uim_path"])
    uim, invalid, conflicts, uim_stats = parse_uim(uim_path)
    lookup = {(r["pon_key"], str(int(r["ont"]))): r for r in uim}
    frozen_keys = [(str(k[0]), str(int(k[1]))) for k in package["keys"]]
    require(len(frozen_keys) == len(set(frozen_keys)), "Model package contains duplicate frozen ONU keys")
    universe, frozen_to_current, missing_keys = [], {}, []
    for frozen_idx, key in enumerate(frozen_keys):
        row = lookup.get(key)
        if row is None:
            missing_keys.append({"frozen_index": frozen_idx, "pon_key": key[0], "ont": key[1],
                                 "reason": "frozen_model_key_not_found_in_current_uim"})
            continue
        frozen_to_current[frozen_idx] = len(universe)
        universe.append({**row, "s2_splitter_ids_json": "[]", "s3_splitter_ids_json": "[]",
                         "topology_status": "model_package_frozen_topology"})
    require(universe, "No frozen model topology ONU key matches the configured UIM")
    by_current_index = {i: r for i, r in enumerate(universe)}
    memberships = defaultdict(lambda: {"S2": set(), "S3": set()})
    frozen_candidates = package["candidates"]
    package_candidate_ids = set()
    for candidate in frozen_candidates:
        object_id = str(candidate["object_id"])
        require(object_id not in package_candidate_ids, "Duplicate candidate in frozen model topology: " + object_id)
        package_candidate_ids.add(object_id)
        stage = str(candidate["stage"])
        require(stage in ("S2", "S3"), "Invalid stage in frozen model candidate: " + object_id)
        splitter = _canonical(candidate["splitter_core_id"])
        require(splitter.endswith(stage), "Invalid splitter/stage in frozen model candidate: " + object_id)
        all_indices = np.asarray(candidate["affected"], dtype=int).tolist() + \
                      np.asarray(candidate["controls"], dtype=int).tolist()
        require(all(0 <= i < len(frozen_keys) for i in all_indices),
                "Candidate index outside frozen model keys: " + object_id)
    candidate_override, rejected_candidates = [], []
    relations = []
    for candidate in frozen_candidates:
        affected_source = np.asarray(candidate["affected"], dtype=int).tolist()
        controls_source = np.asarray(candidate["controls"], dtype=int).tolist()
        if any(i not in frozen_to_current for i in affected_source + controls_source):
            rejected_candidates.append({"object_id": str(candidate["object_id"]),
                                        "reason": "one_or_more_frozen_members_missing_from_current_uim"})
            continue
        affected = [frozen_to_current[i] for i in affected_source]
        controls = [frozen_to_current[i] for i in controls_source]
        row = {"pon_key": str(candidate["pon_key"]), "stage": str(candidate["stage"]),
               "splitter_core_id": _canonical(candidate["splitter_core_id"]),
               "object_id": str(candidate["object_id"]),
               "control_basis": str(candidate["control_basis"]),
               "affected": json.dumps(affected), "controls": json.dumps(controls),
               "affected_onus": len(affected), "control_onus": len(controls),
               "topology_transition_until": ""}
        candidate_override.append(row)
        for frozen_idx in affected_source:
            onu = universe[frozen_to_current[frozen_idx]]
            memberships[frozen_to_current[frozen_idx]][row["stage"]].add(row["splitter_core_id"])
            relations.append({"bsn": onu["bsn"], "pon_key": onu["pon_key"], "onu_id": onu["onu_id"],
                              "ont": onu["ont"], "splitter_stage": row["stage"],
                              "splitter_core_id": row["splitter_core_id"],
                              "relation_source": "frozen_model_package_topology"})
    for current_idx, row in by_current_index.items():
        row["s2_splitter_ids_json"] = json.dumps(sorted(memberships[current_idx]["S2"]))
        row["s3_splitter_ids_json"] = json.dumps(sorted(memberships[current_idx]["S3"]))
    version_id = "bootstrap-model-" + now_local(cfg["timezone"]).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:8]
    review = missing_keys + rejected_candidates
    manifest = _save_version(cfg, version_id, "bootstrap_model_package_topology", universe, relations,
        invalid, conflicts, sha256_file(uim_path),
        extra={"bootstrap_mapping_completeness": "frozen_model_package_scope_only",
               "uim_source_filename": uim_path.name,
               "model_archive_sha256": sha256_file(cfg["model_package"]),
               "model_weight_sha256": package["manifest"].get("model_sha256", ""),
               "frozen_model_key_count": len(frozen_keys), "matched_model_key_count": len(universe),
               "missing_model_key_count": len(missing_keys), "frozen_candidate_count": len(frozen_candidates),
               "usable_bootstrap_candidate_count": len(candidate_override),
               "quarantined_bootstrap_candidate_count": len(rejected_candidates),
               "uim_stats": uim_stats,
               "scope_note": "Only frozen model topology is active until a complete all-UIM API refresh."},
        relation_review=review, candidate_override=candidate_override)
    return manifest


def _load_collector(cfg):
    vendor = Path(__file__).parent / "vendor" / "topology"
    sys.path.insert(0, str(vendor))
    import topology_collect
    return topology_collect


def _import_old_observations(source_db, destination_store, namespace):
    source_db = Path(source_db)
    if not source_db.exists():
        return {"imported": 0, "reason": "source_database_missing"}
    with sqlite3.connect(f"file:{source_db}?mode=ro", uri=True) as src:
        tables = {r[0] for r in src.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "observations" not in tables:
            return {"imported": 0, "reason": "no_observations_table"}
        cols = [r[1] for r in src.execute("PRAGMA table_info(observations)")]
        if not {"namespace", "stage", "request_key", "status", "response_json"} <= set(cols):
            return {"imported": 0, "reason": "incompatible_observations_schema"}
        records = src.execute("SELECT * FROM observations WHERE namespace=?", (namespace,)).fetchall()
    with destination_store.connect() as dest:
        dest_cols = [r[1] for r in dest.execute("PRAGMA table_info(observations)")]
        inserted = 0
        for record in records:
            row = dict(zip(cols, record))
            row["import_id"] = row.get("import_id") or "legacy-import:" + canonical_hash(
                {"source": str(source_db), "row_id": row.get("id"), "request_key": row.get("request_key")})
            data = {key: row.get(key) for key in dest_cols if key in row}
            names = list(data)
            marks = ",".join("?" for _ in names)
            cur = dest.execute(f"INSERT OR IGNORE INTO observations({','.join(names)}) VALUES({marks})",
                               [data[n] for n in names])
            inserted += cur.rowcount
    return {"imported": inserted, "source_namespace": namespace}


def _freeze_round_inputs(cfg, collector, round_dir):
    round_dir.mkdir(parents=True, exist_ok=True)
    source_uim = resolve_uim_path(cfg["uim_path"])
    frozen_name = "uim_snapshot.csv.gz" if source_uim.name.lower().endswith(".csv.gz") else "uim_snapshot.csv"
    frozen_uim = round_dir / frozen_name
    if not frozen_uim.exists():
        before = source_uim.stat()
        source_sha = sha256_file(source_uim)
        shutil.copy2(source_uim, frozen_uim)
        try:
            frozen_uim.chmod(0o600)
        except OSError:
            pass
        after = source_uim.stat()
        require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns) and
                source_sha == sha256_file(frozen_uim), "UIM changed while it was being frozen")
    universe, invalid, conflicts, stats = parse_uim(frozen_uim)
    write_csv(round_dir / "candidate_onus.csv", universe,
              ["bsn", "serviceno", "pon_key", "onu_id", "ont", "raw_address", "uim_card_name"])
    write_csv(round_dir / "uim_review.csv", invalid + conflicts)
    write_csv(round_dir / "uim_invalid.csv", invalid)
    write_csv(round_dir / "uim_conflicts.csv", conflicts)
    return universe, invalid, conflicts, stats, sha256_file(frozen_uim), source_uim.name, frozen_name


def _pack_pon_batches(universe, max_pons):
    grouped = defaultdict(list)
    for row in universe:
        grouped[row["pon_key"]].append(row)
    result, current, current_pons = [], [], 0
    for pon in sorted(grouped):
        if current and current_pons >= max_pons:
            result.append(current)
            current, current_pons = [], 0
        current.extend(grouped[pon])
        current_pons += 1
    if current:
        result.append(current)
    return result


def _prepare_batch(work, candidates, round_dir, batch_no):
    work.mkdir(parents=True, exist_ok=True)
    fields = ["bsn", "serviceno", "pon_key", "onu_id", "ont", "uim_card_name"]
    rows = [{k: r.get(k, "") for k in fields} for r in candidates]
    write_csv(work / "candidate_onus.csv", rows, fields)
    write_csv(work / "stage_targets.csv", [], ["event_id", "detected_time", "stage", "pon_key", "splitter_core_id"])
    write_csv(work / "om_event_ledger.csv", [], ["event_id", "detected_time"])
    write_csv(work / "monthly_label_coverage.csv", [], ["month", "all_om_events"])
    write_csv(work / "uim_review.csv", [], ["bsn", "pon_key", "niden", "reason"])
    (work / "preparation.json").write_text(json.dumps({"scope": "all_valid_uim", "batch": batch_no,
                                                        "round_dir": str(round_dir)}, indent=2), encoding="utf-8")


def start_or_resume_refresh(cfg, force=False):
    import time
    from common import dirs, init_state_db, process_lock

    state_db = init_state_db(Path(cfg["state_dir"]) / "online_state.sqlite3")
    with process_lock(Path(cfg["state_dir"]) / "topology_refresh.lock"):
        collector = _load_collector(cfg)
        api_cfg = collector.load_config(cfg["api_config"])
        workers = int(cfg["topology"].get("workers", 2))
        global_rps = float(cfg["topology"].get("global_rps", 1.0))
        batch_pons = int(cfg["topology"].get("batch_pons", 50))
        require(1 <= workers <= 2, "Topology workers must be 1 or 2")
        require(global_rps > 0, "global_rps must be positive")
        require(batch_pons > 0, "batch_pons must be positive")
        namespace_name = cfg.get("api_namespace", "pon-production")
        ns = collector.namespace(api_cfg, namespace_name)
        api_cfg_hash = canonical_hash(api_cfg)
        parser_code_sha256 = _topology_code_sha256()
        with sqlite3.connect(state_db) as db:
            active_round = db.execute("SELECT round_id,round_dir,summary_json FROM topology_rounds WHERE status='in_progress' ORDER BY started_at LIMIT 1").fetchone()
        if active_round:
            round_id, round_path, summary_json = active_round
            round_dir = Path(round_path)
            summary = json.loads(summary_json)
            require(summary.get("api_config_sha256") == api_cfg_hash,
                    "API configuration changed while a topology round is in progress; preserve it and use a new round")
            require(summary.get("topology_parser_version") == TOPOLOGY_VERSION and
                    summary.get("topology_code_sha256") == parser_code_sha256,
                    "Topology parser/code changed while a round is in progress; preserve this round and audit it")
            snapshot_name = summary.get("uim_snapshot_filename")
            if not snapshot_name:
                snapshot_name = ("uim_snapshot.csv.gz" if (round_dir / "uim_snapshot.csv.gz").is_file()
                                 else "uim_snapshot.csv")
            require(summary.get("uim_sha256") == sha256_file(round_dir / snapshot_name),
                    "Frozen UIM changed inside active topology round")
        else:
            dirs(cfg)
            round_id = now_local(cfg["timezone"]).strftime("%Y%m%dT%H%M%S") + "_" + uuid.uuid4().hex[:8]
            round_dir = Path(cfg["state_dir"]) / "topology" / "rounds" / round_id
            round_dir.mkdir(parents=True, exist_ok=False)
            universe, invalid, conflicts, stats, uim_sha, uim_source_filename, uim_snapshot_filename = \
                _freeze_round_inputs(cfg, collector, round_dir)
            summary = {"round_id": round_id, "started_at": time_text(now_local(cfg["timezone"])),
                       "status": "in_progress", "uim_sha256": uim_sha,
                       "uim_source_filename": uim_source_filename,
                       "uim_snapshot_filename": uim_snapshot_filename,
                       "api_config_sha256": api_cfg_hash, "api_namespace": ns,
                       "topology_parser_version": TOPOLOGY_VERSION,
                       "topology_code_sha256": parser_code_sha256,
                       "uim_stats": stats, "batch_count": None, "completed_batches": [],
                       "failed_batches": [], "topology_refresh_interval_hours":
                       cfg["topology"].get("refresh_interval_hours", 96),
                       "request_workers": cfg["topology"].get("workers", 2),
                       "aggregate_rps": cfg["topology"].get("global_rps", 1.0)}
            with sqlite3.connect(state_db) as db:
                db.execute("INSERT INTO topology_rounds VALUES(?,?,?,?,?,?,?)",
                           (round_id, summary["started_at"], uim_sha, api_cfg_hash, "in_progress",
                            str(round_dir), json.dumps(summary, ensure_ascii=False)))
            _import_old_observations(cfg["bootstrap_topology_db"],
                collector.Store(Path(cfg["state_dir"]) / "topology_store" / "topology_history.sqlite3", ns), ns)
        universe = list(read_csv(round_dir / "candidate_onus.csv"))
        batches = _pack_pon_batches(universe, batch_pons)
        summary["batch_count"] = len(batches)
        summary["eligible_uim_onus"] = len(universe)
        summary["pon_count"] = len({r["pon_key"] for r in universe})
        api_rps = global_rps
        summary["minimum_api1_request_hours_at_configured_rate"] = round(summary["pon_count"] / api_rps / 3600, 2)
        summary["worst_case_two_requests_per_onu_hours_at_configured_rate"] = round(
            2 * len(universe) / api_rps / 3600, 2)
        summary["failed_batches"] = []
        failed_batch_ids = []
        store = collector.Store(Path(cfg["state_dir"]) / "topology_store" / "topology_history.sqlite3", ns)
        rate_limiter = PersistentRateLimiter(state_db, "topology_api:" + ns, global_rps)
        completed = set()
        for i, batch in enumerate(batches, 1):
            batch_id = f"batch_{i:06d}"
            batch_dir = round_dir / "batches" / batch_id
            if (batch_dir / "complete.json").exists():
                completed.add(batch_id)
                continue
            work = round_dir / "work" / batch_id
            _prepare_batch(work, batch, round_dir, batch_id)
            out_root = Path(cfg["state_dir"]) / "topology_store"
            before = {p.name for p in (out_root / "snapshots").glob("*") if p.is_dir()} if (out_root / "snapshots").exists() else set()
            args = SimpleNamespace(work_dir=str(work), store_dir=str(out_root), workers=workers,
                rps=global_rps, retries=int(cfg["topology"].get("retries", 3)),
                ttl_days=0.0, empty_ttl_days=0.0, limit=None, reverse_expand=True, reverse_rounds=None,
                shared_limiter=rate_limiter)
            started = time.monotonic()
            code = None
            error = ""
            try:
                code = collector.run(args, api_cfg, store)
            except BaseException as exc:
                error = f"{type(exc).__name__}: {exc}"
            after = sorted(p for p in (out_root / "snapshots").glob("*") if p.is_dir() and p.name not in before)
            selected_snapshot = after[-1] if after else None
            batch_dir.mkdir(parents=True, exist_ok=True)
            batch_summary = {"batch_id": batch_id, "candidate_onus": len(batch),
                             "pon_count": len({r["pon_key"] for r in batch}), "return_code": code,
                             "elapsed_seconds": round(time.monotonic() - started, 3), "error": error}
            if selected_snapshot:
                manifest_path = selected_snapshot / "snapshot_manifest.json"
                if manifest_path.exists():
                    batch_summary["collector_manifest"] = json.loads(manifest_path.read_text(encoding="utf-8"))
                for name in ("onu_topology_exact_api_primary.csv", "onu_splitter_relations.csv",
                             "request_audit.csv", "ambiguous_api2_relations.csv",
                             "invalid_api2_identifiers_review.csv", "unmapped_onus_review.csv"):
                    src = selected_snapshot / name
                    if src.exists():
                        shutil.copy2(src, batch_dir / name)
                wide_path = batch_dir / "onu_topology_exact_api_primary.csv"
                expected_bsns = {r["bsn"] for r in batch}
                actual_rows = list(read_csv(wide_path)) if wide_path.exists() else []
                actual_bsns = {r.get("bsn", "") for r in actual_rows}
                if len(actual_rows) != len(batch) or actual_bsns != expected_bsns:
                    batch_summary["identity_scope_validation"] = {
                        "expected_rows": len(batch), "actual_rows": len(actual_rows),
                        "missing_bsns": sorted(expected_bsns - actual_bsns)[:20],
                        "unexpected_bsns": sorted(actual_bsns - expected_bsns)[:20]}
                    code = 2
                else:
                    batch_summary["identity_scope_validation"] = {"status": "passed", "rows": len(actual_rows)}
                if code == 0 and batch_summary.get("collector_manifest", {}).get("status") == "complete":
                    batch_summary["status"] = "complete"
                    completed.add(batch_id)
                    atomic_json(batch_dir / "complete.json", batch_summary)
                else:
                    batch_summary["status"] = "partial"
            else:
                batch_summary["status"] = "failed"
            if batch_summary["status"] != "complete":
                failed_batch_ids.append(batch_id)
            atomic_json(batch_dir / "batch_status.json", batch_summary)
            summary["completed_batches"] = sorted(completed)
            summary["failed_batches"] = list(failed_batch_ids)
            summary["current_batch"] = batch_id
            summary["updated_at"] = time_text(now_local(cfg["timezone"]))
            with sqlite3.connect(state_db) as db:
                db.execute("UPDATE topology_rounds SET summary_json=? WHERE round_id=?",
                           (json.dumps(summary, ensure_ascii=False), round_id))
            if selected_snapshot:
                # The vendor collector's per-batch products are audit intermediates. The online
                # round keeps its own immutable aggregate and the production SQLite keeps requests.
                shutil.rmtree(selected_snapshot, ignore_errors=True)
                collector_manifest = batch_summary.get("collector_manifest", {})
                scope_hash = collector_manifest.get("candidate_scope_sha256", "")
                if scope_hash:
                    pointer = out_root / ("latest_" + ns[:12] + "_" + scope_hash[:12] + ".json")
                    pointer.unlink(missing_ok=True)
            if (out_root / "reviews").exists() and selected_snapshot:
                (out_root / "reviews" / f"topology_review_{selected_snapshot.name}.zip").unlink(missing_ok=True)
        summary["completed_batches"] = sorted(completed)
        if len(completed) != len(batches):
            summary["status"] = "in_progress"
            with sqlite3.connect(state_db) as db:
                db.execute("UPDATE topology_rounds SET status='in_progress',summary_json=? WHERE round_id=?",
                           (json.dumps(summary, ensure_ascii=False), round_id))
            atomic_json(round_dir / "round_status.json", summary)
            return summary
        try:
            version_manifest = _publish_round(cfg, round_dir, universe, summary)
        except Exception as exc:
            summary.update({"status": "validation_failed", "validation_error": f"{type(exc).__name__}: {exc}",
                            "updated_at": time_text(now_local(cfg["timezone"]))})
            with sqlite3.connect(state_db) as db:
                db.execute("UPDATE topology_rounds SET status='validation_failed',summary_json=? WHERE round_id=?",
                           (json.dumps(summary, ensure_ascii=False), round_id))
            atomic_json(round_dir / "round_status.json", summary)
            return summary
        summary.update({"status": "complete", "published_version": version_manifest["version_id"],
                        "actual_api_requests": version_manifest.get("api_requests", 0),
                        "estimated_minimum_request_hours": round(version_manifest.get("api_requests", 0) /
                            float(cfg["topology"].get("global_rps", 1.0)) / 3600, 2),
                        "completed_at": time_text(now_local(cfg["timezone"]))})
        with sqlite3.connect(state_db) as db:
            db.execute("UPDATE topology_rounds SET status='complete',summary_json=? WHERE round_id=?",
                       (json.dumps(summary, ensure_ascii=False), round_id))
        atomic_json(round_dir / "round_status.json", summary)
        return summary


def _publish_round(cfg, round_dir, universe, round_summary):
    by_bsn = {r["bsn"]: r for r in universe}
    relations, invalid, relation_review = [], [], []
    audit = []
    failed_batches = []
    for batch_status_path in sorted((round_dir / "batches").glob("batch_*/complete.json")):
        batch_dir = batch_status_path.parent
        batch_summary = json.loads(batch_status_path.read_text(encoding="utf-8"))
        for row in read_csv(batch_dir / "onu_splitter_relations.csv"):
            candidate = by_bsn.get(row.get("bsn", ""))
            if (not candidate or candidate["pon_key"] != row.get("pon_key") or
                    candidate["onu_id"] != row.get("onu_id") or candidate["ont"] != str(row.get("ont"))):
                invalid.append({**row, "reason": "api_relation_identity_not_exact_uim_match"})
                continue
            stage = str(row.get("splitter_stage", "")).upper()
            splitter = _canonical(row.get("splitter_core_id"))
            if stage not in ("S2", "S3") or not splitter.endswith(stage):
                invalid.append({**row, "reason": "invalid_stage_or_splitter_identifier"})
                continue
            relations.append(dict(row))
        for review_name in ("ambiguous_api2_relations.csv", "invalid_api2_identifiers_review.csv"):
            review_path = batch_dir / review_name
            if review_path.exists():
                relation_review.extend(dict(r, review_file=review_name) for r in read_csv(review_path))
        audit_path = batch_dir / "request_audit.csv"
        if audit_path.exists():
            audit.extend(dict(r, batch_id=batch_dir.name) for r in read_csv(audit_path))
    if len(list((round_dir / "batches").glob("batch_*/complete.json"))) != round_summary["batch_count"]:
        raise ValueError("Cannot publish topology: not all PON batches have a complete API result")
    by_bsn_rel = defaultdict(lambda: {"S2": set(), "S3": set()})
    for row in relations:
        by_bsn_rel[row["bsn"]][row["splitter_stage"].upper()].add(_canonical(row["splitter_core_id"]))
    version_universe = []
    for row in universe:
        s2 = sorted(by_bsn_rel[row["bsn"]]["S2"])
        s3 = sorted(by_bsn_rel[row["bsn"]]["S3"])
        request_status = [r.get("status", "") for r in audit
                          if r.get("stage") == "api1" and r.get("subject") == row["bsn"]]
        item = {**row, "s2_splitter_ids_json": json.dumps(s2), "s3_splitter_ids_json": json.dumps(s3),
                "topology_status": "mapped" if s2 or s3 else
                    "api_request_failed" if "failed" in request_status else
                    "explicit_no_mapping" if "no_mapping" in request_status else "no_exact_api_relation"}
        version_universe.append(item)
    prospective = _candidate_objects(version_universe, relations)
    counts = {stage: sum(r["stage"] == stage for r in prospective) for stage in ("S2", "S3")}
    require(all(counts.values()), "Full API topology produced no candidate groups for one or both stages; "
            "preserving previous active topology")
    version_id = "api-" + round_dir.name
    manifest = _save_version(cfg, version_id, "complete_api_refresh", version_universe, relations,
                             list(read_csv(round_dir / "uim_invalid.csv")),
                             list(read_csv(round_dir / "uim_conflicts.csv")),
                             round_summary["uim_sha256"], activated_at=time_text(now_local(cfg["timezone"])),
                             extra={"round_id": round_summary["round_id"], "api_requests": len(audit),
                                    "topology_parser_version": round_summary["topology_parser_version"],
                                    "topology_code_sha256": round_summary["topology_code_sha256"],
                                    "api_failed_requests": sum(r.get("status") == "failed" for r in audit),
                                    "explicit_no_mapping_requests": sum(r.get("status") == "no_mapping" for r in audit),
                                    "uim_conflicts_quarantined": round_summary["uim_stats"].get("conflict_rows", 0),
                                    "unresolved_objects_are_retained_in_universe": True},
                             relation_review=invalid + relation_review)
    return manifest


def topology_status(cfg):
    root = Path(cfg["state_dir"]) / "topology"
    pointer = root / "active.json"
    active, universe = _load_active(cfg)
    result = {"active": bool(active), "active_pointer": active}
    if active:
        manifest = json.loads((root / "versions" / active["version_id"] / "manifest.json").read_text(encoding="utf-8"))
        result["manifest"] = manifest
        result["age_hours"] = round((now_local(cfg["timezone"]) - parse_time(active["activated_at"], cfg["timezone"])).total_seconds() / 3600, 2)
        unverified = str(manifest.get("source", "")).startswith("bootstrap_") and \
                     manifest.get("bootstrap_mapping_completeness") != "verified_complete_api_refresh"
        result["stale"] = unverified or result["age_hours"] > float(cfg["topology"].get("refresh_interval_hours", 96))
        result["bootstrap_unverified"] = unverified
    with sqlite3.connect(Path(cfg["state_dir"]) / "online_state.sqlite3") as db:
        try:
            row = db.execute("SELECT round_id,status,started_at,summary_json FROM topology_rounds ORDER BY started_at DESC LIMIT 1").fetchone()
        except sqlite3.OperationalError:
            row = None
    if row:
        result["latest_round"] = {"round_id": row[0], "status": row[1], "started_at": row[2],
                                  "summary": json.loads(row[3])}
        summary = result["latest_round"]["summary"]
        started = parse_time(summary["started_at"], cfg["timezone"])
        due_at = started + timedelta(hours=float(cfg["topology"].get("refresh_interval_hours", 96)))
        result["overdue"] = now_local(cfg["timezone"]) > due_at and row[1] != "complete"
        result["overdue_hours"] = max(0, round((now_local(cfg["timezone"]) - due_at).total_seconds() / 3600, 2))
    return result

