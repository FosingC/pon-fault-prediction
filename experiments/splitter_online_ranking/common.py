from __future__ import annotations

import csv
import hashlib
import json
import os
import sqlite3
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

APP_VERSION = "online-ranking-v1.0.2"
PARSER_VERSION = "offline-max-present-v1"
TOPOLOGY_VERSION = "exact-api-topology-v1"
SLOT_MINUTES = 15
WINDOW_SLOTS = 96


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def canonical_hash(value):
    return sha256_bytes(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                   ensure_ascii=False, default=str).encode("utf-8"))


def now_local(tz_name="Asia/Shanghai"):
    return datetime.now(ZoneInfo(tz_name))


def parse_time(value, tz_name="Asia/Shanghai"):
    if isinstance(value, datetime):
        dt = value
    else:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=ZoneInfo(tz_name))
    return dt.astimezone(ZoneInfo(tz_name))


def time_text(value):
    return value.isoformat(timespec="seconds")


def load_config(path):
    p = Path(path).resolve()
    cfg = json.loads(p.read_text(encoding="utf-8-sig"))
    cfg["_config_path"] = str(p)
    cfg["_base_dir"] = str(p.parent)
    for name in ("model_package", "raw_root", "uim_path", "api_config",
                 "bootstrap_topology_db", "state_dir"):
        val = cfg.get(name)
        if val:
            q = Path(os.path.expandvars(os.path.expanduser(val)))
            if not q.is_absolute():
                q = p.parent / q
            cfg[name] = str(q.resolve())
    cfg.setdefault("timezone", "Asia/Shanghai")
    cfg.setdefault("topology", {})
    cfg.setdefault("runtime", {})
    return cfg


def atomic_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def atomic_json(path, value):
    atomic_bytes(path, (json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n").encode())


def write_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(rows[0]) if rows else []
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def read_csv(path):
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def init_state_db(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA synchronous=FULL")
        db.execute("""CREATE TABLE IF NOT EXISTS raw_slots (
            sample_time TEXT PRIMARY KEY, fingerprint TEXT NOT NULL, parser_version TEXT NOT NULL,
            cache_path TEXT NOT NULL, source_paths_json TEXT NOT NULL, source_stats_json TEXT NOT NULL,
            stats_json TEXT NOT NULL, committed_at TEXT NOT NULL, status TEXT NOT NULL)""")
        db.execute("""CREATE TABLE IF NOT EXISTS raw_identities (
            identity_id INTEGER PRIMARY KEY AUTOINCREMENT, raw_address TEXT NOT NULL,
            bsn TEXT NOT NULL, onu_id TEXT NOT NULL, created_version TEXT NOT NULL,
            UNIQUE(identity_id))""")
        db.execute("CREATE INDEX IF NOT EXISTS raw_identity_address ON raw_identities(raw_address,identity_id)")
        db.execute("""CREATE TABLE IF NOT EXISTS ranking_runs (
            decision_time TEXT PRIMARY KEY, generated_at TEXT NOT NULL, ranking_path TEXT NOT NULL,
            model_sha256 TEXT NOT NULL, topology_version TEXT NOT NULL, status TEXT NOT NULL,
            details_json TEXT NOT NULL)""")
        db.execute("""CREATE TABLE IF NOT EXISTS topology_rounds (
            round_id TEXT PRIMARY KEY, started_at TEXT NOT NULL, uim_sha256 TEXT NOT NULL,
            api_config_sha256 TEXT NOT NULL, status TEXT NOT NULL, round_dir TEXT NOT NULL,
            summary_json TEXT NOT NULL)""")
        db.execute("CREATE INDEX IF NOT EXISTS topology_round_status ON topology_rounds(status,started_at)")
        db.execute("""CREATE TABLE IF NOT EXISTS api_rate_limit_state (
            namespace TEXT PRIMARY KEY, next_allowed_epoch REAL NOT NULL)""")
    return path


@contextmanager
def process_lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+b")
    try:
        import fcntl
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except (ImportError, OSError) as exc:
        handle.close()
        raise RuntimeError(f"Another online process holds {path}: {exc}") from exc
    try:
        yield
    finally:
        import fcntl
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


def state_root(cfg):
    return Path(cfg["state_dir"])


def dirs(cfg):
    root = state_root(cfg)
    root.mkdir(parents=True, exist_ok=True)
    try:
        root.chmod(0o700)
    except OSError:
        pass
    out = {name: root / name for name in
           ("raw_slots", "scratch", "rankings", "replays", "topology", "topology_store", "model_runtime")}
    for p in out.values():
        p.mkdir(parents=True, exist_ok=True)
        try:
            p.chmod(0o700)
        except OSError:
            pass
    return out
