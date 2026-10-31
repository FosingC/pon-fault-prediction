from __future__ import annotations

import hashlib
import importlib
import json
import os
import shutil
import sys
import zipfile
import threading
from pathlib import Path, PurePosixPath

from common import require, sha256_file

_MODEL_CACHE = {}
_MODEL_CACHE_LOCK = threading.RLock()


def _find_package_root(folder):
    folder = Path(folder)
    matches = [p.parent for p in folder.rglob("inference_manifest.json")
               if (p.parent / "contract_inference.py").is_file() and
                  (p.parent / "contract_features.py").is_file()]
    require(len(matches) == 1, "Inference archive must contain one folder with inference_manifest.json and packaged code")
    return matches[0]


def extract_model_archive(cfg):
    archive = Path(cfg["model_package"])
    require(archive.is_file(), "Frozen model ZIP not found: " + str(archive))
    target = Path(cfg["state_dir"]) / "model_runtime"
    root_marker = target / "package_root.txt"
    expected_sha = sha256_file(archive)
    if root_marker.exists():
        recorded = root_marker.read_text(encoding="utf-8").strip().splitlines()
        if len(recorded) == 2 and recorded[0] == str(archive.resolve()) and recorded[1] == expected_sha:
            package_root = _find_package_root(target / "extracted") if (target / "extracted").is_dir() else None
            if package_root:
                return package_root, expected_sha
    if (target / "extracted").exists():
        shutil.rmtree(target / "extracted")
    extract_root = target / "extracted"
    extract_root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        names = zf.namelist()
        for name in names:
            p = PurePosixPath(name)
            require(not p.is_absolute() and ".." not in p.parts,
                    "Unsafe model archive member path: " + name)
        zf.extractall(extract_root)
    package_root = _find_package_root(extract_root)
    root_marker.write_text(str(archive.resolve()) + "\n" + expected_sha + "\n", encoding="utf-8")
    return package_root, expected_sha


def load_frozen_models(cfg):
    archive_path = Path(cfg["model_package"]).resolve()
    archive_stat = archive_path.stat()
    cache_key = (str(archive_path), archive_stat.st_size, archive_stat.st_mtime_ns)
    with _MODEL_CACHE_LOCK:
        cached = _MODEL_CACHE.get(cache_key)
        if cached:
            return cached
    package_root, archive_sha = extract_model_archive(cfg)
    # The archive's own loader verifies Python and dependency versions, file hashes,
    # columns, weight bytes and the frozen package topology in a clean process.
    for module_name in ("contract_features", "contract_inference", "model_backends"):
        module = sys.modules.get(module_name)
        if module is not None and Path(getattr(module, "__file__", "")).resolve().parent != package_root:
            del sys.modules[module_name]
    if str(package_root) not in sys.path:
        sys.path.insert(0, str(package_root))
    inference = importlib.import_module("contract_inference")
    package = inference.load_package(package_root)
    require("A" in package["models"], "Frozen package does not contain variant A")
    for stage in ("S2", "S3"):
        require(stage in package["models"]["A"], "Frozen variant A is missing " + stage)
    loaded = {"package": package, "inference": inference, "package_root": package_root,
            "archive_sha256": archive_sha,
            "model_sha256": package["manifest"].get("model_sha256", ""),
            "model_version": "preaug_7f6674b6f1be5009",
            "phase": package["manifest"].get("phase", "")}
    with _MODEL_CACHE_LOCK:
        _MODEL_CACHE.clear()
        _MODEL_CACHE[cache_key] = loaded
    return loaded


def verify_model(cfg):
    loaded = load_frozen_models(cfg)
    return {"status": "verified", "model_archive": str(Path(cfg["model_package"]).resolve()),
            "archive_sha256": loaded["archive_sha256"], "model_sha256": loaded["model_sha256"],
            "model_version": loaded["model_version"], "phase": loaded["phase"],
            "variant": "A", "stages": ["S2", "S3"],
            "columns": {s: len(loaded["package"]["models"]["A"][s]["columns"]) for s in ("S2", "S3")},
            "runtime_versions": loaded["package"]["manifest"]["runtime_versions"]}

