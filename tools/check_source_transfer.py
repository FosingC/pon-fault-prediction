#!/usr/bin/env python3
"""Read-only Linux-source transfer checks, using only the Python standard library.

Never imports training code, normalizes inputs or updates experiment contracts.
Exit 0 means all checks passed, 1 means a content/format mismatch, and 2 means
invalid arguments, unsafe paths or an I/O error. Only an explicitly requested
new report/manifest may be written; existing files are never overwritten.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path, PurePosixPath, PureWindowsPath

SCHEMA = "pon_source_transfer_v1"
SOURCE_SUFFIXES = {".py", ".sh", ".bash"}
SOURCE_NAMES = {".gitattributes", ".editorconfig"}
EXCLUDED_DIRS = {".git", ".venv", "venv", "__pycache__", "node_modules", "data", "raw", "cache",
                 "models", "model_packages", "inference_packages", "checkpoints", "full_scores", "runtime",
                 "topology_store", "training_bank", "dist", "build"}


def excluded(name):
    return name.lower() in EXCLUDED_DIRS or name.lower().startswith("run_")


def source_name(path):
    return path.suffix.lower() in SOURCE_SUFFIXES or path.name in SOURCE_NAMES


def contained(root, path):
    result = path.resolve()
    try:
        result.relative_to(root)
    except ValueError as exc:
        raise ValueError("Source path escapes the selected root: " + str(path)) from exc
    return result


def relative_name(value, allow_root=False):
    if not isinstance(value, str) or not value or "\\" in value or "\x00" in value:
        raise ValueError("Manifest paths must use nonempty relative POSIX paths")
    posix, windows = PurePosixPath(value), PureWindowsPath(value)
    if posix.is_absolute() or windows.drive or ".." in posix.parts:
        raise ValueError("Unsafe manifest path: " + value)
    if not allow_root and value == ".":
        raise ValueError("A file path cannot be the root directory")
    return posix.as_posix()


def _walk_error(error):
    raise error


def scan(root, scopes, allow_missing=False):
    """Walk only declared source scopes; prune raw/cache/results before descent."""
    root = Path(root).resolve()
    if not root.is_dir():
        raise ValueError("Source root is not a directory: " + str(root))
    found, normalized_scopes = {}, []
    for name in scopes:
        original = Path(name)
        if not original.is_absolute():
            original = root / original
        if original.is_symlink():
            raise ValueError("Source scope must not be a symlink: " + str(original))
        path = contained(root, original)
        rel = path.relative_to(root)
        directory_parts = rel.parts[:-1] if path.is_file() else rel.parts
        if any(excluded(part) for part in directory_parts if part != "."):
            raise ValueError("Do not select raw/cache/run evidence as source: " + str(rel))
        normalized_scopes.append(rel.as_posix())
        if not path.exists():
            if allow_missing:
                continue
            raise ValueError("Source scope does not exist: " + str(path))
        if path.is_file():
            if not source_name(path):
                raise ValueError("Unsupported source-file type: " + str(rel))
            found[rel.as_posix()] = path
            continue
        for current, dirs, files in os.walk(path, followlinks=False, onerror=_walk_error):
            # No data/cache/model/run tree is traversed, including Python files.
            for d in dirs:
                if not excluded(d) and (Path(current) / d).is_symlink():
                    raise ValueError("Source directory must not be a symlink: " + str(Path(current) / d))
            dirs[:] = sorted(d for d in dirs if not excluded(d))
            for filename in sorted(files):
                item = Path(current) / filename
                if not source_name(item):
                    continue
                if item.is_symlink():
                    raise ValueError("Source file must not be a symlink: " + str(item))
                resolved = contained(root, item)
                found[resolved.relative_to(root).as_posix()] = resolved
    if not found and not allow_missing:
        raise ValueError("No supported source files found in the selected scopes")
    return dict(sorted(found.items())), sorted(set(normalized_scopes))


def inspect_file(path):
    data = Path(path).read_bytes()
    crlf = data.count(b"\r\n")
    bare_cr = data.count(b"\r") - crlf
    bom = data.startswith(b"\xef\xbb\xbf")
    issues = []
    if crlf:
        issues.append("CRLF")
    if bare_cr:
        issues.append("bare_CR")
    if bom:
        issues.append("UTF8_BOM")
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        issues.append("not_UTF8")
    return dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest(),
                lf_normalized_sha256=hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest(),
                crlf_count=crlf, bare_cr_count=bare_cr, lf_count=data.count(b"\n")-crlf,
                utf8_bom=bom, issues=issues)


def check(root, scopes):
    paths, scopes = scan(root, scopes)
    files = {name:inspect_file(path) for name,path in paths.items()}
    return dict(schema=SCHEMA, mode="check", passed=all(not row["issues"] for row in files.values()),
                scopes=scopes, files=files, input_files_modified=False)


def verify(root, manifest):
    if not isinstance(manifest, dict) or manifest.get("schema") != SCHEMA or not isinstance(manifest.get("files"), dict) or not manifest["files"]:
        raise ValueError("Invalid source transfer manifest")
    scopes = manifest.get("scopes")
    if not isinstance(scopes, list) or not scopes:
        raise ValueError("Manifest must declare source scopes")
    scopes = [relative_name(x, allow_root=True) for x in scopes]
    expected = manifest["files"]
    for name, row in expected.items():
        relative_name(name)
        if not isinstance(row, dict) or not isinstance(row.get("sha256"), str) or not re.fullmatch(r"[0-9a-f]{64}", row["sha256"]):
            raise ValueError("Invalid byte hash for source file: " + name)
    paths, scopes = scan(root, scopes, allow_missing=True)
    actual = {name:inspect_file(path) for name,path in paths.items()}
    differences = []
    for name in sorted(set(actual) | set(expected)):
        if name not in actual:
            differences.append(dict(path=name, status="missing"))
        elif name not in expected:
            differences.append(dict(path=name, status="unexpected"))
        elif actual[name]["sha256"] != expected[name]["sha256"]:
            same_lf = actual[name]["lf_normalized_sha256"] == expected[name].get("lf_normalized_sha256")
            differences.append(dict(path=name, status="line_endings_only" if same_lf else "content_changed",
                expected_sha256=expected[name]["sha256"], actual_sha256=actual[name]["sha256"],
                exact_bytes_match=False, accepted=False))
    return dict(schema=SCHEMA, mode="verify", passed=not differences and all(not x["issues"] for x in actual.values()),
                scopes=scopes, files=actual, differences=differences, input_files_modified=False,
                hash_policy="raw byte SHA256; normalized hash is diagnostic only, never acceptance")


def write_new(path, value):
    """Never overwrite an existing manifest, audit or other user file."""
    target = Path(path)
    if target.suffix.lower() != ".json":
        raise ValueError("Reports and manifests must use a new .json file")
    if any(excluded(part.name) for part in target.resolve().parents):
        raise ValueError("Write transfer reports outside raw/cache/run evidence directories")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("check", "snapshot", "verify"):
        q = sub.add_parser(name)
        q.add_argument("--root", default=".", help="Source root; manifest paths are relative to it")
        q.add_argument("--report", help="Optional new JSON report outside frozen inputs")
        if name in ("check", "snapshot"):
            q.add_argument("paths", nargs="+", help="Explicit source files/directories, relative to root")
        if name in ("snapshot", "verify"):
            q.add_argument("--manifest", required=True, help="New output for snapshot; read-only input for verify")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command == "verify":
            with Path(args.manifest).open(encoding="utf-8-sig") as stream:
                result = verify(args.root, json.load(stream))
        else:
            result = check(args.root, args.paths)
            if args.command == "snapshot" and result["passed"]:
                write_new(args.manifest, dict(schema=SCHEMA, scopes=result["scopes"], files=result["files"],
                    hash_policy="raw byte SHA256; LF fingerprint is diagnostic only"))
        if args.report:
            write_new(args.report, result)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["passed"] else 1
    except (ValueError, OSError) as exc:
        print("Transfer check error: " + str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
