"""Read-only review inputs and atomic, versioned experiment outputs."""
from __future__ import annotations

import contextlib
import gzip
import hashlib
import json
import os
import zipfile
from pathlib import Path, PurePosixPath

import pandas as pd


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def value_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".pending")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str,
                                    allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def atomic_csv(path, frame):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".pending")
    frame.to_csv(temporary, index=False, compression="gzip" if path.name.endswith(".gz") else None)
    temporary.replace(path)


def booleans(values):
    normalized = values.astype(str).str.strip().str.lower()
    require(normalized.isin(["true", "false", "1", "0"]).all(), "Invalid boolean values")
    return normalized.isin(["true", "1"])


@contextlib.contextmanager
def writer_lock(output):
    import fcntl
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".next_writer.lock").open("a+") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Another writer is using " + str(output))
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def freeze_output(output, contract, filename="input_contract.json"):
    """Never mix changed inputs/rules into an existing result directory."""
    contract = dict(contract, __code_sha256={p.name:digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))
                                           if not p.name.startswith("test_")})
    path = Path(output) / filename
    if path.exists():
        require(json.loads(path.read_text()) == contract,
                "Inputs or rules changed; preserve existing results and use a new output: " + str(path))
    else:
        atomic_json(path, contract)


class SourceFiles:
    """Directory or review ZIP. Always open inputs for reading, never extract."""

    def __init__(self, source):
        self.path = Path(source).resolve()
        require(self.path.exists(), "Source not found: " + str(self.path))
        self.archive = zipfile.ZipFile(self.path) if self.path.is_file() else None
        self.names = set(self.archive.namelist()) if self.archive else None

    def close(self):
        if self.archive:
            self.archive.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def _name(self, name):
        name = str(name).replace("\\", "/")
        require(not PurePosixPath(name).is_absolute() and ".." not in PurePosixPath(name).parts,
                "Source member must be a relative path")
        return name.lstrip("./")

    def exists(self, name):
        name = self._name(name)
        return name in self.names if self.archive else (self.path / name).is_file()

    @contextlib.contextmanager
    def open_binary(self, name):
        name = self._name(name)
        if self.archive:
            with self.archive.open(name) as stream:
                if name.endswith(".gz"):
                    with gzip.GzipFile(fileobj=stream) as inner:
                        yield inner
                else:
                    yield stream
        else:
            opener = gzip.open if name.endswith(".gz") else open
            with opener(self.path / name, "rb") as stream:
                yield stream

    def read_json(self, name):
        with self.open_binary(name) as stream:
            return json.load(stream)

    def read_csv(self, name, **kwargs):
        # Keep identifiers stable even when they look numeric.
        kwargs.setdefault("dtype", {k: str for k in
                          ("event_id", "reference_no", "object_id", "pon_key", "splitter_core_id")})
        with self.open_binary(name) as stream:
            return pd.read_csv(stream, **kwargs)

    def file_digest(self, name):
        result = hashlib.sha256()
        with self.open_binary(name) as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                result.update(block)
        return result.hexdigest()

    def resolve_replay(self, month="202608", token="refit"):
        pointer = self.read_json(f"{token}_{month}_latest.json")
        directory = pointer["directory"].replace("\\", "/").rstrip("/")
        # Remote absolute paths are not paths on the reviewing machine.
        parts = [part for part in directory.split("/") if part]
        matches = ["/".join(parts[i:]) for i in range(len(parts))
                   if self.exists("/".join(parts[i:]) + "/score_audit.json")]
        require(len(matches) == 1, "Replay pointer cannot resolve uniquely inside source: " + directory)
        return matches[0]


def protect_output(source, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    require(source != output and source not in output.parents and output not in source.parents,
            "Output must be outside the read-only source tree")
    return output
