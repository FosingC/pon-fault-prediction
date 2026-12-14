"""Pull reviewed experiment sources into immutable Linux snapshots. Standard library only."""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile

BRANCH = "refs/remotes/origin/main"
SOURCES = "tools/experiment_sources.txt"
MARKER = "# pon-experiments-sync-v1"
EXPECTED_REPO = "FosingC/pon-fault-prediction"
MAX_FILE = 2 * 1024 * 1024
MAX_RELEASE = 32 * 1024 * 1024
TEST_FIXTURE = "experiments/splitter_next_experiments/test_feature_columns.json"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def cron_env():
    # Preview the same login-independent Git authentication a user cron job will see.
    env = {k: os.environ[k] for k in ("HOME", "USER", "LOGNAME") if k in os.environ}
    env.update(PATH="/usr/local/bin:/usr/bin:/bin", LC_ALL="C", GIT_TERMINAL_PROMPT="0",
               GIT_ASKPASS="/bin/false", SSH_ASKPASS="/bin/false", SSH_ASKPASS_REQUIRE="never")
    return env


def git(repo, *args):
    # Do not echo URLs, credentials or Git's full transport diagnostics to the cron log.
    proc = subprocess.run(["git", "-C", str(repo), *args], env=cron_env(),
                          stdin=subprocess.DEVNULL, capture_output=True, start_new_session=True, timeout=90)
    if proc.returncode:
        if args[0] == "fetch":
            raise ValueError("Git fetch failed without interactive credentials. Check the repository's read access and network.")
        raise ValueError(f"Git {args[0]} failed. Check the dedicated clone and the release manifest.")
    return proc.stdout


def manifest_names(content):
    names = content.decode("utf-8").splitlines()
    names = [s.strip() for s in names if s.strip() and not s.lstrip().startswith("#")]
    require(names and len(names) == len(set(names)), "Empty or duplicate experiment list")
    for name in names:
        require(re.fullmatch(r"splitter_[A-Za-z0-9_-]+", name) and
                not name.startswith(("splitter_online", "splitter_topology", "run_")), "Invalid experiment name")
    return names


def source_files(repo, revision):
    names = manifest_names(git(repo, "show", f"{revision}:{SOURCES}"))
    # New directories require a deliberate opt-in in the dedicated clone.
    approved = manifest_names((repo / SOURCES).read_bytes())
    require(set(names) <= set(approved), "New experiment directory requires local manifest review")
    paths = ["experiments/" + name for name in names]
    entries = git(repo, "ls-tree", "-rlz", revision, "--", *paths)
    files = {}
    total = 0
    for entry in entries.split(b"\0"):
        if not entry:
            continue
        header, path = entry.decode("utf-8").split("\t", 1)
        mode, kind, blob, size = header.split()
        parts = Path(path).parts
        require(kind == "blob" and mode in ("100644", "100755"), "Unsupported link or submodule in release")
        require(len(parts) >= 3 and "/".join(parts[:2]) in paths and
                not any(p in ("", "..", ".git", "raw", "cache", "data", "models", "result", "topology_store")
                        or p.startswith("run_") for p in parts[2:-1]), "Unexpected artifact directory")
        # Ignore historical audit logs and reports already tracked in these directories.
        if path != TEST_FIXTURE and Path(path).suffix in (".txt", ".json"):
            continue
        require(Path(path).suffix in (".py", ".sh", ".md") or path == TEST_FIXTURE,
                "Unsupported experiment file: " + path)
        total += int(size)
        require(int(size) <= MAX_FILE and total <= MAX_RELEASE, "Source size limit exceeded")
        files[path] = (mode, blob)
    for path in paths:
        require(any(n.startswith(path + "/") and n.endswith(".py") for n in files), "Missing Python sources: " + path)
    return files


def verify(directory, files):
    actual = set()
    for path in directory.rglob("*"):
        require(not path.is_symlink(), "Unexpected symlink in snapshot")
        if path.is_dir():
            continue
        name = path.relative_to(directory).as_posix()
        require(name in files and path.is_file(), "Unexpected local file: " + name)
        actual.add(name)
        require(path.stat().st_size <= MAX_FILE, "Local file exceeds size limit")
        content = path.read_bytes()
        # SHA-1 here is the GitHub Git blob identity, including Git's length header.
        blob = hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
        require(blob == files[name][1], "Local snapshot differs from Git: " + name)
    require(actual == set(files), "Snapshot missing files")


def publish(root, repo, revision):
    releases = root / "releases"
    releases.mkdir(exist_ok=True)
    require(not releases.is_symlink(), "releases must be a real directory")
    target = releases / revision
    current = root / "current"
    require(current.is_symlink() or not current.exists(), "Refusing to replace an existing current directory")
    require(not target.is_symlink(), "Unexpected release symlink")
    previous = current.resolve() if current.is_symlink() else None
    if previous:
        require(previous.parent == releases and re.fullmatch("[0-9a-f]{40}", previous.name),
                "Unknown current link, choose a dedicated directory")
        if previous != target:
            git(repo, "merge-base", "--is-ancestor", previous.name, revision)
    files = source_files(repo, revision)
    if target.exists():
        verify(target, files)
    else:
        with tempfile.TemporaryDirectory(prefix=".stage-", dir=releases) as tmp:
            stage = Path(tmp) / "source"
            for relative, (mode, blob) in files.items():
                dest = stage / relative
                dest.parent.mkdir(parents=True, exist_ok=True)
                data = git(repo, "cat-file", "blob", blob)
                data.decode("utf-8")
                if dest.suffix in (".py", ".sh"):
                    require(b"\r" not in data and not data.startswith(b"\xef\xbb\xbf"),
                            "Expected UTF-8 source with LF: " + relative)
                dest.write_bytes(data)
                dest.chmod(0o500 if mode == "100755" else 0o400)
            verify(stage, files)
            for directory in sorted((p for p in stage.rglob("*") if p.is_dir()), reverse=True):
                directory.chmod(0o500)
            stage.rename(target)
    # Moving a directory across parents can require write access to it. Seal
    # the root after the rename and before switching current, including retries.
    target.chmod(0o500)
    if previous != target:
        with tempfile.TemporaryDirectory(prefix=".link-", dir=root) as tmp:
            link = Path(tmp) / "current"
            link.symlink_to(target)
            os.replace(link, current)
    return previous != target, len(files)


def status(root, **fields):
    path = root / "last_sync.json"
    current = root / "current"
    record = dict(checked_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                  current=current.resolve().name if current.is_symlink() else None, **fields)
    with tempfile.NamedTemporaryFile("w", dir=root, delete=False) as stream:
        json.dump(record, stream, indent=2)
        stream.write("\n")
    os.replace(stream.name, path)
    return record


def sync(root):
    repo = root / "repo"
    try:
        require((repo / ".git").is_dir(), f"Missing dedicated clone at {repo}")
        origin = git(repo, "config", "--get", "remote.origin.url").decode().strip().rstrip("/")
        require(origin.lower().removesuffix(".git").endswith(("/" + EXPECTED_REPO.lower(), ":" + EXPECTED_REPO.lower())),
                "Unexpected origin for PON repository")
        git(repo, "fetch", "--quiet", "--no-tags", "origin", "refs/heads/main:" + BRANCH)
        revision = git(repo, "rev-parse", "--verify", BRANCH + "^{commit}").decode().strip()
        require(re.fullmatch("[0-9a-f]{40}", revision), "Unexpected commit format")
        changed, count = publish(root, repo, revision)
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        status(root, ok=False, error=str(exc))
        raise
    record = status(root, ok=True, changed=changed, files=count)
    if changed:
        print(f'[updated] {record["checked_utc"]} {revision} files={count}')
    return record


def cron_line(root):
    script = root / "repo/tools/pon_sync.py"
    argv = [sys.executable, "-I", "-B", str(script), "sync"]
    cmd = shlex.join(argv) + " >> " + shlex.quote(str(root / "sync.log")) + " 2>&1"
    require(not any(ch in cmd for ch in ("%", "\r", "\n")), "Unsupported character in cron command path")
    return f"*/2 * * * * {cmd} {MARKER}"


def read_cron():
    result = subprocess.run(["crontab", "-l"], capture_output=True,
                            env={**os.environ, "LC_ALL": "C"}, timeout=10)
    if result.returncode == 0:
        return result.stdout
    if result.returncode == 1 and not result.stdout and result.stderr.strip().startswith(b"no crontab for "):
        return b""
    raise ValueError("Cannot read user crontab. Existing entries were left in place.")


def edit_cron(root, install):
    old = read_cron()
    lines = old.splitlines(keepends=True)
    managed = [line for line in lines if line.rstrip().endswith(MARKER.encode())]
    require(len(managed) <= 1, "Duplicate PON cron markers, inspect crontab -l")
    expected = (cron_line(root) + "\n").encode()
    if managed:
        require(str(root / "repo/tools/pon_sync.py").encode() in managed[0],
                "A different installation owns this cron entry")
    if install and managed == [expected]:
        return
    if not install and not managed:
        return
    updated = b"".join(line for line in lines if line not in managed)
    if install:
        if updated and not updated.endswith(b"\n"):
            updated += b"\n"
        updated += expected
    require(read_cron() == old, "Crontab changed during setup. Retry after the other edit finishes.")
    # Keep one local backup before modifying a user schedule. It may contain private settings.
    with tempfile.NamedTemporaryFile("wb", dir=root, prefix=".crontab-", delete=False) as f:
        f.write(old)
    os.replace(f.name, root / "crontab.before")
    result = subprocess.run(["crontab", "-"], input=updated, capture_output=True, timeout=10)
    require(result.returncode == 0, "Could not install user crontab, check cron availability")
    require(read_cron() == updated, "Recheck installed user crontab with crontab -l")


@contextlib.contextmanager
def locked(root):
    with (root / ".sync.lock").open("a+") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("Another sync is running") from exc
        yield


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("install", "sync", "status", "pause"))
    action = parser.parse_args().action
    os.umask(0o077)
    root = Path(__file__).resolve().parents[2]
    require(Path(__file__).resolve() == root / "repo/tools/pon_sync.py",
            "Use the standalone ~/pon-code/repo clone for the sync tool")
    if action == "status":
        record = json.loads((root / "last_sync.json").read_text())
        print(json.dumps(record, indent=2))
        return 0 if record["ok"] else 1
    with locked(root):
        if action == "pause":
            edit_cron(root, False)
            print("[paused] scheduled checks removed, downloaded versions retained")
        else:
            record = sync(root)
            if action == "install":
                edit_cron(root, True)
                print(f'[installed] every 2 minutes, pinned path: {root}/releases/{record["current"]}/experiments')
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        print(f"[sync failed] {exc}", file=sys.stderr)
        sys.exit(1)
