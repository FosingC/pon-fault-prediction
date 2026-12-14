"""Local Git integration tests. No network or real crontab calls."""
from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import pon_sync as tool


def run(cwd, *args):
    return subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True, check=True).stdout.strip()


class PullTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name).resolve() / "server with spaces"
        self.root.mkdir()
        self.origin = self.root.parent / tool.EXPECTED_REPO
        self.origin.mkdir(parents=True)
        run(self.origin, "init", "-b", "main")
        run(self.origin, "config", "user.name", "Fixture")
        run(self.origin, "config", "user.email", "fixture@example.invalid")
        run(self.origin, "config", "commit.gpgsign", "false")
        self.rel = Path("experiments/splitter_example/main.py")
        self.source = self.origin / self.rel
        self.source.parent.mkdir(parents=True)
        (self.origin / "tools").mkdir()
        self.manifest = self.origin / tool.SOURCES
        self.manifest.write_text("splitter_example\n")
        (self.origin / "data").mkdir()
        (self.origin / "data/private.csv").write_text("outside scope")
        (self.origin / "experiments/splitter_online_ranking").mkdir()
        (self.origin / "experiments/splitter_online_ranking/watch.py").write_text("do not stage")
        self.source.write_text("raise RuntimeError('never import or run while syncing')\n")
        self.first = self.commit()
        run(self.root, "clone", str(self.origin), "repo")
        self.addCleanup(self.unlock_fixture)

    def unlock_fixture(self):
        for directory, _, _ in os.walk(self.root / "releases"):
            os.chmod(directory, 0o700)

    def commit(self):
        run(self.origin, "add", "--all")
        run(self.origin, "commit", "-m", "fixture")
        return run(self.origin, "rev-parse", "HEAD")

    def test_update_entry_is_atomic_and_old_path_survives(self):
        self.assertTrue(tool.sync(self.root)["changed"])
        old = (self.root / "current").resolve()
        self.assertEqual(old.name, self.first)
        self.assertFalse((old / "data").exists())
        self.assertFalse((old / "experiments/splitter_online_ranking").exists())
        self.assertFalse(tool.sync(self.root)["changed"])
        self.source.write_text("print('second')\n")
        latest = self.commit()
        with self.assertRaises(OSError):
            with patch.object(tool.os, "replace", side_effect=OSError("interrupted")):
                tool.publish(self.root, self.origin, latest)
        self.assertEqual((self.root / "current").resolve(), old)
        self.assertEqual(tool.sync(self.root)["current"], latest)
        self.assertEqual((self.root / "current" / self.rel).read_bytes(), self.source.read_bytes())
        self.assertIn("never import", (old / self.rel).read_text())
        self.assertIn("never import", (self.root / "repo" / self.rel).read_text())

    def test_bad_source_retains_previous_revision_and_recovers(self):
        tool.sync(self.root)
        self.source.write_bytes(b"print('bad')\r\n")
        self.commit()
        with self.assertRaisesRegex(ValueError, "LF"):
            tool.sync(self.root)
        report = json.loads((self.root / "last_sync.json").read_text())
        self.assertFalse(report["ok"])
        self.assertEqual(report["current"], self.first)
        self.source.write_text("print(42)\n")
        new = self.commit()
        self.assertEqual(tool.sync(self.root)["current"], new)

    def test_release_excludes_reports_and_rejects_data_or_oversize(self):
        for suffix in (".json", ".txt"):
            self.source.with_suffix(suffix).write_text("old report")
        approved = self.commit()
        self.assertEqual(tool.sync(self.root)["files"], 1)
        current = (self.root / "current").resolve()
        self.assertEqual(current.stat().st_mode & 0o777, 0o500)
        self.assertEqual((current / self.rel).parent.stat().st_mode & 0o777, 0o500)
        for suffix in (".csv", ".xlsx", ".parquet", ".pkl", ".zip"):
            private = self.source.with_suffix(suffix)
            private.write_text("fixture")
            self.commit()
            with self.assertRaisesRegex(ValueError, "Unsupported experiment file"):
                tool.sync(self.root)
            private.unlink()
        self.source.write_text("x" * (tool.MAX_FILE + 1))
        self.commit()
        with self.assertRaisesRegex(ValueError, "size limit"):
            tool.sync(self.root)
        self.assertEqual((self.root / "current").resolve().name, approved)

    def test_new_directory_requires_local_opt_in(self):
        tool.sync(self.root)
        self.manifest.write_text("splitter_example\nsplitter_new\n")
        new = self.origin / "experiments/splitter_new/new.py"
        new.parent.mkdir()
        new.write_text("pass\n")
        self.commit()
        with self.assertRaisesRegex(ValueError, "manifest review"):
            tool.sync(self.root)
        self.assertEqual((self.root / "current").resolve().name, self.first)

    def test_pinned_script_lazy_import_after_update(self):
        self.source.write_text("print('waiting', flush=True)\ninput()\nimport helper\nprint(helper.value)\n")
        helper = self.source.with_name("helper.py")
        helper.write_text("value = 'old'\n")
        self.commit()
        tool.sync(self.root)
        pinned = (self.root / "current").resolve() / self.rel
        with subprocess.Popen([sys.executable, "-B", str(pinned)], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, text=True) as job:
            try:
                self.assertEqual(job.stdout.readline().strip(), "waiting")
                helper.write_text("value = 'new'\n")
                self.commit()
                tool.sync(self.root)
                self.assertNotEqual(pinned, (self.root / "current" / self.rel).resolve())
                self.assertEqual(job.communicate("\n", timeout=10)[0].strip(), "old")
                self.assertEqual(job.returncode, 0)
            finally:
                if job.poll() is None:
                    job.kill()

    def test_missing_or_unsafe_manifest_and_symlinks(self):
        tool.sync(self.root)
        for entry in ("../app", "splitter_online_ranking", "splitter_topology", "splitter_missing", ""):
            self.manifest.write_text(entry + "\n")
            self.commit()
            with self.assertRaises(ValueError):
                tool.sync(self.root)
        self.manifest.write_text("splitter_example\n")
        (self.source.parent / "link").symlink_to("/tmp")
        self.commit()
        with self.assertRaisesRegex(ValueError, "link"):
            tool.sync(self.root)
        self.assertEqual((self.root / "current").resolve().name, self.first)

    def test_fetch_failure_and_changed_local_file(self):
        tool.sync(self.root)
        self.origin.rename(self.origin.with_name("temporarily_offline"))
        with self.assertRaisesRegex(ValueError, "fetch"):
            tool.sync(self.root)
        self.origin.with_name("temporarily_offline").rename(self.origin)
        current = self.root / "current" / self.rel
        current.chmod(0o600)
        current.write_text("other")
        with self.assertRaisesRegex(ValueError, "differs"):
            tool.sync(self.root)
        self.assertEqual(current.read_text(), "other")

    def test_exclusive_lock(self):
        with tool.locked(self.root):
            with self.assertRaisesRegex(ValueError, "Another sync"):
                with tool.locked(self.root):
                    self.fail()

    def test_cron_roundtrip_is_local_and_idempotent(self):
        original = b"# existing\n0 1 * * * /usr/bin/true\n"
        state = [original]
        writes = []

        def fake(args, **opts):
            self.assertEqual(args[0], "crontab")
            if args[1] == "-":
                state[0] = opts["input"]
                writes.append(state[0])
            return subprocess.CompletedProcess(args, 0, stdout=state[0], stderr=b"")

        with patch.object(tool.subprocess, "run", side_effect=fake):
            tool.edit_cron(self.root, True)
            tool.edit_cron(self.root, True)
            self.assertEqual(len(writes), 1)
            self.assertEqual(state[0].count(tool.MARKER.encode()), 1)
            self.assertIn(original, state[0])
            self.assertEqual((self.root / "crontab.before").read_bytes(), original)
            self.assertEqual((self.root / "crontab.before").stat().st_mode & 0o777, 0o600)
            tool.edit_cron(self.root, False)
            self.assertEqual(state[0], original)

    def test_read_cron_failure_never_writes(self):
        with patch.object(tool.subprocess, "run", return_value=subprocess.CompletedProcess(
                [], 1, stdout=b"", stderr=b"permission denied")) as call:
            with self.assertRaisesRegex(ValueError, "Cannot read"):
                tool.edit_cron(self.root, True)
            self.assertEqual(call.call_count, 1)

    def test_concurrent_cron_edit_stops_installation(self):
        with patch.object(tool, "read_cron", side_effect=[b"", b"# changed\n"]):
            with self.assertRaisesRegex(ValueError, "changed"):
                tool.edit_cron(self.root, True)


if __name__ == "__main__":
    unittest.main()
