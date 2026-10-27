"""Transfer workflow tests: no model data, no runtime dependencies."""
from __future__ import annotations
import ast
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("source_transfer_checker", ROOT / "tools/check_source_transfer.py")
transfer = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(transfer)


class TransferTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="pon source transfer ")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "code with spaces"
        self.source.mkdir()
    def file(self, name, data):
        p = self.source / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        return p
    def test_LF_passes_and_default_check_does_not_write(self):
        p = self.file("run.py", b"print('hello')\n")
        before = p.read_bytes()
        report = transfer.check(self.root,["code with spaces"])
        self.assertTrue(report["passed"])
        self.assertEqual(p.read_bytes(),before)
        self.assertEqual(list(self.root.iterdir()),[self.source])
    def test_explicit_run_named_entrypoint_is_a_source_file(self):
        self.file("run_main.py",b"pass\n")
        self.assertTrue(transfer.check(self.source,["run_main.py"])["passed"])
    def test_reports_cannot_create_sources_or_write_inside_frozen_runs(self):
        with self.assertRaisesRegex(ValueError,".json"):
            transfer.write_new(self.source/"injected.py",{})
        with self.assertRaisesRegex(ValueError,"outside"):
            transfer.write_new(self.root/"run_frozen"/"new_report.json",{})
        self.assertFalse((self.source/"injected.py").exists())
        self.assertFalse((self.root/"run_frozen").exists())

    def test_CRLF_bare_CR_BOM_and_non_UTF8_are_reported(self):
        cases = [(b"set -eu\r\n", "CRLF"), (b"print(1)\r", "bare_CR"),
                 (b"\xef\xbb\xbfprint(1)\n", "UTF8_BOM"), (b"\xff\x00", "not_UTF8")]
        for index,(data,issue) in enumerate(cases):
            p = self.file(str(index)+".py",data)
            self.assertIn(issue,transfer.inspect_file(p)["issues"])
            self.assertEqual(p.read_bytes(),data)
        self.assertFalse(transfer.check(self.source,["."])["passed"])
    def test_binary_and_raw_cache_run_trees_are_not_read_or_changed(self):
        self.file("valid.py",b"pass\n")
        protected = [self.file(path,b"\x00\xff\r\n") for path in
            ("raw/raw.py","cache/cache.py","run_frozen/old.py","models/model.py","weights.pkl")]
        before = {p:p.read_bytes() for p in protected}
        report = transfer.check(self.source,["."])
        self.assertEqual(set(report["files"]),{"valid.py"})
        self.assertEqual(before,{p:p.read_bytes() for p in protected})
        with self.assertRaisesRegex(ValueError,"evidence"):
            transfer.check(self.source,["run_frozen"])
    def test_transfer_verifies_exact_bytes_and_rejects_line_endings_only(self):
        p = self.file("main.py",b"print(1)\n")
        manifest = transfer.check(self.source,["."])
        self.assertTrue(transfer.verify(self.source,manifest)["passed"])
        p.write_bytes(b"print(1)\r\n")
        report = transfer.verify(self.source,manifest)
        self.assertFalse(report["passed"])
        self.assertEqual(report["differences"][0]["status"],"line_endings_only")
        self.assertFalse(report["differences"][0]["accepted"])
        self.assertEqual(p.read_bytes(),b"print(1)\r\n")
    def test_content_change_missing_and_extra_files_fail(self):
        p = self.file("main.py",b"print(1)\n")
        manifest = transfer.check(self.source,["."])
        p.write_bytes(b"print(2)\n")
        self.assertEqual(transfer.verify(self.source,manifest)["differences"][0]["status"],"content_changed")
        p.unlink()
        self.assertEqual(transfer.verify(self.source,manifest)["differences"][0]["status"],"missing")
        self.file("extra.py",b"pass\n")
        self.assertEqual({r["status"] for r in transfer.verify(self.source,manifest)["differences"]},
                         {"missing","unexpected"})
    def test_manifest_paths_cannot_escape_root_on_either_OS(self):
        self.file("main.py",b"pass\n")
        manifest = transfer.check(self.source,["."])
        for name in ("../main.py","/tmp/file.py","C:/Windows/file.py","dir\\file.py"):
            broken = dict(manifest,files={name:next(iter(manifest["files"].values()))})
            with self.subTest(name=name),self.assertRaises(ValueError):
                transfer.verify(self.source,broken)
    def test_malformed_manifest_has_a_clear_validation_error(self):
        self.file("main.py",b"pass\n")
        with self.assertRaisesRegex(ValueError,"Invalid source transfer manifest"):
            transfer.verify(self.source,[])
        manifest=transfer.check(self.source,["."])
        manifest["files"]["main.py"]["sha256"]=123
        with self.assertRaisesRegex(ValueError,"Invalid byte hash"):
            transfer.verify(self.source,manifest)

    def test_snapshot_and_report_cannot_overwrite_existing_files(self):
        p = self.root / "feature_contract.json"
        p.write_bytes(b"immutable original")
        with self.assertRaises(FileExistsError):
            transfer.write_new(p,{"changed":True})
        self.assertEqual(p.read_bytes(),b"immutable original")
    def test_CLI_snapshot_and_verify_and_exit_codes(self):
        p = self.file("main.py",b"pass\n")
        manifest = self.root / "manifest.json"
        with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
            code = transfer.main(["snapshot","--root",str(self.source),".","--manifest",str(manifest)])
            self.assertEqual(code,0)
            self.assertEqual(transfer.main(["verify","--root",str(self.source),"--manifest",str(manifest)]),0)
            p.write_bytes(b"pass\r\n")
            self.assertEqual(transfer.main(["verify","--root",str(self.source),"--manifest",str(manifest)]),1)
            self.assertEqual(transfer.main(["snapshot","--root",str(self.source),".","--manifest",str(manifest)]),1)
    def test_frozen_code_hash_function_ignores_root_tools_and_metadata(self):
        code = self.root / "engine";code.mkdir()
        (code / "frozen.py").write_bytes(b"pass\r\n")
        # Extract the actual frozen hash implementation, without importing the ML stack.
        actual = ROOT / "splitter_feature_contract_experiment/contract_io.py"
        if not actual.is_file():
            actual = ROOT / "experiments/splitter_feature_contract_experiment/contract_io.py"
        tree = ast.parse(actual.read_text())
        nodes = [n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ("digest","code_hashes")]
        namespace = dict(Path=Path,hashlib=hashlib,HERE=code)
        exec(compile(ast.Module(body=nodes,type_ignores=[]),str(actual),"exec"),namespace)
        before = namespace["code_hashes"]()
        (self.root / "tools").mkdir()
        (self.root / "tools/check_source_transfer.py").write_bytes(b"pass\n")
        (self.root / ".gitattributes").write_bytes((ROOT / ".gitattributes").read_bytes())
        self.assertEqual(namespace["code_hashes"](),before)
        (code / "frozen.py").write_bytes(b"pass\n")
        self.assertNotEqual(namespace["code_hashes"](),before) # existing raw-hash guard stays strict


@unittest.skipUnless(shutil.which("git"), "Git needed for checkout regression")
class GitAttributesTests(unittest.TestCase):
    def test_Windows_autocrlf_checkout_keeps_source_LF_and_evidence_bytes(self):
        with tempfile.TemporaryDirectory(prefix="pon git checkout ") as folder:
            root = Path(folder)
            def git(*args):
                return subprocess.run(["git","-c","core.autocrlf=true","-c","core.safecrlf=false",*args],
                    cwd=root,text=True,capture_output=True,check=True).stdout
            git("init","-q")
            (root / ".gitattributes").write_bytes((ROOT / ".gitattributes").read_bytes())
            files = {"source.py":b"pass\n","start.sh":b"set -eu\n","native.cmd":b"echo OK\r\n",
                     "run_frozen/runtime/old.py":b"pass\r\n","data/rows.csv":b"a,b\r\n1,2\r\n"}
            for name,data in files.items():
                p = root / name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data)
            git("add",".")
            for name in files:
                (root/name).unlink()
            git("checkout-index","-f","--",*files)
            for name,data in files.items():
                self.assertEqual((root/name).read_bytes(),data,name)
            attrs = git("check-attr","text","eol","--","source.py","start.sh","data/rows.csv","run_frozen/runtime/old.py")
            self.assertIn("source.py: eol: lf",attrs)
            self.assertIn("start.sh: eol: lf",attrs)
            self.assertIn("data/rows.csv: text: unset",attrs)
            self.assertIn("run_frozen/runtime/old.py: text: unset",attrs)


if __name__ == "__main__":
    unittest.main()
