"""Protocol and numerical tests; no production models/raw are loaded or modified."""
import copy
import json
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

import backup_models as backup
import model_scoring
from legacy_runtime import load_runtime
from load_next_model import load, predict
from support import atomic_json, digest, value_digest

ROOT = Path(__file__).resolve().parents[2]
LEGACY = Path(os.environ.get("VALIDATION_CODE_DIR", str(next((p for p in
    (Path(__file__).resolve().parents[1]/"splitter_model_validation", ROOT/"splitter_model_validation_v1_bundle/splitter_model_validation")
    if p.is_dir()), ROOT/"splitter_model_validation_v1_bundle/splitter_model_validation"))))


def choices_fixture():
    cfg = dict(hidden=32, dropout=.25, weight_decay=.001, lr=.001, batch_size=256, max_epochs=200, patience=15)
    members = [dict(stage="S3", name=f"member{seed}", kind="mlp", feature_group="counter", config=cfg,
                    seed=seed, sha256=str(seed), audit=dict(selected_epochs=3)) for seed in backup.SEEDS]
    choice = dict(stage="S3", name="chosen", kind="mlp", feature_group="counter", config=cfg, seed="ensemble",
                  seeds=list(backup.SEEDS), audit=dict(member_sha256=[m["sha256"] for m in members]))
    lr = dict(stage="S3", name="fixed_lr", kind="logistic", feature_group="counter", config=dict(C=.0003))
    selection = dict(selection_complete=True, choices=dict(S3=dict(replay_candidates=[choice])),
                     complex_gates=[dict(stage="S3", model_name="chosen", logistic_reference="fixed_lr", passed=True)])
    return selection, dict(entries=[lr,*members])


class ProtocolTests(unittest.TestCase):
    def test_frozen_choice_and_corrupt_member_rejection(self):
        selection, manifest = choices_fixture()
        choice, reference, members = backup.frozen_choices(selection, manifest)
        self.assertEqual(reference["config"], dict(C=.0003))
        self.assertEqual([e["seed"] for e in members], list(backup.SEEDS))
        manifest["entries"][-1]["audit"]["selected_epochs"] = 4
        with self.assertRaisesRegex(ValueError, "epoch"):
            backup.frozen_choices(selection, manifest)

    def test_gate_and_configuration_cannot_be_bypassed(self):
        selection, manifest = choices_fixture()
        selection["complex_gates"][0]["passed"] = False
        with self.assertRaisesRegex(ValueError, "gate"):
            backup.frozen_choices(selection, manifest)
        selection["complex_gates"][0]["passed"] = True
        selection["choices"]["S3"]["replay_candidates"][0]["seeds"] = [backup.SEEDS[0]]
        with self.assertRaisesRegex(ValueError, "seeds"):
            backup.frozen_choices(selection, manifest)

    def test_strict_pre_om_leads_and_complete_calendar(self):
        data = dict(primary=["2026-08-02 12:00:00"], ledger=pd.DataFrame(dict(detected_time=[pd.Timestamp("2026-08-02 12:00")])))
        leads = model_scoring.expected_anchors(data,"leads")
        self.assertIn("2026-08-02 11:45:00", leads)
        self.assertIn("2026-08-02 10:45:00", leads)
        self.assertNotIn("2026-08-02 12:00:00",leads)
        self.assertEqual(len(model_scoring.expected_anchors(data,"month")),2976)

    def test_shrunk_or_renamed_full_network_universe_is_not_accepted(self):
        candidates=[dict(object_id="p::S2::a",stage="S2",pon_key="p"),dict(object_id="p::S3::b",stage="S3",pon_key="p")]
        original=dict(n_onus=2,candidate_objects=2,candidate_pons=1)
        expected=backup.universe_definition([0,1],candidates,original)
        with self.assertRaisesRegex(ValueError,"count"):
            backup.universe_definition([0,1],candidates[:1],original)
        changed=copy.deepcopy(candidates)
        changed[1]["object_id"]="another"
        self.assertNotEqual(expected,backup.universe_definition([0,1],changed,original))

    def test_checkpoint_stamps_corruption_and_reuse(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime = load_runtime(LEGACY)
            path, marker = model_scoring._paths(folder,"signature","2026-08-02 12:00")
            runtime.common.atomic_pickle(path,dict(value=1))
            atomic_json(marker,dict(signature="signature",anchor="2026-08-02 12:00:00",cache_stamps=dict(x=1),sha256=digest(path)))
            self.assertEqual(model_scoring.checkpoint(folder,"signature","2026-08-02 12:00",dict(x=1),True),dict(value=1))
            with self.assertRaisesRegex(ValueError,"Cache changed"):
                model_scoring.checkpoint(folder,"signature","2026-08-02 12:00",dict(x=2))
            path.write_bytes(b"broken")
            with self.assertRaisesRegex(ValueError,"Corrupt"):
                model_scoring.checkpoint(folder,"signature","2026-08-02 12:00",dict(x=1))


class NumericalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runtime = load_runtime(LEGACY)
        cls.columns = json.loads((Path(__file__).parent/"test_feature_columns.json").read_text())
        cls.counter = cls.runtime.backend.feature_groups(cls.columns)["counter"]

    def frame(self):
        rng = np.random.default_rng(401)
        frame = pd.DataFrame(rng.normal(size=(80,186)),columns=self.columns)
        frame.loc[::9,self.counter[0]] = np.nan
        frame["is_positive"] = [0,0,0,1]*20
        frame["decision_time"] = pd.Timestamp("2026-07-01")
        return frame

    def test_fit_resume_preserves_model_bytes_and_rejects_changed_contract(self):
        frame = self.frame()
        contract=dict(counter_columns=self.counter, frozen_rows=dict(S3="rows"))
        config=dict(hidden=32,dropout=.25,weight_decay=.001,lr=.001,batch_size=16,fixed_epochs=3)
        with tempfile.TemporaryDirectory() as folder:
            first, audit = backup._save_fit(folder,self.runtime,contract,"seed",frame,"mlp",config,20261010)
            before = digest(Path(folder)/"models/seed.pkl")
            with patch.object(self.runtime.backend,"fit_model", side_effect=AssertionError("completed job refitted")):
                repeated, again = backup._save_fit(folder,self.runtime,contract,"seed",frame,"mlp",config,20261010)
            self.assertEqual(before,digest(Path(folder)/"models/seed.pkl"))
            np.testing.assert_array_equal(first["pipeline"].predict_proba(frame[self.counter]), repeated["pipeline"].predict_proba(frame[self.counter]))
            self.assertEqual(audit["audit"]["selected_epochs"],3)
            self.assertFalse(audit["audit"]["internal_holdout_used"])
            with self.assertRaisesRegex(ValueError,"mismatched"):
                backup._save_fit(folder,self.runtime,dict(contract, changed=True),"seed",frame,"mlp",config,20261010)

    def test_standalone_load_without_parent_inputs_and_chunk_inference(self):
        frame = self.frame()
        members = [self.runtime.backend.fit_model(frame,self.counter,"mlp",dict(hidden=32,dropout=.25,
                    weight_decay=.001,lr=.001,batch_size=16,fixed_epochs=3),seed=seed)[0] for seed in backup.SEEDS]
        lr,_=self.runtime.backend.fit_model(frame,self.counter,"logistic",dict(C=.0003))
        ensemble=dict(pipeline=self.runtime.backend.ProbabilityEnsemble(members),columns=self.counter)
        models=dict(s3_mlp_preaug=dict(S3=ensemble),s3_counter_lr_preaug=dict(S3=lr))
        with tempfile.TemporaryDirectory() as folder:
            out=Path(folder)
            self.runtime.common.atomic_pickle(out/"model_sets.pkl",dict(model_sets=models))
            (out/"runtime").mkdir()
            shutil.copyfile(LEGACY/"model_backends.py",out/"runtime/model_backends.py")
            atomic_json(out/"inference_manifest.json",dict(schema="splitter_next_inference_v1",model_sha256=digest(out/"model_sets.pkl"),
                backend_sha256=digest(out/"runtime/model_backends.py"),runtime_versions=backup._versions(),
                model_stages={k:sorted(v) for k,v in models.items()},columns={k:{s:v["columns"] for s,v in st.items()} for k,st in models.items()}))
            # No source-run, next_contract or training matrix exists in this directory.
            loaded=load(out)
            a=predict(loaded,"s3_mlp_preaug","S3",frame)
            b=np.concatenate([predict(loaded,"s3_mlp_preaug","S3",frame.iloc[i:i+7]) for i in range(0,len(frame),7)])
            np.testing.assert_allclose(a,b,rtol=1e-12,atol=1e-12)
            expected=np.mean([m["pipeline"].predict_proba(frame[self.counter])[:,1] for m in members],axis=0)
            np.testing.assert_allclose(a,expected,rtol=1e-12,atol=1e-12)
            (out/"model_sets.pkl").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError,"artifact changed"):
                load(out)

    def test_exported_package_loads_in_clean_process_after_training_directory_removed(self):
        from run_next_experiments import export_model
        frame=self.frame()
        members=[self.runtime.backend.fit_model(frame,self.counter,"mlp",dict(hidden=32,dropout=.25,
            weight_decay=.001,lr=.001,batch_size=16,fixed_epochs=3),seed=seed)[0] for seed in backup.SEEDS]
        spec=dict(pipeline=self.runtime.backend.ProbabilityEnsemble(members),columns=self.counter)
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            original=root/"original_training_output"
            original.mkdir()
            self.runtime.common.atomic_pickle(original/"model_sets.pkl",dict(model_sets=dict(model=dict(S3=spec))))
            (original/"runtime").mkdir()
            shutil.copyfile(LEGACY/"model_backends.py",original/"runtime/model_backends.py")
            atomic_json(original/"inference_manifest.json",dict(schema="splitter_next_inference_v1",
                model_sha256=digest(original/"model_sets.pkl"),backend_sha256=digest(original/"runtime/model_backends.py"),
                runtime_versions=backup._versions(),model_stages=dict(model=["S3"]),columns=dict(model=dict(S3=self.counter))))
            archive=export_model(original,root/"export.zip")
            clean=root/"clean_inference"
            clean.mkdir()
            with zipfile.ZipFile(archive) as stream:stream.extractall(clean)
            frame.to_csv(clean/"input.csv",index=False)
            expected=predict(load(original),"model","S3",frame)
            shutil.rmtree(original)
            script="import pandas as pd, numpy as np; from load_next_model import load,predict; np.save('scores.npy',predict(load('.'),'model','S3',pd.read_csv('input.csv')))"
            result=subprocess.run([sys.executable,"-B","-c",script],cwd=clean,
                                   env=dict(os.environ,PYTHONPATH=""),capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            np.testing.assert_allclose(np.load(clean/"scores.npy"),expected,rtol=1e-12,atol=1e-12)

    def test_shared_feature_pass_has_same_scores_and_ranks_for_different_blocks(self):
        frame=self.frame().iloc[:20].copy()
        frame["object_id"]=[f"obj{i:03d}" for i in range(len(frame))]
        frame["stage"]="S3"
        frame["affected_observed_24h"]=1
        lr,_=self.runtime.backend.fit_model(self.frame(),self.counter,"logistic",dict(C=.0003))
        models=dict(a=dict(S3=lr),same=dict(S3=lr))
        candidates=frame[["object_id","stage"]].to_dict("records")
        def iterator(offline,present,candidates,batch_size):
            for i in range(0,len(frame),batch_size):
                yield frame.iloc[i:i+batch_size]
        a,_=self.runtime.replay.score_arrays(None,None,candidates,models,batch_size=3,feature_iterator=iterator)
        b,_=self.runtime.replay.score_arrays(None,None,candidates,models,batch_size=100,feature_iterator=iterator)
        for name in a:
            np.testing.assert_allclose(a[name],b[name],rtol=1e-12,atol=1e-12)
            np.testing.assert_array_equal(self.runtime.replay.ordered_ranks(a[name],frame.object_id)[1],
                                          self.runtime.replay.ordered_ranks(b[name],frame.object_id)[1])


if __name__ == "__main__":
    unittest.main()
