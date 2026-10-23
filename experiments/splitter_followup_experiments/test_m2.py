import functools
import json
import pickle
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
LEGACY = Path(os.environ.get("VALIDATION_CODE_DIR", next((str(p) for p in
        (HERE.parent/"splitter_model_validation", HERE.parents[1]/"splitter_model_validation_v1_bundle/splitter_model_validation")
        if (p/"replay_reports.py").is_file()), str(HERE.parent/"splitter_model_validation"))))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(LEGACY))

import replay_reports as replay
from followup_common import atomic_json, digest, value_digest
import models_m2
import scoring_m2
from rank_fusion import all_comparisons, blend, identity_digest, ranks
from runtime_bridge import read_group_window
import inference_m2


class ToyPipeline:
    classes_ = np.asarray([1, 0])

    def __init__(self, reverse=False):
        self.reverse = reverse

    def predict_proba(self, frame):
        p = frame.signal.to_numpy(dtype=float)
        if self.reverse:
            p = 1-p
        return np.column_stack((p, 1-p))


def atomic_pickle(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(pickle.dumps(value, pickle.HIGHEST_PROTOCOL))


def fixture(root):
    candidates = [dict(object_id=f"{stage}-{i}", stage=stage, pon_key=f"p{i}", splitter_core_id=f"c{i}",
                       affected=[i], controls=[(i+1)%3]) for stage in ("S2", "S3") for i in range(3)]
    frame = pd.DataFrame(candidates)[["object_id","stage"]]
    frame["signal"] = [.1,.5,.9,.2,.4,.8]
    frame["affected_observed_24h"] = [1,1,0,1,1,0]
    def iterator(*args, batch_size=2):
        for i in range(0,len(frame),batch_size):
            yield frame.iloc[i:i+batch_size].copy()
    default = dict(pipeline=ToyPipeline(), columns=["signal"])
    reverse = dict(pipeline=ToyPipeline(True), columns=["signal"])
    bases = dict(selected={"S2":default,"S3":default}, s3_counter_lr={"S2":default,"S3":default},
                 s3_mlp={"S2":default,"S3":reverse}, s2_histgb={"S2":reverse,"S3":default})
    ledgers, mapped = [], []
    anchors = ["2026-07-02 12:00:00", "2026-07-03 12:00:00"]
    for i,a in enumerate(anchors):
        stage = "S2" if i==0 else "S3"
        event = dict(event_id=f"E{i}", reference_no=f"R{i}", detected_time=pd.Timestamp(a)+pd.Timedelta(minutes=7),
                     decision_time=pd.Timestamp(a), fault_cluster_id=f"G{i}")
        ledgers.append(event)
        mapped.append(dict(event, stage=stage, object_id=f"{stage}-2"))
    ledgers.append(dict(event_id="unresolved",reference_no="U",detected_time=pd.Timestamp("2026-07-04 01:07"),
                        decision_time=pd.Timestamp("2026-07-04 01:00"),fault_cluster_id="GU"))
    ledger, targets = pd.DataFrame(ledgers), pd.DataFrame(mapped)
    calls = []
    def read(parent, anchor):
        calls.append(str(anchor))
        return np.zeros((3,96)), np.ones((3,96),dtype=np.uint8)
    common = SimpleNamespace(window_status=lambda *a:("ready",[],{"stable":{"stamp":1}}),
                             read_window=read, atomic_pickle=atomic_pickle)
    production = SimpleNamespace(**{name:getattr(replay,name) for name in
                    ("compact_rankings","trajectory_targets","event_metrics","summaries","paired_changes","trajectory_reports","TOP_COLUMNS","TRAJECTORY_COLUMNS")})
    production.score_arrays = functools.partial(replay.score_arrays,feature_iterator=iterator)
    data = dict(runtime=SimpleNamespace(common=common,replay=production), original={"batch_size":2},
                candidates=candidates,base_models=bases,models={name:{"S2":{},"S3":{}} for name in
                    [*bases,"s3_rank_w025","s3_rank_w050","s3_rank_w075"]},
                contract={"source_run":str(root/"source"),"candidate_order_sha256":"order","full_network_universe":{"objects":6,"stage_counts":{"S2":3,"S3":3}}},
                formal_ledger=ledger,formal_mapped=targets,calendar=ledger,calendar_mapped=targets,
                primary=anchors, signature="score-signature",raw_signature="raw-signature",selected=False,selection=None,
                phase="july",month="202607",fit={"model_sha256":"model-hash"})
    return data,calls


class FusionTests(unittest.TestCase):
    def test_object_outside_both_top50_can_win_fusion(self):
        a, b, d, center = list(range(50)), list(range(50,100)), list(range(100,200)), 200
        n=201
        lr,mlp=np.empty(n),np.empty(n)
        lr[a+[center]+d+b]=np.arange(n,0,-1)
        mlp[b+[center]+d+a]=np.arange(n,0,-1)
        ids=[f"O{i:04d}" for i in range(n)]
        self.assertEqual(ranks(lr,ids)[center],51)
        self.assertEqual(ranks(mlp,ids)[center],51)
        self.assertEqual(ranks(blend(lr,mlp,ids,.5,201),ids)[center],1)
        with self.assertRaises(ValueError):
            blend(lr[:100],mlp[:100],ids[:100],.5,201)

    def test_endpoint_identity_ties_and_nonfinite(self):
        a,b=np.asarray([.5,.5,.1]),np.asarray([.1,.8,.4])
        ids=["b","a","c"]
        np.testing.assert_array_equal(blend(a,b,ids,0),a)
        np.testing.assert_array_equal(blend(a,b,ids,1),b)
        self.assertEqual(ranks(a,ids).tolist(),[2,1,3])
        with self.assertRaises(ValueError):blend([np.nan], [1], ["x"], .5)


class PipelineTests(unittest.TestCase):
    def test_control_parity_matches_actual_rows_and_rejects_rank_or_metric_changes(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            data,_=fixture(root)
            with patch.object(scoring_m2,"build_context",return_value=data):
                folder=scoring_m2.execute(root,"july",workers=1)
            choices=dict(champions={s:{"name":"champ_"+s} for s in ("S2","S3")},
                         mlp={"name":"mlp"}, counter_lr_name="counter", histgb={"name":"hgb"})
            contract=dict(data["contract"],choices=choices)
            source=Path(contract["source_run"]);ref=source/"events/july/reference";ref.mkdir(parents=True)
            mapping={("selected",s):"champ_"+s for s in ("S2","S3")}
            mapping.update({("s3_mlp","S3"):"mlp",("s3_counter_lr","S3"):"counter",("s2_histgb","S2"):"hgb"})
            rows=pd.read_csv(folder/"top50.csv.gz")
            rows["alias"]=[mapping.get((n,s)) for n,s in zip(rows.model_name,rows.stage)]
            rows=rows[rows.alias.notna()].copy();rows["model_name"]=rows.pop("alias")
            rows.to_csv(ref/"top50.csv.gz",index=False)
            atomic_json(ref/"score_audit.json",{"complete":True})
            atomic_json(source/"july_latest.json",{"directory":str(ref),"signature":"reference"})
            with patch.object(models_m2,"load_contract",return_value=contract):
                report=scoring_m2.verify_controls(root,"july")
                self.assertTrue(report["complete"])
                self.assertEqual(report["max_absolute_score_difference"],0)
                self.assertEqual(len(report["anchors"]),2)
                rows.loc[0,"rank"]=999
                rows.to_csv(ref/"top50.csv.gz",index=False)
                with self.assertRaises(AssertionError):scoring_m2.verify_controls(root,"july")
            (folder/"event_metrics.csv").write_text((folder/"event_metrics.csv").read_text()+"\n")
            with patch.object(models_m2,"load_phase",return_value=({},data["fit"])):
                with self.assertRaisesRegex(ValueError,"Changed scored export"):
                    scoring_m2._event_metrics(root,"july")

    def test_production_ranking_summary_resume_full_scores_and_partial_status(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            data,calls=fixture(root)
            with patch.object(scoring_m2,"build_context",return_value=data):
                folder=scoring_m2.execute(root,"july",workers=1,limit_anchors=1)
                self.assertFalse(json.loads((folder/"score_audit.json").read_text())["complete"])
                self.assertEqual(len(calls),1)
                folder=scoring_m2.execute(root,"july",workers=1)
                self.assertEqual(len(calls),2)
                self.assertTrue(json.loads((folder/"score_audit.json").read_text())["complete"])
                top=pd.read_csv(folder/"top50.csv.gz")
                self.assertTrue(pd.to_datetime(top.latest_allowed_sample_time).lt(pd.to_datetime(top.decision_time)).all())
                self.assertEqual(set(top.model_name),set(data["models"]))
                original=top.copy()
                scoring_m2.execute(root,"july",workers=1)
                self.assertEqual(len(calls),2)
                pd.testing.assert_frame_equal(original,pd.read_csv(folder/"top50.csv.gz"))
                metrics=pd.read_csv(folder/"event_metrics.csv")
                self.assertIn("unresolved",set(metrics.event_id))
                self.assertFalse(metrics[metrics.event_id.eq("unresolved")].any_hit_top50.any())
                # A new derived signature reuses full scores, never pretends they were freshly calculated.
                second=dict(data,signature="different-derived-signature")
                with patch.object(scoring_m2,"build_context",return_value=second):
                    derived=scoring_m2.execute(root,"july",workers=1)
                    manifest=pd.read_csv(derived/"replay_manifest.csv")
                    self.assertTrue(manifest.full_scores_reused.all())
                self.assertEqual(len(calls),2)
                with self.assertRaises(ValueError):
                    scoring_m2._proof(root,data,data["primary"][0],{"changed":{}})
                path,_=scoring_m2._files(root,data,data["primary"][0],True)
                path.write_bytes(b"corrupt")
                with self.assertRaises(ValueError):
                    scoring_m2._proof(root,data,data["primary"][0],{"stable":{"stamp":1}},True)

    def test_subset_read_causality_missing_window_and_negative_counter(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t); stamps={}
            for day in ("2026-08-01","2026-08-02"):
                p=root/day;p.mkdir()
                a=np.arange(3*96,dtype=float).reshape(3,96)
                a[2,95]=-7
                np.save(p/"offline.npy",a);np.save(p/"present.npy",np.ones((3,96),dtype=np.uint8))
                stamps[day]={"folder":str(p)}
            common=SimpleNamespace(window_status=lambda *a:("ready",[],stamps))
            data=dict(runtime=SimpleNamespace(common=common),source_run="unused",original={"n_onus":3})
            groups=[dict(object_id="G",affected=[2],controls=[0])]
            before,_,compact,_=read_group_window(data,"2026-08-02 00:15",groups)
            self.assertIn(-7,before)
            self.assertEqual(groups[0]["affected"],[2])
            self.assertEqual(compact[0]["affected"],[1])
            p=root/"2026-08-02/offline.npy"
            changed=np.load(p);changed[:,1:]=999999;np.save(p,changed)
            after,*_=read_group_window(data,"2026-08-02 00:15",groups)
            np.testing.assert_array_equal(before,after)
            common.window_status=lambda *a:("missing_window",["missing slot"],{})
            with self.assertRaises(ValueError):read_group_window(data,"2026-08-02 00:15",groups)

    def test_selection_never_reads_august_and_keeps_baseline_on_tie(self):
        def metrics(output,phase):
            self.assertIn(phase,("march","april","july"))
            rows=[]
            for stage in ("S2","S3"):
                for name in ("selected","s2_histgb","s3_rank_w025","s3_rank_w050","s3_rank_w075","s3_mlp"):
                    rows.append(dict(model_name=name,stage=stage,board="all_objects",event_id="e",
                                     any_hit_top50=True,all_mapped_hit_top50=True,any_hit_top10=True))
            return pd.DataFrame(rows),{"frozen":phase}
        with tempfile.TemporaryDirectory() as t,patch.object(models_m2,"load_contract",return_value={"v":1}),patch.object(scoring_m2,"_event_metrics",side_effect=metrics):
            result=scoring_m2.select(Path(t))
            self.assertEqual(result["choices"]["S3"]["weight"],0)
            self.assertFalse(result["choices"]["S2"]["use_histgb"])
            self.assertFalse(result["needs_new_month_replay"])
            self.assertEqual(scoring_m2.load_selection(Path(t)),result)
            result["choices"]["S3"]["weight"]=.75
            atomic_json(Path(t)/"selection_audit.json",result)
            with self.assertRaises(ValueError):scoring_m2.load_selection(Path(t))


class IndependentInferenceTests(unittest.TestCase):
    def test_export_load_without_parent_or_training_and_complete_universe_guard(self):
        from sklearn.linear_model import LogisticRegression
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)/"run";folder=root/"models/preaug";folder.mkdir(parents=True)
            backend=root/"runtime/model_backends.py";backend.parent.mkdir()
            shutil.copyfile(LEGACY/"model_backends.py",backend)
            frame=pd.DataFrame(dict(object_id=["a","b","c","d"],stage=["S2","S2","S3","S3"],x=[0.,1.,0.,1.]))
            frame["decision_time"]="2026-08-02 12:00:00"
            frame["latest_allowed_sample_time"]="2026-08-02 11:45:00"
            model=LogisticRegression().fit(frame[["x"]],[0,1,0,1])
            spec=dict(pipeline=model,columns=["x"])
            base={name:{"S2":spec,"S3":spec} for name in ("selected","s3_mlp","s3_counter_lr","s2_histgb")}
            bundle=dict(schema="splitter_followup_inference_v1",phase="preaug",model_sets=base,
                        universe={"objects":4,"stage_counts":{"S2":2,"S3":2}},score_identity_sha256=identity_digest(frame.to_dict("records")),
                        runtime_versions=models_m2.versions())
            atomic_pickle(folder/"model_sets.pkl",bundle)
            atomic_json(folder/"fit_audit.json",dict(complete=True,runtime_versions=models_m2.versions(),
                        model_sha256=digest(folder/"model_sets.pkl"),backend_sha256=digest(backend)))
            (folder/"training_audit.csv").write_text("complete\nTrue\n")
            for name in inference_m2.CODE_FILES:
                shutil.copyfile(HERE/name,root/name)
            manifest={str(p.relative_to(root)):dict(bytes=p.stat().st_size,sha256=digest(p))
                      for p in root.rglob("*") if p.is_file()}
            atomic_json(root/"MODEL_MANIFEST.json",manifest)
            loaded=inference_m2.load(root)
            expected=inference_m2.predict_full(loaded,frame)
            with self.assertRaises(ValueError):inference_m2.predict_full(loaded,frame.iloc[:2])
            mixed=frame.copy();mixed.loc[0,"decision_time"]="2026-08-02 12:15:00"
            with self.assertRaises(ValueError):inference_m2.predict_full(loaded,mixed)
            archive=inference_m2.export(root)
            import zipfile
            extracted=Path(t)/"independent"
            with zipfile.ZipFile(archive) as z:z.extractall(extracted)
            frame.to_csv(Path(t)/"features.csv",index=False)
            shutil.rmtree(root)
            source="import sys,pandas as pd;sys.path.insert(0,sys.argv[1]);import inference_m2 as m;b=m.load(sys.argv[1]);x=pd.read_csv(sys.argv[2]);print(len(m.predict_full(b,x)))"
            proc=subprocess.run([sys.executable,"-B","-c",source,str(extracted),str(Path(t)/"features.csv")],capture_output=True,text=True)
            self.assertEqual(proc.returncode,0,proc.stderr)
            self.assertEqual(proc.stdout.strip(),"7")
            (extracted/"rank_fusion.py").write_text((extracted/"rank_fusion.py").read_text()+"\n# changed\n")
            with self.assertRaises(ValueError):inference_m2.load(extracted)
            self.assertEqual(set(expected),set(base)|{"s3_rank_w025","s3_rank_w050","s3_rank_w075"})


if __name__=="__main__":unittest.main()
