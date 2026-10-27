"""Portable integration tests; synthetic caches/labels, real sklearn estimators."""
from __future__ import annotations

import hashlib
import pickle
import subprocess
import sys
import zipfile
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import contract_features as f
import contract_io as io
import contract_training as training
import contract_replay as replay
import run_feature_contract as cli
from contract_inference import score_arrays


class Backend:
    bad_convergence = False
    def balanced_weights(self, labels):
        counts = {k:int((labels == k).sum()) for k in (0,1)}
        cw = {k:len(labels)/(2*counts[k]) for k in counts}
        return cw, np.asarray([cw[int(x)] for x in labels])
    def _array_digest(self, weights):
        return hashlib.sha256(weights.tobytes()).hexdigest()
    def fit_model(self, frame, columns, kind, config, **kwargs):
        pipe = Pipeline([('imputer',SimpleImputer(strategy='median',add_indicator=True)),
            ('scaler',StandardScaler()),('model',LogisticRegression(C=config['C'],class_weight='balanced',max_iter=5000))])
        pipe.fit(frame[columns],frame.is_positive)
        _,weights = self.balanced_weights(frame.is_positive.to_numpy(dtype=int))
        return dict(pipeline=pipe,columns=columns,kind=kind),dict(converged=not self.bad_convergence,
            effective_weights_sha256=self._array_digest(weights),stop_reason='optimizer_convergence',
            stopping=dict(max_iter=5000),regularization=dict(C=config['C']))


class Fixture:
    def __init__(self, root):
        self.root=Path(root)
        self.anchor=pd.Timestamp('2026-01-10 12:00')
        self.groups=[dict(object_id=f'{stage}/{i}',stage=stage,pon_key='P1',splitter_core_id=f'G{i}',
                         affected=[i],controls=[(i+1)%24],control_basis='fixture')
                     for stage in ('S2','S3') for i in range(12)]
        rng=np.random.default_rng(11)
        self.offline=np.abs(rng.normal(10,2,(24,96))).astype('float64')
        self.present=np.ones((24,96),dtype=np.uint8)
        self.offline[0,:72]=np.nan # present but no valid baseline; never zero-filled
        frame=list(f.iter_feature_sets(self.offline,self.present,self.groups))[0]['A']
        for c,v in dict(decision_time=self.anchor,data_month='202601',detected_max=self.anchor+pd.Timedelta(minutes=7),weight=1.).items():
            frame[c]=v
        frame['sample_id']=['sample/'+x for x in frame.object_id]
        frame['is_positive']=[int(int(x.split('/')[1])>=6) for x in frame.object_id]
        self.frames={s:frame.loc[frame.stage.eq(s)].reset_index(drop=True) for s in ('S2','S3')}
        self.stamps={'2026-01-10':dict(signature='original-cache-content')}
        self.available=True
        self.reads=0
        self.backend=Backend()
        legacy=self.root/'legacy';legacy.mkdir()
        (legacy/'model_backends.py').write_text('# backend fixture\n')
        self.c=dict(source_run=str(self.root/'source'),legacy_dir=str(legacy),batch_size=4,seed=20261010,max_iter=5000,tol=1e-4,
                    champions={s:dict(config={'C':.001}) for s in self.frames})
        common=SimpleNamespace(load_training_rows=self.rows,window_status=self.status)
        rt=SimpleNamespace(common=common,backend=self.backend,benchmark=SimpleNamespace(_rows_signature=training.frame_digest))
        self.data=dict(contract=self.c,runtime=rt,training_candidates=self.groups,
                       bridge=SimpleNamespace(read_group_window=self.read_window))
        self.controls={}
        for stage,frame in self.frames.items():
            self.controls[stage]=self.backend.fit_model(frame,f.columns_for(stage,'A'),'logistic',dict(C=.001))
    def use_interleaved_source(self):
        orders=dict(S2=f.columns_for('S2','A'),
            S3=[prefix+'__'+key for key in f.BASE_KEYS for prefix in ('affected','peer','contrast')])
        self.c['feature_schema']=f.schema_manifest(orders)
        self.c['model_input_columns']=self.c['feature_schema']['model_input_columns']
        for stage,frame in self.frames.items():
            self.controls[stage]=self.backend.fit_model(frame,orders[stage],'logistic',dict(C=.001))

    def rows(self, output, phase, stage):
        return self.frames[stage].copy()
    def status(self, output, anchor):
        return ('ready' if self.available else 'missing_window'),([] if self.available else ['missing raw slot']),self.stamps
    def read_window(self,data,anchor,groups):
        self.reads+=1
        return self.offline,self.present,groups,self.stamps
    def control(self,data,phase,stage):
        spec,audit=self.controls[stage]
        return dict(spec),dict(audit,source_training_rows_sha256=training.frame_digest(self.frames[stage]))


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.x=Fixture(self.temp.name)
        self.output=Path(self.temp.name)/'new_experiment'
        for target,value in [('context',lambda *a,**k:self.x.data),('load_contract',lambda *a:self.x.c),
                             ('load_control',self.x.control)]:
            p=patch.object(io,target,value);p.start();self.addCleanup(p.stop)
    def test_frozen_samples_train_load_and_resume_with_same_scores(self):
        bank=training.prepare_training_bank(self.output)
        self.assertEqual(bank['unique_rows'],24)
        self.assertEqual(self.x.reads,1) # all folds/A-D share this one window
        training.prepare_training_bank(self.output)
        self.assertEqual(self.x.reads,1)
        audit=training.fit_phase(self.output,'july')
        models,_=training.load_phase(self.output,'july')
        for stage in ('S2','S3'):
            self.assertEqual(len({r['sample_manifest_sha256'] for r in audit['fits'] if r['stage']==stage}),1)
        scores,observed=score_arrays(self.x.offline,self.x.present,self.x.groups,models,batch_size=3)
        again=training.fit_phase(self.output,'july')
        restored,_=training.load_phase(self.output,'july')
        other,_=score_arrays(self.x.offline,self.x.present,self.x.groups,restored,batch_size=20)
        self.assertEqual(audit['model_sha256'],again['model_sha256'])
        for v in f.VARIANTS:
            np.testing.assert_allclose(scores[v],other[v],rtol=0,atol=1e-15)
        self.assertTrue((observed==1).all())
        model=self.output/'models/july/models.pkl'
        model.write_bytes(model.read_bytes()+b'corruption')
        with self.assertRaisesRegex(ValueError,'overwritten'):
            training.load_phase(self.output,'july')
    def test_independent_package_loads_in_fresh_process_without_old_engines(self):
        self.x.use_interleaved_source()
        self.x.data.update(candidates=self.x.groups,keys=[str(i) for i in range(24)])
        self.x.c.update(feature_schema=self.x.c["feature_schema"],
            candidate_membership_sha256=io.value_digest([io.membership(g) for g in self.x.groups]),
            keys_sha256=io.value_digest(self.x.data['keys']))
        training.prepare_training_bank(self.output)
        training.fit_phase(self.output,'july')
        package=cli.export_models(self.output,'july')
        unpack=self.output/'standalone'
        with zipfile.ZipFile(package) as archive:
            archive.extractall(unpack)
        np.save(unpack/'fixture_offline.npy',self.x.offline)
        np.save(unpack/'fixture_present.npy',self.x.present)
        script="import sys;sys.path.insert(0,sys.argv[1]);from contract_inference import load_package,predict_window;import numpy as np;from pathlib import Path;p=Path(sys.argv[1]);q=load_package(p);s,o=predict_window(q,np.load(p/'fixture_offline.npy'),np.load(p/'fixture_present.npy'));assert len(s)==4 and all(np.isfinite(a).all() for a in s.values());print('independent inference passed')"
        result=subprocess.run([sys.executable,'-I','-B','-c',script,str(unpack)],capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertIn('independent inference passed',result.stdout)

    def test_legacy_interleaved_training_resume_preserves_original_A_predictions(self):
        self.x.use_interleaved_source()
        training.prepare_training_bank(self.output)
        training.fit_phase(self.output,'july')
        models,_=training.load_phase(self.output,'july')
        scores,_=score_arrays(self.x.offline,self.x.present,self.x.groups,models)
        for stage,old in self.x.controls.items():
            oldspec,_=old
            expected_columns=self.x.c['model_input_columns'][stage]['A']
            for v in f.VARIANTS:
                self.assertEqual(models[v][stage]['columns'],self.x.c['model_input_columns'][stage][v])
            frame=self.x.frames[stage]
            expected=oldspec['pipeline'].predict_proba(frame[expected_columns])[:,1]
            mask=np.asarray([g['stage']==stage for g in self.x.groups])
            np.testing.assert_array_equal(scores['A'][mask],expected)
            np.testing.assert_array_equal(models['A'][stage]['pipeline'].named_steps['model'].coef_,
                                          oldspec['pipeline'].named_steps['model'].coef_)
        self.assertEqual(training.fit_phase(self.output,'july')['model_sha256'],
                         training.load_phase(self.output,'july')[1]['model_sha256'])

    def test_missing_window_never_drops_frozen_rows(self):
        self.x.available=False
        with self.assertRaisesRegex(ValueError,'No samples dropped'):
            training.prepare_training_bank(self.output)
        self.assertFalse((self.output/'training_bank_audit.json').exists())
        self.assertTrue((self.output/'training_window_audit.csv').exists())
    def test_mismatched_original_A_blocks_bank(self):
        self.x.frames['S2'].loc[0,f.BASE_COLUMNS[0]]+=.1
        with self.assertRaisesRegex(ValueError,'Recomputed A differs'):
            training.prepare_training_bank(self.output)
        self.assertFalse((self.output/'training_bank_audit.json').exists())
    def test_nonconverged_models_cannot_publish(self):
        training.prepare_training_bank(self.output)
        self.x.backend.bad_convergence=True
        with self.assertRaisesRegex(ValueError,'Nonconverged'):
            training.fit_phase(self.output,'july')
        self.assertFalse((self.output/'models/july/fit_audit.json').exists())
    def test_cache_change_invalidates_reuse(self):
        training.prepare_training_bank(self.output)
        self.x.stamps={'2026-01-10':dict(signature='changed-cache-content')}
        with self.assertRaisesRegex(ValueError,'cache changed'):
            training.prepare_training_bank(self.output)
    def test_source_row_drop_is_detected(self):
        training.prepare_training_bank(self.output)
        self.x.frames['S2']=self.x.frames['S2'].iloc[1:].reset_index(drop=True)
        with self.assertRaisesRegex(ValueError,'samples changed'):
            training.fit_phase(self.output,'july')
    def test_new_fold_cannot_change_same_sample_metadata(self):
        original=self.x.data['runtime'].common.load_training_rows
        def changed(output,phase,stage):
            frame=original(output,phase,stage)
            if phase=='july':
                frame.loc[0,'weight']=2.
            return frame
        self.x.data['runtime'].common.load_training_rows=changed
        with self.assertRaisesRegex(ValueError,'weights'):
            training.prepare_training_bank(self.output)


class SelectionTests(unittest.TestCase):
    def metrics(self):
        parts={}
        for phase in ('march','april','july'):
            records=[]
            for stage in ('S2','S3'):
                for v in f.VARIANTS:
                    for i in range(3):
                        hit=i<1 if v in ('A','C','D') else i<2
                        records.append(dict(event_id=str(i),stage=stage,board='all_objects',model_name=v,
                            any_hit_top50=hit,all_mapped_hit_top50=hit,any_hit_top10=hit))
            parts[phase]=pd.DataFrame(records)
        return parts
    def test_selection_uses_two_complete_rolling_and_july_only(self):
        metrics=self.metrics()
        report=replay.selection_report(metrics,'contract',{})
        self.assertEqual(report['choices'],dict(S2='B',S3='B'))
        metrics['preaug']=metrics['july']
        with self.assertRaisesRegex(ValueError,'August'):
            replay.selection_report(metrics,'contract',{})
    def test_exact_tie_keeps_A_and_loss_blocks_promotion(self):
        metrics=self.metrics()
        for phase,frame in metrics.items():
            frame.loc[frame.model_name.eq('B'),['any_hit_top50','all_mapped_hit_top50','any_hit_top10']]=False
        report=replay.selection_report(metrics,'contract',{})
        self.assertEqual(report['choices'],dict(S2='A',S3='A'))
    def test_unpaired_event_denominator_blocks_selection(self):
        metrics=self.metrics()
        metrics['july']=metrics['july'].drop(metrics['july'].loc[metrics['july'].model_name.eq('B')].index[0])
        with self.assertRaisesRegex(ValueError,'denominators'):
            replay.selection_report(metrics,'contract',{})
    def test_changed_checkpoint_never_reused(self):
        with tempfile.TemporaryDirectory() as folder:
            data=dict(signature='signature')
            path,marker=replay._paths(folder,data,'2026-07-01 00:00:00')
            io.atomic_pickle(path,{'ranks':[1]})
            io.atomic_json(marker,dict(signature='signature',anchor='2026-07-01 00:00:00',cache_stamps={'cache':'old'},sha256=io.digest(path)))
            with self.assertRaisesRegex(ValueError,'cache changed'):
                replay.proof(folder,data,'2026-07-01 00:00:00',{'cache':'new'})
    def test_selection_rechecks_current_primary_cache(self):
        with tempfile.TemporaryDirectory() as root:
            folder=Path(root)/'scores';folder.mkdir()
            frame=self.metrics()['july']
            io.atomic_csv(folder/'event_metrics.csv',frame)
            io.atomic_json(folder/'score_audit.json',dict(signature='s',model_sha256='m',complete=True,
                export_hashes={'event_metrics.csv':io.digest(folder/'event_metrics.csv')}))
            io.atomic_json(Path(root)/'july_events_latest.json',dict(directory=str(folder)))
            data=dict(signature='s',fit={'model_sha256':'m'},primary=['2026-07-01 12:00:00'],contract={'source_run':'s'},
                runtime=SimpleNamespace(common=SimpleNamespace(window_status=lambda *a:('missing_window',[],{}))))
            with patch.object(replay,'build_context',lambda *a:data):
                with self.assertRaisesRegex(ValueError,'no longer valid'):
                    replay.read_metrics(root,'july')
    def test_first_prepare_rejects_existing_nonempty_output(self):
        with tempfile.TemporaryDirectory() as root:
            out=Path(root)/'old_optimizer';out.mkdir();(out/'old_model.pkl').write_bytes(b'old')
            with self.assertRaisesRegex(ValueError,'empty independent'):
                io.prepare(out,'source','m1','legacy','next','followup')
            self.assertEqual((out/'old_model.pkl').read_bytes(),b'old')
    def test_readonly_roots_are_protected(self):
        with self.assertRaisesRegex(ValueError,'separate'):
            io.protect_output('/tmp/original_optimizer','/tmp/original_optimizer/new')

    def test_nearest_preOM_anchor_is_strict_and_leads_are_distinct(self):
        data=dict(formal_ledger=pd.DataFrame(dict(detected_time=[pd.Timestamp('2026-07-09 12:00')])))
        anchors=replay.expected_anchors(data,'leads')
        self.assertIn('2026-07-09 11:45:00',anchors)
        self.assertNotIn('2026-07-09 12:00:00',anchors)
        self.assertEqual(len(anchors),8)


if __name__=='__main__':
    unittest.main()
