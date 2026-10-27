"""Regression: source S3 uses the old key-interleaved 186-column order."""
import hashlib
import json
import pickle
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import contract_features as f
import contract_io as io
from contract_inference import validate_spec_columns
from test_contract_pipeline import Fixture


def old_columns():
    return [prefix+'__'+key for key in f.BASE_KEYS for prefix in ('affected','peer','contrast')]


def column_digest(columns):
    return hashlib.sha256(json.dumps(columns,ensure_ascii=False).encode()).hexdigest()


class ColumnOrderTests(unittest.TestCase):
    def test_source_order_matches_recorded_champion_audit_hash(self):
        # Both original review ZIPs contain this exact source-column hash.
        self.assertEqual(column_digest(old_columns()),
            'd2a4357cc087edc99c713cb80f27b76bd36688e47a7911304da5f6aaed6efe7e')
        self.assertEqual(set(old_columns()),set(f.BASE_COLUMNS))
        self.assertNotEqual(old_columns(),list(f.BASE_COLUMNS))
    def test_resolved_schema_preserves_source_order_for_all_variants(self):
        orders={'S2':f.columns_for('S2','A'),'S3':old_columns()}
        manifest=f.schema_manifest(orders)
        self.assertEqual(manifest['base_columns'],list(f.BASE_COLUMNS)) # extractor stays unchanged
        self.assertEqual(manifest['model_input_order_source'],'frozen_source_control')
        for v in f.VARIANTS:
            columns=f.columns_for('S3',v,old_columns())
            self.assertEqual(columns[:186],old_columns())
            self.assertEqual(columns[186:],list(f.QUALITY_COLUMNS) if v in ('C','D') else [])
            self.assertEqual(manifest['model_input_columns']['S3'][v],columns)
    def test_missing_extra_or_duplicate_columns_remain_errors(self):
        for columns,reason in ((old_columns()[:-1],'feature set differs'),
            (old_columns()+['unrecognized'],'feature set differs'),
            (old_columns()[:-1]+[old_columns()[0]],'Duplicate')):
            with self.subTest(reason=reason):
                with self.assertRaisesRegex(ValueError,reason):
                    f.columns_for('S3','A',columns)
    def test_relabeling_pipeline_order_remains_an_error(self):
        pipeline=SimpleNamespace(feature_names_in_=np.asarray(old_columns()),n_features_in_=186)
        spec=dict(columns=list(f.BASE_COLUMNS),pipeline=pipeline)
        with self.assertRaisesRegex(ValueError,'feature_names_in_'):
            validate_spec_columns(spec,'S3')
        spec['columns']=old_columns()
        proof=validate_spec_columns(spec,'S3',old_columns(),dict(columns_sha256=column_digest(old_columns())))
        self.assertTrue(proof['differs_from_extractor_order'])
        self.assertTrue(proof['pipeline_feature_names_checked'])
        with self.assertRaisesRegex(ValueError,'Training audit column hash'):
            validate_spec_columns(spec,'S3',old_columns(),dict(columns_sha256=column_digest(list(f.BASE_COLUMNS))))
    def test_no_feature_name_attribute_uses_verified_audit_hash(self):
        spec=dict(columns=old_columns(),pipeline=SimpleNamespace(n_features_in_=186))
        with self.assertRaisesRegex(ValueError,'Cannot prove'):
            validate_spec_columns(spec,'S3')
        proof=validate_spec_columns(spec,'S3',source_audit=dict(columns_sha256=column_digest(old_columns())))
        spec['input_columns_sha256']=proof['columns_sha256']
        self.assertTrue(validate_spec_columns(spec,'S3')['training_audit_hash_checked'])


class PrepareSourceOrderTests(unittest.TestCase):
    def prepare_fixture(self, folder):
        x=Fixture(folder);x.use_interleaved_source()
        root=Path(folder)
        paths={k:root/k for k in ('source_run','m1_run','engine','original_source','next','followup')}
        for p in paths.values():
            p.mkdir()
        scope=paths['original_source']/'training_candidates.pkl'
        scope.write_bytes(pickle.dumps(x.groups))
        (paths['engine']/'feature_engine.py').write_text('# fixture engine\n')
        source=paths['source_run'];m1=paths['m1_run']
        for name in ('experiment_contract.json','models_preaug.pkl','samples/sample_audit.json','samples/training_rows.pkl.gz'):
            p=source/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b'fixture input')
        for name in ('next_contract.json','fit_audit.json','model_sets.pkl'):
            (m1/name).write_bytes(b'fixture m1 input')
        champions={s:dict(name='lr_'+s,config=dict(C=.001),kind='logistic',
                         feature_group='affected' if s=='S2' else 'availability') for s in ('S2','S3')}
        io.atomic_json(source/'selection_audit.json',dict(selection_complete=True,
            choices={s:dict(champion=e) for s,e in champions.items()}))
        hashes={s:x.data['runtime'].benchmark._rows_signature(frame) for s,frame in x.frames.items()}
        fits=[]
        for phase in io.PHASES[:-1]:
            entries=[]
            for stage in ('S2','S3'):
                old,audit=x.controls[stage]
                spec=dict(old,training_phase=phase,training_rows_sha256=hashes[stage])
                audit=dict(audit,columns_sha256=column_digest(spec['columns']))
                path=source/'models'/phase/(stage+'.pkl')
                io.atomic_pickle(path,spec)
                entries.append(dict(stage=stage,name=champions[stage]['name'],path=str(path),sha256=io.digest(path),audit=audit))
            io.atomic_json(source/'models'/phase/'manifest.json',dict(complete=True,entries=entries,training_rows_sha256=hashes))
        for stage,(spec,audit) in x.controls.items():
            fits.append(dict(audit,columns_sha256=column_digest(spec['columns']),stage=stage,name=champions[stage]['name']))
        io.atomic_json(source/'refit_audit.json',dict(complete=True,fits=fits))
        x.data.update(original=dict(source=str(paths['original_source']),engine_dir=str(paths['engine']),n_onus=24),
            candidates=x.groups,keys=[str(i) for i in range(24)],ledger=x.frames['S2'].copy(),
            models={'selected_preaug':{s:spec for s,(spec,_) in x.controls.items()}},
            fit=dict(complete=True,model_sha256=io.digest(m1/'model_sets.pkl'),training_rows_sha256=hashes))
        x.data['runtime'].common.code_hashes=lambda:io.code_hashes(x.c['legacy_dir'])
        bridge=SimpleNamespace(server_context=lambda *a:x.data)
        return x,paths,scope,bridge
    def test_prepare_and_load_control_keep_interleaved_source_order(self):
        with tempfile.TemporaryDirectory() as folder:
            x,p,scope,bridge=self.prepare_fixture(folder)
            output=Path(folder)/'fresh'
            with patch.object(io,'load_bridge',lambda *a:bridge),patch.object(io,'training_scope',lambda *a:(x.groups,scope)),\
                 patch.object(io,'engine_files',lambda *a:{str(p['engine']/'feature_engine.py'):io.digest(p['engine']/'feature_engine.py')}):
                contract=io.prepare(output,p['source_run'],p['m1_run'],x.c['legacy_dir'],p['next'],p['followup'])
                self.assertEqual(contract['model_input_columns']['S3']['A'],old_columns())
                self.assertTrue(contract['source_column_audits']['march']['S3']['differs_from_extractor_order'])
                x.data['contract']=contract
                for phase in io.PHASES:
                    spec,_=io.load_control(x.data,phase,'S3')
                    self.assertEqual(spec['columns'],old_columns())
            self.assertTrue((output/'feature_contract.json').is_file())
    def test_prepare_still_rejects_metadata_pipeline_order_mismatch(self):
        with tempfile.TemporaryDirectory() as folder:
            x,p,scope,bridge=self.prepare_fixture(folder)
            path=p['source_run']/'models/march/S3.pkl'
            with path.open('rb') as stream:
                spec=pickle.load(stream)
            spec['columns']=list(f.BASE_COLUMNS) # the dangerous old superficial fix
            io.atomic_pickle(path,spec)
            manifest=io.read_json(path.parent/'manifest.json')
            for entry in manifest['entries']:
                if entry['stage']=='S3':
                    entry['sha256']=io.digest(path)
            io.atomic_json(path.parent/'manifest.json',manifest)
            with patch.object(io,'load_bridge',lambda *a:bridge),patch.object(io,'training_scope',lambda *a:(x.groups,scope)),\
                 patch.object(io,'engine_files',lambda *a:{}):
                with self.assertRaisesRegex(ValueError,'feature_names_in_'):
                    io.prepare(Path(folder)/'fresh',p['source_run'],p['m1_run'],x.c['legacy_dir'],p['next'],p['followup'])


if __name__=='__main__':
    unittest.main()
