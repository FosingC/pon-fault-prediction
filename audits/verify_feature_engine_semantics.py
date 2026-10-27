"""Bounded synthetic verification of reviewed arithmetic/cache-reader functions.

Never imports submitted modules, loads models, calls APIs, or reads real raw/cache data.
"""
from pathlib import Path
import ast
import argparse
from datetime import datetime, timezone
import hashlib
import json
import tempfile
import uuid
import warnings
import numpy as np
import pandas as pd

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--engine-dir', type=Path, default=Path.cwd())
parser.add_argument('--full-network-eval', type=Path)
parser.add_argument('--feature-engine', type=Path)
parser.add_argument('--constants-file', type=Path)
parser.add_argument('--output', type=Path, help='New output directory; existing directories are refused.')
args = parser.parse_args()
engine = args.engine_dir.resolve()
FULL = (args.full_network_eval or engine/'full_network_eval.py').resolve()
FAST = (args.feature_engine or engine/'feature_engine.py').resolve()
VENDOR = (args.constants_file or engine/'vendor/current_risk_ranking.py').resolve()
for source in (FULL, FAST, VENDOR):
    if not source.is_file():
        parser.error('Source file not found: '+str(source))
stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
OUT = (args.output or Path.cwd()/('feature_engine_semantics_'+stamp+'_'+uuid.uuid4().hex[:8])).resolve()
if OUT.exists():
    parser.error('Output already exists; choose a new directory: '+str(OUT))
OUT.mkdir(parents=True, exist_ok=False)

def selected_functions(path, names, namespace):
    tree = ast.parse(path.read_text(encoding='utf-8-sig'))
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in nodes} == set(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)

tree = ast.parse(VENDOR.read_text(encoding='utf-8-sig'))
constants = {}
for node in tree.body:
    if isinstance(node, ast.Assign):
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id in {'CURRENT_BANDS','AVAILABILITY_SIGNALS','STATS'}:
                constants[target.id] = ast.literal_eval(node.value)
assert len(constants) == 3
env = dict(np=np, pd=pd, warnings=warnings, Path=Path, json=json, subprocess=None,
           OFFLINE='pmp_gpon_nni_offline_times', **constants)
env['RAW_COLUMNS'] = ['system_name','gpon_uni_onu','gpon_uni_port',env['OFFLINE']]
selected_functions(FULL, ['require','baseline_once','cohort_features','feature_row','window','read_raw_snapshot'], env)
keys = tuple(env['cohort_features'](np.empty((0,96)),np.empty((0,96)),[]))
env['FEATURE_KEYS'] = keys
env['FEATURE_COLUMNS'] = tuple(p+k for p in ('affected__','peer__','contrast__') for k in keys)
selected_functions(FAST, ['_padded_features','group_features','iter_features'], env)
assert len(keys) == 62 and len(env['FEATURE_COLUMNS']) == 186
checks = []

def row(offline, present):
    candidate = dict(object_id='P::S2::X',pon_key='P',stage='S2',splitter_core_id='X',
                     control_basis='synthetic',affected=np.arange(len(offline),dtype=np.int32),controls=[])
    return next(env['iter_features'](offline,present,[candidate])).iloc[0]

values = np.broadcast_to(np.arange(96,dtype=float),(2,96)).copy()
baseline = env['baseline_once'](values,chunk_rows=1)
assert np.array_equal(baseline,[35.5,35.5])
values[:,72:] = 999999
assert np.array_equal(env['baseline_once'](values),baseline)
checks.append(dict(name='baseline_first_72_median_excludes_last_24', baseline=35.5,
                   times='T-24h through T-6h15m, 72 slots'))
outlier = np.full((1,96),100.0)
outlier[0,71] = 1e9
assert env['baseline_once'](outlier)[0] == 100

values = np.full((2,96),np.nan)
values[0,71] = 100
values[:,73:] = 110
baseline = env['baseline_once'](values)
assert baseline[0] == 100 and np.isnan(baseline[1])
checks.append(dict(name='single_baseline_sample_accepted_and_empty_baseline_nan',
                   finite_history_counts=[1,0], resulting_baseline=[100,None]))

values = np.full((1,96),100.0);values[:,73:] = 90
observed = np.ones((1,96),dtype=np.uint8)
f = row(values,observed)
assert f['affected__0-1h__offline_delta_median__last'] == -10
assert f['affected__0-1h__offline_reset_fraction__last'] == 1
assert f['affected__0-1h__coverage_fraction'] == .75
checks.append(dict(name='negative_deviation_and_current_hour_coverage',
                   deviation=-10, below_baseline_fraction=1, coverage=.75))

base_values = np.full((1,96),100.0)
before = row(base_values,observed)
base_values[:,72] = 999999
after = row(base_values,observed)
np.testing.assert_allclose(before[list(env['FEATURE_COLUMNS'])].to_numpy(float),
                           after[list(env['FEATURE_COLUMNS'])].to_numpy(float),equal_nan=True)
checks.append(dict(name='T_minus_6h_counter_slot_ignored_by_baseline_and_all_current_bands'))

# Reference versus ragged batching, with realistic present/finite mismatches and
# absent rows remaining NaN. No third-party model code is executed.
cases = 0
for seed in range(12):
    rng = np.random.default_rng(seed)
    for n in (0,1,7,33):
        offline = rng.integers(0,200,size=(n,1)) + np.cumsum(rng.integers(0,3,size=(n,96)),axis=1)
        offline = offline.astype(float)
        present = (rng.random((n,96))>.2).astype(np.uint8)
        offline[present==0] = np.nan
        offline[rng.random((n,96))<.1] = np.nan
        if n:
            offline[0,:72] = np.nan
        if n>1:
            offline[1,85:] = 1.0
            offline[(present==0)] = np.nan
        candidates = []
        for j in range(8):
            members = rng.permutation(n)
            cut = int(rng.integers(0,n+1))
            candidates.append(dict(object_id=f'P::S2::{j}',pon_key='P',stage='S2',
                splitter_core_id=str(j),control_basis='synthetic',
                affected=members[:cut].astype(np.int32),controls=members[cut:].astype(np.int32)))
        baseline = env['baseline_once'](offline)
        reference = pd.DataFrame([env['feature_row'](offline,present,c,baseline) for c in candidates])
        for batch in (1,3,2048):
            fast = pd.concat(list(env['iter_features'](offline,present,candidates,batch_size=batch)),ignore_index=True)
            assert fast.object_id.tolist() == reference.object_id.tolist()
            np.testing.assert_allclose(fast[list(env['FEATURE_COLUMNS'])].to_numpy(float),
                reference[list(env['FEATURE_COLUMNS'])].to_numpy(float),rtol=1e-12,atol=1e-12,equal_nan=True)
            assert fast.affected_observed_24h.tolist() == reference.affected_observed_24h.tolist()
            cases += 1
checks.append(dict(name='reference_and_batched_features_equivalent', cases=cases,
                   features_per_object=186, seeds=12, ONU_counts=[0,1,7,33], batch_sizes=[1,3,2048]))

with tempfile.TemporaryDirectory(prefix='pon-engine-audit-') as folder:
    folder = Path(folder)
    path = folder/'synthetic.csv'
    rows = []
    for onu,raw in [(1,'3'),(2,''),(1,'7'),(3,'--'),(4,'inf'),(5,'-1'),(6,'0')]:
        rows.append(dict(system_name='TEST_MA5800',gpon_uni_onu=f'0.1.0.{onu}',
                         gpon_uni_port='0.1.0',pmp_gpon_nni_offline_times=raw))
    pd.DataFrame(rows).to_csv(path,index=False)
    output,presence,audit = env['read_raw_snapshot'](path,
        {f'TEST|1|0|{i}':i-1 for i in range(1,8)}, {'TEST'},chunk_rows=1)
    np.testing.assert_allclose(output,[7,np.nan,np.nan,np.nan,-1,0,np.nan],equal_nan=True)
    assert presence.tolist() == [1,1,1,1,1,1,0]
    assert audit['invalid_offline_cells'] == 2
    checks.append(dict(name='raw_presence_counter_validity_and_cross_chunk_max',
        observed_with_missing_counter_onus=3, absent_onus=1, invalid_nonempty_cells=2,
        negative_raw_retained=True, zero_raw_retained=True, cross_chunk_max=7))

    anchor = pd.Timestamp('2026-08-02 12:00:00')
    for day,j in [('2026-08-01',0),('2026-08-02',1)]:
        cache = folder/'cache'/day;cache.mkdir(parents=True)
        data = np.tile(np.arange(96,dtype=float)+96*j,(2,1))
        np.save(cache/'offline.npy',data)
        np.save(cache/'present.npy',np.ones((2,96),dtype=np.uint8))
        (cache/'manifest.json').write_text(json.dumps(dict(source_slots=list(range(96)),complete_slots=list(range(96)))))
    old_values,old_present = env['window'](folder,anchor,2)
    old_features = row(old_values,old_present)
    cache = folder/'cache'/'2026-08-02'
    later = np.load(cache/'offline.npy');later[:,48:] = -999999
    np.save(cache/'offline.npy',later)
    later_seen = np.load(cache/'present.npy');later_seen[:,48:] = 0
    np.save(cache/'present.npy',later_seen)
    new_values,new_present = env['window'](folder,anchor,2)
    new_features = row(new_values,new_present)
    np.testing.assert_array_equal(old_values,new_values)
    np.testing.assert_array_equal(old_present,new_present)
    np.testing.assert_allclose(old_features[list(env['FEATURE_COLUMNS'])].to_numpy(float),
        new_features[list(env['FEATURE_COLUMNS'])].to_numpy(float),equal_nan=True)
    checks.append(dict(name='future_and_anchor_slot_changes_do_not_change_past_features',
        cutoff='T-15min', future_perturbed='T and all later slots in current day',
        scope='features only; no actual model score was recomputed'))

sources = {str(p):dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
           for p in (FULL,FAST,VENDOR)}
result = dict(protocol_date='2026-10-27',executed_at_utc=datetime.now(timezone.utc).isoformat(),sources=sources,
    constants_from_supplied_vendor_file=constants,tests=checks,
    limitations=['No server model or raw/cache data read.',
        'Current source-file hashes are not a cryptographic binding to a previous D2 runtime.',
        'Pure function/cache-reader probes do not validate all CLI operations or production score latency.'])
pending = OUT/'FEATURE_ENGINE_COMPLETE_PROBES_20261027.json.pending'
pending.write_text(json.dumps(result,ensure_ascii=False,indent=2))
pending.replace(OUT/'FEATURE_ENGINE_COMPLETE_PROBES_20261027.json')
print(json.dumps(result,ensure_ascii=False))
