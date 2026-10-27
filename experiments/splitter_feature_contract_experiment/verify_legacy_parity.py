#!/usr/bin/env python3
"""Compare A to explicitly supplied historical arithmetic on synthetic arrays.

Extracts only reviewed mathematical functions/constants; never imports the
whole historical project or reads actual training/cache/model files.
"""
from __future__ import annotations
import argparse
import ast
import hashlib
import json
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from contract_features import BASE_COLUMNS,iter_feature_sets


def verify(full,fast,constants):
    env=dict(np=np,pd=pd,warnings=warnings)
    for node in ast.parse(constants.read_text(encoding='utf-8-sig')).body:
        if isinstance(node,ast.Assign):
            for key in node.targets:
                if isinstance(key,ast.Name) and key.id in {'CURRENT_BANDS','AVAILABILITY_SIGNALS','STATS'}:
                    env[key.id]=ast.literal_eval(node.value)
    def extract(path,names):
        nodes=[n for n in ast.parse(path.read_text(encoding='utf-8-sig')).body if isinstance(n,ast.FunctionDef) and n.name in names]
        if len(nodes)!=len(names):
            raise ValueError('Missing required historical math function')
        exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),env)
    extract(full,{'baseline_once','cohort_features'})
    env['FEATURE_KEYS']=tuple(env['cohort_features'](np.empty((0,96)),np.empty((0,96)),[]))
    env['FEATURE_COLUMNS']=tuple(p+k for p in ('affected__','peer__','contrast__') for k in env['FEATURE_KEYS'])
    extract(fast,{'_padded_features','group_features','iter_features'})
    if env['FEATURE_COLUMNS']!=BASE_COLUMNS:
        raise ValueError('Historical columns differ from A')
    checks=0
    for seed in range(12):
        rng=np.random.default_rng(seed);n=17
        offline=rng.normal(5,4,(n,96));present=(rng.random((n,96))>.25).astype(np.uint8)
        offline[(present==0)|(rng.random((n,96))<.12)]=np.nan
        offline[0,:72]=np.nan
        groups=[dict(object_id=str(i),pon_key='p',stage='S2' if i%2 else 'S3',splitter_core_id=str(i),control_basis='audit',
            affected=rng.choice(n,size=i%8,replace=False).tolist(),controls=rng.choice(n,size=(i+2)%7,replace=False).tolist()) for i in range(12)]
        old=pd.concat(list(env['iter_features'](offline,present,groups,batch_size=5)),ignore_index=True)
        new=pd.concat([b['A'] for b in iter_feature_sets(offline,present,groups,batch_size=4,cell_budget=3000)],ignore_index=True)
        pd.testing.assert_frame_equal(old,new,check_dtype=False,check_exact=True)
        checks+=len(groups)
    return dict(complete=True,seeds=12,candidate_comparisons=checks,feature_cells=checks*186,
        comparison='exact equality including NaN across metadata + 186 columns; synthetic inputs only',
        sources={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (full,fast,constants)})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--full-network-eval',type=Path,required=True)
    p.add_argument('--feature-engine',type=Path,required=True)
    p.add_argument('--constants-file',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():
        p.error('Output exists; choose a new path')
    result=verify(a.full_network_eval,a.feature_engine,a.constants_file)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
