#!/usr/bin/env python3
"""Independent A-D feature contract experiment; original models/caches read-only."""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import time
import uuid
import zipfile
from pathlib import Path

import contract_io as io
import contract_training as training
import contract_replay as replay


def collect(output):
    output = Path(output).resolve()
    io.require((output / 'feature_contract.json').is_file(), 'Prepare this experiment first')
    stamp = time.strftime('%Y%m%dT%H%M%SZ',time.gmtime()) + '_' + uuid.uuid4().hex[:8]
    path = output.parent / (output.name + '_review_' + stamp + '.zip')
    files = [p for p in output.rglob('*') if p.is_file() and not set(p.relative_to(output).parts) &
             {'checkpoints','training_bank','inference_packages','runtime','__pycache__'} and p.suffix in {'.json','.csv','.md','.txt','.gz'}]
    members = {str(p.relative_to(output)):io.digest(p) for p in files}
    temporary = path.with_name(path.name+'.pending')
    with zipfile.ZipFile(temporary,'w',zipfile.ZIP_DEFLATED) as archive:
        for p in files:
            archive.write(p,str(p.relative_to(output)))
        archive.writestr('review_manifest.json',json.dumps(dict(files=members, contains_raw=False,contains_model_weights=False),indent=2))
    temporary.replace(path)
    with zipfile.ZipFile(path) as archive:
        import hashlib
        io.require(all(hashlib.sha256(archive.read(name)).hexdigest() == sha for name,sha in members.items()),'Review ZIP verification failed')
    print('[review] '+str(path),flush=True)
    return path


def export_models(output,phase):
    output=Path(output).resolve()
    data=io.context(output)
    _,audit=training.load_phase(output,phase)
    with io.writer_lock(output), tempfile.TemporaryDirectory(prefix='inference_',dir=output) as temporary:
        folder=Path(temporary)
        shutil.copyfile(output/'models'/phase/'models.pkl',folder/'models.pkl')
        io.atomic_pickle(folder/'topology.pkl',dict(candidates=data['candidates'],keys=data['keys']))
        for name in ('contract_features.py','contract_inference.py'):
            shutil.copyfile(io.HERE/name,folder/name)
        shutil.copyfile(Path(data['contract']['legacy_dir'])/'model_backends.py',folder/'model_backends.py')
        io.atomic_json(folder/'feature_schema.json',data['contract']['feature_schema'])
        manifest=dict(phase=phase,runtime_versions=io.versions(), model_sha256=audit['model_sha256'],
            candidate_membership_sha256=data['contract']['candidate_membership_sha256'],
            key_order_sha256=data['contract']['keys_sha256'],
            last_allowed_sample='T-15min; input rows follow topology.pkl keys, 96 chronological slots',
            files={p.name:io.digest(p) for p in folder.iterdir() if p.is_file()})
        io.atomic_json(folder/'inference_manifest.json',manifest)
        dest=output/'inference_packages'/f'{phase}_{audit["model_sha256"][:16]}.zip'
        dest.parent.mkdir(parents=True,exist_ok=True)
        temp=dest.with_name(dest.name+'.pending')
        with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as archive:
            for p in folder.iterdir():
                archive.write(p,p.name)
        temp.replace(dest)
        io.atomic_json(dest.with_suffix('.json'),dict(sha256=io.digest(dest),manifest=manifest))
    print('[independent models] '+str(dest),flush=True)
    return dest


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    prepare=sub.add_parser('prepare')
    prepare.add_argument('--source-run',default='run_splitter_model_validation_v1')
    prepare.add_argument('--m1-run',default='run_splitter_next_m1_v1')
    prepare.add_argument('--legacy-dir',default='splitter_model_validation')
    prepare.add_argument('--next-dir',default='splitter_next_experiments')
    prepare.add_argument('--followup-dir',default='splitter_followup_experiments')
    prepare.add_argument('--batch-size',type=int,default=2048)
    for name in ('bank','fit','score','screen','select','confirm','collect','export-models'):
        q=sub.add_parser(name)
        if name in ('fit','score','export-models'):
            q.add_argument('--phase',choices=io.PHASES,default='july')
        if name in ('score','screen','confirm'):
            q.add_argument('--workers',type=int,choices=range(1,5),default=2)
        if name=='score':
            q.add_argument('--mode',choices=('smoke','events','leads','month'),default='events')
            q.add_argument('--selected',action='store_true')
            q.add_argument('--limit-anchors',type=int,default=0)
    for q in sub.choices.values():
        q.add_argument('--output',default='run_feature_contract_v1')
    return p


def main(argv=None):
    args=parser().parse_args(argv)
    if args.command=='prepare':
        io.prepare(args.output,args.source_run,args.m1_run,args.legacy_dir,args.next_dir,args.followup_dir,args.batch_size)
        print('[contract] frozen; original sampling/model/cache unchanged',flush=True)
    elif args.command=='bank':
        training.prepare_training_bank(args.output)
    elif args.command=='fit':
        training.fit_phase(args.output,args.phase)
    elif args.command=='score':
        replay.execute(args.output,args.phase,args.mode,args.workers,args.limit_anchors,args.selected)
    elif args.command=='screen':
        # July first: cheap full-network equivalence/cost check before all folds.
        training.prepare_training_bank(args.output)
        for phase in ('july','march','april','june'):
            training.fit_phase(args.output,phase)
            replay.execute(args.output,phase,'smoke',args.workers)
            replay.execute(args.output,phase,'events',args.workers)
        replay.select(args.output)
        collect(args.output)
    elif args.command=='select':
        print(json.dumps(replay.select(args.output)['choices'],ensure_ascii=False))
    elif args.command=='confirm':
        replay.load_selection(args.output) # August never reselects a variant.
        training.fit_phase(args.output,'preaug')
        replay.execute(args.output,'preaug','smoke',args.workers)
        replay.execute(args.output,'preaug','events',args.workers)
        replay.execute(args.output,'preaug','leads',args.workers,selected=True)
        replay.execute(args.output,'preaug','month',args.workers,selected=True)
        export_models(args.output,'preaug')
        collect(args.output)
    elif args.command=='export-models':
        export_models(args.output,args.phase)
    elif args.command=='collect':
        collect(args.output)


if __name__=='__main__':
    main()
