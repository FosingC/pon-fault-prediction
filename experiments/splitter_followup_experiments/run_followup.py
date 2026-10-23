#!/usr/bin/env python3
"""E0/D2/M2/A2 entry points. Install next to the unchanged old engines."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import uuid
import zipfile

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from followup_common import atomic_json, digest, freeze_output, protect_output, require, writer_lock


def csv_items(value):
    values = tuple(x.strip() for x in str(value).split(",") if x.strip())
    if not values:
        raise argparse.ArgumentTypeError("A nonempty comma-separated list is required")
    return values


def budgets(value):
    result = tuple(None if x.lower()=="unlimited" else int(x) for x in csv_items(value))
    if any(x is not None and x <= 0 for x in result):
        raise argparse.ArgumentTypeError("Use positive per-stage daily budgets or 'unlimited'")
    return result


def int_items(value):
    try:
        return tuple(int(x) for x in csv_items(value))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def server_arguments(p):
    p.add_argument("--source-run", default="run_splitter_model_validation_v1")
    p.add_argument("--m1-run", default="run_splitter_next_m1_v1")
    p.add_argument("--legacy-dir", default="splitter_model_validation")
    p.add_argument("--next-dir", default="splitter_next_experiments", help="Keep this installed M1 source unchanged")


def collect(output, destination=None):
    output = Path(output).resolve()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    target = Path(destination or output.with_name(output.name+f"_review_{stamp}_{uuid.uuid4().hex[:8]}.zip")).resolve()
    protect_output(output,target)
    protect_output(HERE,target)
    require(output.is_dir() and not target.exists(), "Missing output or destination already exists; never overwrite old review ZIPs")
    excluded = {"checkpoints","full_scores","cache","runtime","model_packages","__pycache__"}
    model_audits = {"fit_audit.json","training_audit.csv","histgb.json"}
    files = [p for p in output.rglob("*") if p.is_file() and not excluded.intersection(p.relative_to(output).parts)
             and ("models" not in p.relative_to(output).parts or p.name in model_audits)
             and (p.suffix in {".json",".csv",".md",".txt"} or p.name.endswith(".csv.gz"))]
    require(files,"No review files found")
    manifest = {str(p.relative_to(output)):dict(bytes=p.stat().st_size,sha256=digest(p)) for p in files}
    pending = target.with_name(target.name+".pending")
    with zipfile.ZipFile(pending,"w",zipfile.ZIP_DEFLATED) as z:
        for p in sorted(files):z.write(p,str(p.relative_to(output)))
        z.writestr("REVIEW_MANIFEST.json",json.dumps(manifest,ensure_ascii=False,indent=2))
    with zipfile.ZipFile(pending) as z:
        import hashlib
        for name,info in manifest.items():
            raw=z.read(name)
            require(len(raw)==info["bytes"] and hashlib.sha256(raw).hexdigest()==info["sha256"],"Review ZIP validation failed")
    pending.replace(target)
    print("[collect] "+str(target),flush=True)
    return target


def data_audit(args):
    from signal_d2 import run_audit
    return run_audit(args.source_review,args.output,month=args.month,controls_per_target=args.controls_per_target,
                     seed=args.seed,limit_events=args.limit_events,workers=args.workers,
                     **(dict(source_run=args.source_run,legacy_dir=args.legacy_dir,m1_run=args.m1_run,next_dir=args.next_dir) if args.server else {}))


def score_models(args):
    import models_m2,scoring_m2
    models_m2.fit_phase(args.output,args.phase)
    if args.mode=="events" and not args.selected:
        if not args.limit_anchors:
            scoring_m2.execute(args.output,args.phase,"events",workers=args.workers,limit_anchors=2)
            scoring_m2.verify_controls(args.output,args.phase)
        return scoring_m2.execute(args.output,args.phase,args.mode,workers=args.workers,limit_anchors=args.limit_anchors)
    if args.mode=="month":
        require(args.selected,"Month replay requires --selected")
        confirmation = scoring_m2.confirm_august(args.output)
        require(confirmation["eligible_for_selected_month_replay"],
                "No selected configuration passed the declared development gate; preserve research results and do not expand replay")
    return scoring_m2.execute(args.output,args.phase,args.mode,workers=args.workers,limit_anchors=args.limit_anchors,selected=args.selected)


def run_pipeline(args):
    """Explicit stages keep a short audit run separate from expensive new replay."""
    from profile_e0 import archive_evidence,run_profile
    from signal_d2 import run_audit
    from budget_a2 import run_policy
    import models_m2,scoring_m2
    root = Path(args.output_root).resolve()
    for path in (args.source_run,args.m1_run,args.legacy_dir,args.next_dir,HERE):protect_output(path,root)
    contract = dict(schema="splitter_followup_pipeline_v1",
                    server_paths={k:str(Path(getattr(args,k)).resolve()) for k in ("source_run","m1_run","legacy_dir","next_dir")})
    # Modules validate underlying source/cache roots before they write. The
    # pipeline contract is only saved after a stage's successful path checks.
    if args.stage=="audit":
        e0,d2,a2=root/"e0",root/"d2",root/"a2"
        archive = archive_evidence(e0,args.source_run,args.m1_run,args.next_dir)
        print("[model archive] "+str(archive),flush=True)
        run_profile(e0,args.source_run,args.m1_run,args.legacy_dir,args.next_dir,
                    workers=min(args.workers,2),repeats=args.repeats,batch_size=args.batch_size)
        # The first archive freezes weights before measuring. This second,
        # uniquely named archive also binds the completed profile scope.
        archive = archive_evidence(e0,args.source_run,args.m1_run,args.next_dir)
        print("[model archive with profile] "+str(archive),flush=True)
        run_audit(args.m1_run,d2,source_run=args.source_run,legacy_dir=args.legacy_dir,
                  m1_run=args.m1_run,next_dir=args.next_dir,workers=args.workers)
        run_policy(args.m1_run,a2,models=args.models,budgets=args.budgets)
    else:
        m2=root/"m2"
        models_m2.prepare(args.source_run,args.m1_run,args.legacy_dir,args.next_dir,m2)
        for phase in ("march","april","july"):
            models_m2.fit_phase(m2,phase)
            scoring_m2.execute(m2,phase,workers=args.workers,limit_anchors=2)
            scoring_m2.verify_controls(m2,phase)
            scoring_m2.execute(m2,phase,workers=args.workers)
        scoring_m2.select(m2)  # Never reads August.
        models_m2.fit_phase(m2,"preaug")
        scoring_m2.execute(m2,"preaug",workers=args.workers,limit_anchors=2)
        scoring_m2.verify_controls(m2,"preaug")
        scoring_m2.execute(m2,"preaug",workers=args.workers)
        confirmation = scoring_m2.confirm_august(m2)
        if args.stage in ("leads","month"):
            if confirmation["eligible_for_selected_month_replay"]:
                for phase in ("july","preaug"):
                    scoring_m2.execute(m2,phase,"leads",workers=args.workers,selected=True)
                    if args.stage=="month":
                        scoring_m2.execute(m2,phase,"month",workers=args.workers,selected=True)
                        month = dict(july="202607",preaug="202608")[phase]
                        run_policy(m2,root/("a2_m2_"+month),month=month,
                                   models=("selected","s3_m2_selected","s2_m2_selected","combined_m2_selected"),
                                   budgets=args.budgets)
            else:
                print("[M2 stop] No candidate passed the declared gate. Existing controls and research results are retained; no new month replay.",flush=True)
    with writer_lock(root):freeze_output(root,contract,"pipeline_contract.json")
    collect(root)
    return root


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    q=sub.add_parser("run",help="Run an explicit audit/screen/leads/month stage, resumably")
    server_arguments(q)
    q.add_argument("--stage",choices=("audit","screen","leads","month"),default="audit")
    q.add_argument("--output-root",default="run_splitter_followup_v1")
    q.add_argument("--workers",type=int,choices=(1,2,3,4),default=2)
    q.add_argument("--repeats",type=int,default=2)
    q.add_argument("--batch-size",type=int,default=2048)
    q.add_argument("--models",type=csv_items,default=("selected_preaug","s3_mlp_preaug"))
    q.add_argument("--budgets",type=budgets,default=(None,20,50,100,200))
    for name in ("archive","profile","prepare-m2"):
        q=sub.add_parser(name);server_arguments(q);q.add_argument("--output",required=True)
        if name=="profile":
            q.add_argument("--anchors",nargs="+")
            q.add_argument("--workers",type=int,choices=(1,2),default=2)
            q.add_argument("--repeats",type=int,default=2)
            q.add_argument("--batch-size",type=int,default=2048)
    q=sub.add_parser("audit-data");server_arguments(q)
    q.add_argument("--source-review",default="run_splitter_next_m1_v1")
    q.add_argument("--output",required=True);q.add_argument("--month",default="202608")
    q.add_argument("--server",action="store_true")
    q.add_argument("--controls-per-target",type=int,default=2);q.add_argument("--seed",type=int,default=20261023)
    q.add_argument("--limit-events",type=int,default=0);q.add_argument("--workers",type=int,choices=(1,2,3,4),default=2)
    q=sub.add_parser("policy-budget")
    q.add_argument("--source-run",default="run_splitter_next_m1_v1");q.add_argument("--output",required=True)
    q.add_argument("--month",default="202608");q.add_argument("--models",type=csv_items,default=("selected_preaug","s3_mlp_preaug"))
    q.add_argument("--budgets",type=budgets,default=(None,20,50,100,200))
    q.add_argument("--cooldowns",type=int_items,default=(0,60,120));q.add_argument("--top-k",type=int_items,default=(10,20,50))
    for name in ("fit-m2","score-models","check-controls"):
        q=sub.add_parser(name);q.add_argument("--output",required=True);q.add_argument("--phase",choices=models_phases(),required=True)
        if name=="score-models":
            q.add_argument("--mode",choices=("events","leads","month"),default="events")
            q.add_argument("--workers",type=int,choices=(1,2,3,4),default=2);q.add_argument("--limit-anchors",type=int,default=0)
            q.add_argument("--selected",action="store_true")
    for name in ("select-m2","confirm-august","collect","export-m2"):
        q=sub.add_parser(name);q.add_argument("--output",required=True)
        if name in ("collect","export-m2"):q.add_argument("--destination")
        if name=="export-m2":q.add_argument("--phase",choices=models_phases(),default="preaug")
    return p


def models_phases():return ("march","april","july","preaug")


def main(argv=None):
    args=parser().parse_args(argv)
    if hasattr(args,"output"):
        protect_output(HERE,args.output)
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        if args.command=="run":result=run_pipeline(args)
        elif args.command=="archive":
            from profile_e0 import archive_evidence
            result=archive_evidence(args.output,args.source_run,args.m1_run,args.next_dir)
        elif args.command=="profile":
            from profile_e0 import run_profile
            result=run_profile(args.output,args.source_run,args.m1_run,args.legacy_dir,args.next_dir,args.anchors,args.workers,args.repeats,args.batch_size)
        elif args.command=="audit-data":result=data_audit(args)
        elif args.command=="policy-budget":
            from budget_a2 import run_policy
            result=run_policy(args.source_run,args.output,args.month,args.models,args.budgets,args.cooldowns,args.top_k)
        elif args.command=="collect":result=collect(args.output,args.destination)
        elif args.command=="export-m2":
            import inference_m2
            result=inference_m2.export(args.output,args.phase,args.destination)
        else:
            import models_m2,scoring_m2
            if args.command=="prepare-m2":result=models_m2.prepare(args.source_run,args.m1_run,args.legacy_dir,args.next_dir,args.output)
            elif args.command=="fit-m2":result=models_m2.fit_phase(args.output,args.phase)
            elif args.command=="score-models":result=score_models(args)
            elif args.command=="check-controls":result=scoring_m2.verify_controls(args.output,args.phase)
            elif args.command=="select-m2":result=scoring_m2.select(args.output)
            elif args.command=="confirm-august":result=scoring_m2.confirm_august(args.output)
            else:raise AssertionError(args.command)
    if isinstance(result,Path):print("[done] "+str(result),flush=True)
    elif isinstance(result,dict):print(json.dumps(result,ensure_ascii=False,default=str),flush=True)
    return 0


if __name__=="__main__":raise SystemExit(main())
