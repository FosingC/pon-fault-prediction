#!/usr/bin/env python3
"""Cache-only, five-week M3-E0 extension. Preserve the original pilot's code contract."""
from __future__ import annotations
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent


def bootstrap():
    os.umask(0o077)
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    for key in ("PYTHONPATH", "PYTHONHOME", "PYTHONUSERBASE"):
        os.environ.pop(key, None)
    explicit = os.getenv("M3_PYTHON")
    env = os.getenv("OM29_VENV")
    homes = [Path.home()/".venvs"/("pon-om29-py"+v) for v in ("312", "311")]
    exe = (Path(explicit) if explicit else Path(env)/"bin/python" if env else
           next((d/"bin/python" for d in homes if (d/".pon-om29-v1").is_file()), Path(sys.executable)))
    if not exe.is_file():
        sys.exit("Set M3_PYTHON to the OM29 Python executable")
    if not sys.flags.isolated or not sys.dont_write_bytecode or Path(sys.executable) != exe.absolute():
        os.execv(str(exe.absolute()), [str(exe.absolute()), "-I", "-B", "-u", str(Path(__file__).resolve()), *sys.argv[1:]])


if __name__ == "__main__":
    bootstrap()
sys.path[:0] = [str(HERE), str(BASE)]

import argparse
import fcntl
import importlib.util
import multiprocessing
import platform
import shutil
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

import e0_cache as cache
import e0_inputs as inp
import run_m3 as pilot
from e0_inputs import check, digest, dump_csv, get_json, hashfile, write_json
from e0_signals import groups_for_window
from weekly_scores import evaluate, history_check

ISSUES = tuple(datetime(2026, 3, 16, 9) + i*inp.WEEK for i in range(5))
COUNTS = [(22,18,19,19), (24,14,19,19), (19,16,23,21), (21,17,23,23), (27,23,38,38)]
PON_SHA = "47b0954228d4005ddb85f34fa1a7f2595ec46b7ab25729e7f19418b0b16a95c8"
GROUP_SHA = "b3919358955ae06d9ddf43e4d530e4fa91cdfc406ef9cc94f9b1284853e81351"
LINK_SHA = "eb602403faf49b19189e1d0509f4fe116a2ec79bfb9919d1e473dcc7433cc509"


def isolated(name):
    # Private module instance keeps the original two-week calendar and cache filters immutable.
    spec = importlib.util.spec_from_file_location("m3_rolling_"+name, BASE/(name+".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def labels(validation):
    src = isolated("e0_inputs")
    src.ISSUES, src.EXPECTED = ISSUES, COUNTS
    ledger, links, counts, guards = src.label_data(validation)
    check(len(ledger)==113 and len(links)==122 and sum(x["s2_events"] for x in counts)==37
          and sum(x["s3_events"] for x in counts)==51, "Changed rolling source counts")
    keys = sorted({(x["issue"], x["stage"], x["object_id"]) for x in links})
    check(digest(keys)==LINK_SHA and len(guards)==5, "Changed rolling targets")
    return ledger, links, counts, guards


def dates(period):
    start = datetime.fromisoformat(period["start"])
    issue = datetime.fromisoformat(period["issue"])
    end = datetime.fromisoformat(period["cutoff"])
    check(start+2*inp.WEEK == end == issue.replace(hour=0) and issue.hour==9 and
          end.time()==datetime.min.time() and issue.weekday()==0 and
          str(issue+inp.WEEK)==period["label_start"] and str(issue+2*inp.WEEK)==period["label_end"],
          "Invalid M3 cutoff or label boundaries")
    return [(start+timedelta(days=j)).date().isoformat() for j in range(14)]


def verified_cache(root, candidates, needed):
    src = isolated("e0_cache")
    src.NEEDED = set(needed)
    scope, days = src.v2_sources(root, candidates)
    check(digest(sorted(scope)) == cache.HISTORICAL_SCOPE_DIGESTS[279], "Expected pilot source scope")
    return scope, days


def make_plans(needed, days, pons):
    plans, checks = {}, []
    for day in sorted(needed):
        item = days.get(day)
        if item:
            check(pons <= set(item["source_scope"]), "Source lacks pilot PON keys")
            plans[day] = dict(day=day, raw=[], raw_pons=[], caches=[dict(item,pons=sorted(pons))])
        checks.append(dict(day=day, status="available" if item else "missing_or_incomplete_cache",
                           scope_pons=len(pons), sha256=item["sha"] if item else ""))
    return plans, checks


def run_days(plans, scope, output, key_sig, workers):
    jobs = [dict(plan=p, keys=scope["keys"], folder=output, key_sig=key_sig) for p in plans.values()]
    check(all(not j["plan"]["raw_pons"] and not j["plan"]["raw"] for j in jobs), "Raw disabled")
    def consume(iterator):
        reports = []
        for n,(report,reused) in enumerate(iterator, 1):
            check(report["slots"]==96 and report["raw_new"]==report["raw_reused"]==0, "Invalid day audit")
            reports.append(report)
            print(f"[day] {n}/{len(jobs)} {report['day']} reused={reused}",flush=True)
        return reports
    if workers==1:
        return consume(map(pilot.run_day, jobs))
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context("spawn")) as exe:
        return consume(exe.map(pilot.run_day, jobs))


def features(periods, plans, scope, output, key_sig, dest):
    frames = {}
    for period in periods:
        when = period["issue"]
        paths = [plans[name] for name in dates(period)]
        check([p["day"] for p in paths] == dates(period), "Unexpected input date")
        sig = digest([key_sig, paths, when])
        path = output/("window_"+when[:10]+".csv.gz")
        proof = path.with_suffix(".json")
        def load_day(j):
            check(0<=j<14, "Invalid day index")
            p = paths[j]
            arrays = cache.checked_npz(output/"days"/(p["day"]+".npz"),digest([p,key_sig]))
            return arrays["seen"].astype(bool), arrays["data"]
        if proof.is_file() and path.is_file():
            check(get_json(proof)==dict(signature=sig,sha256=hashfile(path)), "Changed feature checkpoint")
            print("[window]", when, "reused")
        else:
            print("[window]", when, paths[0]["day"], paths[-1]["day"])
            data = groups_for_window(scope["groups"],scope["keys"],load_day,output)
            tmp = path.with_suffix(".tmp")
            data.to_csv(tmp,index=False,float_format="%.14g",compression={"method":"gzip","mtime":0})
            tmp.replace(path)
            write_json(proof,dict(signature=sig,sha256=hashfile(path)))
        frame = pd.read_csv(path,keep_default_na=False,na_values=[""],float_precision="round_trip")
        check(frame.object_id.is_unique and set(frame.object_id)==set(scope["groups"]), "Incomplete candidates")
        frames[when] = frame
        shutil.copyfile(path,dest/path.name)
    return frames


def sources(args, root, bundle, links, needed):
    pipeline = root/"workspace/splitter_multimonth_pipeline"
    dirs = [pipeline,bundle/"splitter_multimonth_pipeline",bundle/"pon-fault-prediction/splitter_multimonth_pipeline"]
    if args.cache8:
        cache_root = args.cache8.resolve()
    else:
        matches = {(d/"fab_apr_cache").resolve() for d in dirs if (d/"fab_apr_cache/cache_summary.json").is_file()}
        check(len(matches)==1, "Provide --cache8 pointing at the pilot's verified fab_apr_cache")
        cache_root = matches.pop()
    paths = list(args.scope_csv or [])+[cache_root/"scope_pons.csv"]
    for d in [cache_root.parent]+dirs:
        paths.extend(d/rel for rel in ("inputs_jan_apr_merge/union_scope_pons.csv",
            "inputs_jan_apr_merge/new_scope_pons.csv","inputs_feb_apr/scope_pons.csv",
            "inputs_jan_apr_training/scope_pons.csv","inputs_jan_apr_merge/union_topology_keys.csv",
            "inputs_feb_apr/onu_topology_exact_api_primary.csv","inputs_jan_apr_training/onu_topology_exact_api_primary.csv"))
    declared, days = verified_cache(cache_root, paths, needed)
    source = args.source or pilot.resolve_run(bundle, "run_original_jun_aug_v2_1","training_candidates.pkl")
    packages = [d/"run_feature_contract_v1/inference_packages/preaug_7f6674b6f1be5009.zip"
                for d in (bundle,bundle/"pon-fault-prediction")]
    topo = args.topology or next((p for p in packages if p.is_file()),source/"topology.pkl")
    groups = [g for g in inp.training(source/"training_candidates.pkl") if g["pon_key"] in declared]
    pons = {g["pon_key"] for g in groups}
    check(len(pons)==259 and digest(sorted(pons))==PON_SHA, "Candidate PONs differ from pilot")
    keys = sorted((g["object_id"],g["pon_key"],g["stage"],len(g["affected"])) for g in groups)
    check(len(groups)==3448 and digest(keys)==GROUP_SHA, "Candidate objects differ from pilot")
    check(all(x["pon_key"] in pons for x in links), "Missing target PON")
    plans, checks = make_plans(needed,days,pons)
    return [cache_root,source,topo.parent], topo, groups, plans, checks


def execute(args):
    start = time.monotonic()
    root = args.project_root.resolve()
    bundle = root/"workspace"/pilot.BUNDLE
    validation = args.validation or pilot.resolve_run(bundle,"run_splitter_model_validation_v1","positive_eligibility_audit.csv")
    ledger,links,counts,guards = labels(validation)
    needed = {day for period in counts for day in dates(period)}
    check(len(needed)==42, "Expected 42 distinct input days")
    print("[labels] source=113 mapped=88 S2=37 S3=51 links=122 input_days=42")
    if args.action=="labels":
        return
    folders,topo,groups,plans,checks = sources(args,root,bundle,links,needed)
    output = (args.output or bundle/"run_m3_e0_rolling_v1").resolve()
    for d in folders+[BASE,validation,root/"data",bundle/"run_m3_e0_pilot_v1",bundle/"run_m3_e0_full_v1"]:
        d = d.resolve()
        check(output!=d and d not in output.parents and output not in d.parents,"Output overlaps "+str(d))
    check(not output.exists() or (output/".m3-rolling").is_file() or not any(output.iterdir()),
          "Use a separate empty output directory")
    output.mkdir(parents=True,exist_ok=True)
    with (output/".m3-rolling").open("a") as lock, tempfile.TemporaryDirectory(dir=output) as tmp:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        dest = Path(tmp)
        code = {str(p.relative_to(BASE)):hashfile(p) for folder in (BASE,HERE)
                for p in sorted(folder.glob("*.py")) if not p.name.startswith("test")}
        audit = dict(mode="rolling_plan",complete=False,weeks=counts,scope_pons=259,scope_objects=3448,
                     ready_days=len(plans),required_days=42,raw_required=0,topology="historical_proxy",
                     code=code,python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,
                     time_basis="UTC+08 local, cutoff 00:00, issue 09:00",input_policy="verified_cache_only")
        dump_csv(dest/"preflight.csv",checks)
        dump_csv(dest/"ledger.csv",ledger)
        dump_csv(dest/"links.csv",links)
        dump_csv(dest/"windows.csv",counts)
        print(f"[preflight] {len(plans)}/42 cache days, PON=259 objects=3448 raw=disabled")
        if len(plans)<42 or args.action=="plan":
            pilot.archive(output,dest,audit)
            if len(plans)<42:
                print("[blocked] Incomplete cached days. See preflight.csv. No scores produced.")
                if args.action=="start":
                    raise SystemExit(2)
            return
        scope = inp.compact(inp.load_topology(topo), groups, links)
        check(len(scope["keys"])==15044, "ONU scope mismatch")
        sig = digest([audit,scope,plans,inp.PINS])
        contract = output/"contract.json"
        seal = dict(signature=sig, code=code, plans=plans, weeks=counts)
        if contract.is_file():
            check(get_json(contract)==seal, "Rolling inputs changed. Use a new --output.")
        else:
            write_json(contract, seal)
        key_sig = digest([sig,scope["keys"]])
        reports = run_days(plans,scope,output,key_sig,args.workers)
        check(len(reports)==42 and {r["day"] for r in reports}==needed, "Incomplete day extraction")
        dump_csv(dest/"cache_scope_audit.csv",[dict(sorted(x.items())) for r in reports for x in r["cache_scope"]])
        dump_csv(dest/"day_quality.csv",[{k:r[k] for k in ("day","slots","matched","sha256","raw_new","raw_reused")}
                 | {n:r["finite"][n] for n in cache.NAMES} for r in reports])
        dump_csv(dest/"metric_quality.csv",[dict(day=r["day"],metric=k,**dict(sorted(r["metrics"][k].items())))
                 for r in reports for k in cache.NAMES])
        frames = features(counts,plans,scope,output,key_sig,dest)
        result = evaluate(frames,links,guards,dest)
        history_check(frames,links,validation,dest)
        check(result["cells"]==210, "Incomplete rule evaluations")
        for p in plans.values():
            item = p["caches"][0]
            check(cache.stamp(Path(item["path"]))==item["stamp"], "Input changed during run")
        audit.update(mode="rolling",complete=True,signature=sig,scope_onus=len(scope["keys"]),
                     seconds=round(time.monotonic()-start,2),workers=args.workers,**result)
        pilot.archive(output,dest,audit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["test","labels","plan","start"])
    parser.add_argument("--project-root",type=Path,default=Path("/mnt/data/pon-fault-prediction"))
    for key in ("validation","source","topology","cache8","output"):
        parser.add_argument("--"+key,type=Path)
    parser.add_argument("--scope-csv",type=Path,action="append")
    parser.add_argument("--workers",type=int,default=2,choices=(1,2,3,4))
    args = parser.parse_args()
    if args.action=="test":
        import unittest
        import test_weeks
        suite = unittest.defaultTestLoader.loadTestsFromModule(test_weeks)
        raise SystemExit(0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1)
    execute(args)


if __name__=="__main__":
    main()
