#!/usr/bin/env python3
"""M3-E0. Run with python3; automatically locate the existing OM29 environment."""
from __future__ import annotations

import os
import sys
from pathlib import Path


def bootstrap():
    os.umask(0o077)
    for n in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[n] = "1"
    for name in ("PYTHONPATH","PYTHONHOME","PYTHONUSERBASE"):
        os.environ.pop(name, None)
    if os.getenv("M3_PYTHON"):
        preferred = Path(os.environ["M3_PYTHON"])
    elif os.getenv("OM29_VENV"):
        preferred = Path(os.environ["OM29_VENV"]) / "bin/python"
    else:
        envs = [Path.home()/".venvs"/f"pon-om29-py{v}" for v in ("312","311")]
        preferred = next((e/"bin/python" for e in envs if (e/".pon-om29-v1").is_file()),Path(sys.executable))
    if not preferred.is_file():
        sys.exit("Python unavailable. Point M3_PYTHON at the existing OM29 environment.")
    if not sys.flags.isolated or not sys.dont_write_bytecode or Path(sys.executable)!=preferred.absolute():
        os.execv(str(preferred.absolute()), [str(preferred.absolute()), "-I", "-B", "-u", str(Path(__file__).resolve()), *sys.argv[1:]])
    sys.path.insert(0, str(Path(__file__).resolve().parent))


if __name__ == "__main__":
    bootstrap()

import argparse
import fcntl
import json
import multiprocessing
import platform
import shutil
import tempfile
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta, timezone

try:
    import numpy as np
    import pandas as pd
except ImportError as exc:
    raise SystemExit(f"{exc}. Use the OM29 environment, e.g. M3_PYTHON=$HOME/.venvs/pon-om29-py312/bin/python")

from e0_inputs import (ISSUES, PINS, WEEK, calendar, check, compact, digest, dump_csv,
                       get_json, hashfile, label_data, load_topology, training, write_json)
from e0_cache import NAMES, build_day, checked_npz, inventory, legacy_sources, v2_sources
from e0_compare import compare
from e0_signals import groups_for_window

HERE = Path(__file__).resolve().parent
BUNDLE = "full_network_reverse_relation_store_bundle"


def resolve_run(bundle, name, marker):
    loc = {p.resolve() for p in (bundle/name,bundle/"pon-fault-prediction"/name) if (p/marker).is_file()}
    check(len(loc)==1, f"Expected one {name}/{marker} below {bundle} or its checkout. See --help for overrides.")
    return loc.pop()


def discover(args, root):
    if args.raw_only:
        return []
    workspace = root/"workspace"
    bases = [workspace/"splitter_multimonth_pipeline",workspace/BUNDLE/"splitter_multimonth_pipeline",
             workspace/BUNDLE/"pon-fault-prediction"/"splitter_multimonth_pipeline"]
    if args.cache8:
        roots = [p.resolve() for p in args.cache8]
    else:
        roots = sorted({p.resolve() for b in bases for p in (b/"run_feb_apr_cache",b/"fab_apr_cache",
                         b/"run_jan_apr_cache",b/"run_4m_cache") if (p/"cache_summary.json").is_file()})
    sources = []
    for path in roots:
        options = list(args.scope_csv or [])
        for d in [path.parent] + bases:
            options.extend([d/"inputs_jan_apr_merge/union_scope_pons.csv",d/"inputs_jan_apr_merge/new_scope_pons.csv",
                            d/"inputs_feb_apr/scope_pons.csv",
                            d/"inputs_jan_apr_training/scope_pons.csv",path/"scope_pons.csv"])
        # A copied project may retain the original topology but not the one-column CSV.
        # Only the unique PON keys are used, under the same exact digest check.
        for d in [path.parent] + bases:
            options.extend([d/"inputs_jan_apr_merge/union_topology_keys.csv",
                            d/"inputs_feb_apr/onu_topology_exact_api_primary.csv",
                            d/"inputs_jan_apr_training/onu_topology_exact_api_primary.csv"])
        try:
            scope, days = v2_sources(path, options)
        except (ValueError,KeyError,OSError) as exc:
            raise ValueError(f"Cannot verify {path}: {exc}. Check the original cache and PON list. "
                             "No input files were modified.") from exc
        sources.append((scope, days))
        print(f"[cache8] {path} scope={len(scope)} complete_days={len(days)}")
    if args.legacy_days:
        plan = args.legacy_plan or (bases[0]/"inputs_jan_apr_merge")
        sources.append(legacy_sources(args.legacy_days.resolve(), plan))
    return sources


def build_plans(keys, sources, raw, cache_only):
    universe = {p for p,_ in keys}
    day_names = [(t.replace(hour=0) - 2*WEEK + timedelta(days=i)).date().isoformat()
                 for t in ISSUES for i in range(14)]
    active = set(universe)
    if cache_only:
        for day in day_names:
            active.intersection_update(set().union(*(scope for scope, days in sources if day in days)))
    plans = []
    for day in day_names:
        todo = set(active)
        caches = []
        for scope, days in sources:
            if day in days and todo & scope:
                caches.append(dict(**days[day], pons=sorted(todo & scope)))
                todo -= scope
        inventory_rows = inventory(raw,day) if todo else []
        plans.append(dict(day=day,caches=caches,raw_pons=sorted(todo),raw=inventory_rows))
    return active,plans


def inspect_plan(plans):
    rows = []
    for plan in plans:
        sources = plan["raw"]
        absent = [i for i,x in enumerate(sources) if x is None]
        rows.append(dict(day=plan["day"],cached_pons=sum(len(c["pons"]) for c in plan["caches"]),
                         scope_verification="|".join(c.get("scope_verification",c.get("kind","unknown"))
                                                     for c in plan["caches"]),
                         raw_pons=len(plan["raw_pons"]),raw_files=len(sources)-len(absent),
                         raw_bytes=sum(x["stamp"]["size"] for x in sources if x),
                         missing_slots=json.dumps(absent),missing_count=len(absent)))
    return rows


def run_day(kwargs):
    return build_day(**kwargs)


def extract(plans, scope, output, workers, key_sig):
    jobs = [dict(plan=plan,keys=scope["keys"],folder=output,key_sig=key_sig) for plan in plans]
    if workers==1:
        reports = map(run_day,jobs)
        executor = None
    else:
        executor = ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context("spawn"))
        reports = executor.map(run_day,jobs)
    results = []
    try:
        for i,(info,reused) in enumerate(reports,1):
            results.append(info)
            print(f"[day] {i}/28 {info['day']} reused={reused} matched={info['matched']}",flush=True)
    finally:
        if executor:
            executor.shutdown(wait=True,cancel_futures=True)
    return results


def features(plans, scope, output, key_sig, dest):
    frames = {}
    for idx,period in enumerate(calendar()):
        dates = plans[idx*14:idx*14+14]
        check(len(dates)==14 and [p["day"] for p in dates]==[
            str((datetime.fromisoformat(period["start"])+timedelta(days=j)).date()) for j in range(14)],
            "Unexpected date or future sample")
        sig = digest([key_sig,dates,period])
        path = output/("window_"+period["issue"][:10]+".csv.gz")
        proof = path.with_suffix(".json")
        def read(j):
            src = dates[j]
            arrays = checked_npz(output/"days"/(src["day"]+".npz"),digest([src,key_sig]))
            return arrays["seen"].astype(bool),arrays["data"]
        if path.exists() and proof.exists():
            check(get_json(proof)==dict(signature=sig,sha256=hashfile(path)),"Changed feature checkpoint")
        else:
            print(f"[features] {period['issue']} days={dates[0]['day']}..{dates[-1]['day']}")
            data = groups_for_window(scope["groups"],scope["keys"],read,output)
            tmp = path.with_suffix(".tmp")
            data.to_csv(tmp,compression="gzip",index=False,float_format="%.14g")
            tmp.replace(path)
            write_json(proof,dict(signature=sig,sha256=hashfile(path)))
        frame = pd.read_csv(path,keep_default_na=False,na_values=[""],float_precision="round_trip")
        check(len(frame)==len(scope["groups"]) and frame.object_id.is_unique, "Incomplete features")
        frames[period["issue"]] = frame
        shutil.copyfile(path,dest/path.name)
    return frames


def archive(output, dest, audit):
    write_json(dest/"audit.json",audit)
    files = sorted(dest.iterdir())
    manifest = {p.name:hashfile(p) for p in files}
    write_json(dest/"manifest.json",manifest)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    path = output/f"m3_e0_{audit['mode']}_review_{stamp}.zip"
    tmp = path.with_suffix(".partial")
    with zipfile.ZipFile(tmp,"x",zipfile.ZIP_DEFLATED) as z:
        for p in sorted(dest.iterdir()):
            z.write(p,p.name)
    with zipfile.ZipFile(tmp) as z:
        check(z.testzip() is None,"Archive verification failed")
    tmp.replace(path)
    print("[review]",path,flush=True)
    return path


def execute(args):
    started = time.monotonic()
    root = args.project_root.resolve()
    bundle = root/"workspace"/BUNDLE
    validation = args.validation or resolve_run(bundle,"run_splitter_model_validation_v1","positive_eligibility_audit.csv")
    ledgers, links, counts, guards = label_data(validation)
    print("[labels]",[(r["issue"],r["mapped"],r["positive_objects"]) for r in counts])
    if args.action=="labels":
        print(json.dumps(counts,indent=2))
        return
    source = args.source or resolve_run(bundle,"run_original_jun_aug_v2_1","training_candidates.pkl")
    raw = (args.raw_root or root/"data/uni").resolve()
    packages = [p/"run_feature_contract_v1/inference_packages/preaug_7f6674b6f1be5009.zip"
                for p in (bundle,bundle/"pon-fault-prediction")]
    topo = args.topology or next((p for p in packages if p.is_file()),source/"topology.pkl")
    groups = training(source/"training_candidates.pkl")
    full = load_topology(topo)
    sources = discover(args,root)
    target_pons = {t["pon_key"] for t in links}
    if args.action=="start":
        reusable,_ = build_plans([(g["pon_key"],"") for g in groups],sources,raw,True)
        if len(reusable)==346:
            args.action="run"
        elif target_pons<=reusable:
            args.action="pilot"
        else:
            args.action="plan"
        print(f"[start] {args.action} (no raw scans)")
    fast = args.action=="pilot"
    mode = "pilot" if fast else "full"
    active,plans = build_plans([(g["pon_key"],"") for g in groups],sources,raw,fast)
    if fast:
        check(target_pons<=active, f"Pilot lacks {len(target_pons-active)} target PONs over 28 days. Use plan + run.")
    groups = [g for g in groups if g["pon_key"] in active]
    scope = compact(full,groups,links)
    del full
    check(len(active)==346 and len(groups)==4590 or fast, "Invalid full scope")
    inventory_rows = inspect_plan(plans)
    missing = sum(x["missing_count"] for x in inventory_rows)
    nraw = sum(x["raw_files"] for x in inventory_rows)
    compressed = sum(x["raw_bytes"] for x in inventory_rows)
    common = set(active)
    for plan in plans:
        common.difference_update(plan["raw_pons"])
    scratch_gib = len(scope["keys"])*1344*len(NAMES)*8/(1024**3) if len(scope["keys"])>4096 else 0
    print(f"[plan] mode={mode} PON={len(active)} objects={len(groups)} ONUs={len(scope['keys'])} "
          f"cached_28d={len(common & active)} targets_cached={len(target_pons & common)}/{len(target_pons)} "
          f"raw_files={nraw} raw_GiB={compressed/(1024**3):.2f} missing={missing} "
          f"window_scratch_GiB={scratch_gib:.2f}")
    output = (args.output or bundle/("run_m3_e0_"+mode+"_v1")).resolve()
    inputs = [raw,source,validation,topo.parent,HERE] + list(args.cache8 or [])
    if args.legacy_days:
        inputs.append(args.legacy_days)
    inputs.extend(Path(item["path"]).parent.parent for plan in plans for item in plan["caches"])
    for path in inputs:
        p = path.resolve()
        check(output!=p and p not in output.parents and output not in p.parents,"Output overlaps an input: "+str(p))
    check(not output.exists() or (output/".m3-e0").is_file() or not any(output.iterdir()),
          "Output is nonempty and belongs to another experiment")
    output.mkdir(parents=True,exist_ok=True)
    with (output/".m3-e0").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        code = {p.name:hashfile(p) for p in sorted(HERE.glob("*.py")) if not p.name.startswith("test")}
        run_sig = digest([mode,code,PINS,counts,scope,plans,platform.python_version(),np.__version__,pd.__version__])
        audit = dict(mode=mode,complete=False,scope_pons=len(active),scope_objects=len(groups),
                     scope_onus=len(scope["keys"]),weeks=counts,signature=run_sig,code=code,
                     python=platform.python_version(),pandas=pd.__version__,numpy=np.__version__,
                     raw_required=nraw,missing_slots=missing,cache_only_target_pons=len(target_pons & common),
                     topology="historical_proxy",evaluation="exploratory_training_scope_only",
                     cached_28d=len(common),target_pons=len(target_pons),workers=args.workers,
                     window_scratch_gib=round(scratch_gib,3),time_basis="local UTC+08, cutoff 00:00, issue 09:00",
                     raw_lzop_available=bool(shutil.which("lzop")),
                     future_labels_used_for_features=False,metric_names=NAMES)
        with tempfile.TemporaryDirectory(dir=output) as d:
            dest = Path(d)
            dump_csv(dest/"windows.csv",counts)
            dump_csv(dest/"preflight.csv",inventory_rows)
            dump_csv(dest/"ledger.csv",ledgers)
            dump_csv(dest/"links.csv",links)
            if args.action=="plan" or missing:
                audit["mode"]="plan"
                archive(output,dest,audit)
                if missing:
                    print(f"[blocked] {missing} missing raw slots. No absent input was treated as normal.")
                    check(args.action=="plan","Incomplete input; see preflight.csv in the plan ZIP")
                return
            if any(x["path"].endswith(".lzo") for p in plans for x in p["raw"]):
                check(shutil.which("lzop"),"Missing lzop executable on PATH")
            contract = output/"contract.json"
            if contract.exists():
                check(get_json(contract)["signature"]==run_sig, "Inputs, scope, code or rules changed. Use a new --output.")
            else:
                write_json(contract,dict(signature=run_sig,mode=mode,plans=plans,code=code,
                                          windows=counts,pins=PINS,scope_pons=sorted(active)))
            key_sig = digest([run_sig,scope["keys"]])
            for day in (plans[0],plans[14]):
                if not (output/"days"/(day["day"]+".json")).exists():
                    info,_ = build_day(day,scope["keys"],output,key_sig,smoke=True)
                    print("[smoke]",info)
            if args.action=="smoke":
                print("[smoke] completed; no weekly result has been produced")
                return
            results = extract(plans,scope,output,args.workers,key_sig)
            coverage = [dict(sorted(row.items())) for r in results for row in r["cache_scope"]]
            if coverage:
                dump_csv(dest/"cache_scope_audit.csv",coverage)
                audit["cache_scope_methods"] = sorted({r["scope_verification"] for r in coverage})
                audit["cache_pon_days_without_rows"] = sum(r["assigned_without_rows"] for r in coverage)
            for p in plans:
                for x in p["caches"]+p["raw"]:
                    info = Path(x["path"]).stat()
                    check(x["stamp"]==dict(size=info.st_size,mtime_ns=info.st_mtime_ns),
                          "Input changed during extraction: "+x["path"])
            dump_csv(dest/"metric_quality.csv",[dict(day=r["day"],metric=k,**dict(sorted(r["metrics"][k].items())))
                                                for r in results for k in NAMES])
            audit["days_without_metric"] = {k: sum(r["finite"][k]==0 for r in results) for k in NAMES}
            cols = ("day","signature","sha256","raw_new","raw_reused","matched","cached_pons","raw_pons",
                    "raw_matched","raw_slots_without_match","slots")
            dump_csv(dest/"day_quality.csv",[{**{k:r[k] for k in cols},**{n:r["finite"][n] for n in NAMES}}
                                              for r in results])
            frames = features(plans,scope,output,key_sig,dest)
            audit["comparisons"] = compare(frames,scope["groups"],links,guards,dest)
            audit.update(complete=True,seconds=round(time.monotonic()-started,3))
            archive(output,dest,audit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["labels","plan","start","smoke","pilot","run","test"])
    parser.add_argument("--project-root",type=Path,default=Path("/mnt/data/pon-fault-prediction"))
    parser.add_argument("--output",type=Path)
    parser.add_argument("--validation",type=Path,help="Validation run or original validation review ZIP")
    parser.add_argument("--source",type=Path,help="Original Jun–Aug run containing training_candidates.pkl")
    parser.add_argument("--topology",type=Path,help="Original topology.pkl or published preaug ZIP")
    parser.add_argument("--cache8",type=Path,action="append",help="Trusted v2 cache directory; repeat for disjoint coverage")
    parser.add_argument("--scope-csv",type=Path,action="append")
    parser.add_argument("--legacy-days",type=Path,help="Trusted all-35 checkpoints/days directory")
    parser.add_argument("--legacy-plan",type=Path)
    parser.add_argument("--raw-root",type=Path)
    parser.add_argument("--raw-only",action="store_true")
    parser.add_argument("--workers",type=int,default=2)
    args = parser.parse_args()
    check(1<=args.workers<=16,"Use 1 to 16 workers")
    if args.action=="test":
        import unittest
        import test_e0
        ok = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(test_e0))
        raise SystemExit(0 if ok.wasSuccessful() else 1)
    execute(args)


if __name__=="__main__":
    main()
