#!/usr/bin/env python3
"""D1 data audit, A1 alert confirmation and isolated M1 S3-MLP validation."""
from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

sys.dont_write_bytecode = True

from support import atomic_json, digest, protect_output, require


def collect(output, destination=None):
    output = Path(output).resolve()
    destination = Path(destination or output.with_name(output.name+"_review.zip")).resolve()
    protect_output(output, destination)
    require(output.is_dir(), "Output directory not found")
    selected = [p for p in output.rglob("*") if p.is_file() and
                not set(p.relative_to(output).parts) & {"checkpoints", "models", "cache", "__pycache__"} and
                (p.suffix in {".json", ".csv", ".md", ".txt"} or p.name.endswith(".csv.gz"))]
    require(selected, "No review files found")
    manifest = {str(p.relative_to(output)): dict(bytes=p.stat().st_size, sha256=digest(p)) for p in selected}
    temporary = destination.with_name(destination.name+".pending")
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(selected):
            archive.write(path, str(path.relative_to(output)))
        archive.writestr("REVIEW_MANIFEST.json", json.dumps(manifest, ensure_ascii=False, indent=2))
    temporary.replace(destination)
    print("[collect] " + str(destination), flush=True)
    return destination


def export_model(output, destination=None):
    from load_next_model import load
    output = Path(output).resolve()
    load(output)  # Verify the independent inference package before export.
    destination = Path(destination or output.with_name(output.name+"_model.zip")).resolve()
    protect_output(output, destination)
    files = {name:output/name for name in ("model_sets.pkl", "inference_manifest.json", "runtime/model_backends.py")}
    code = Path(__file__).resolve().parent
    files.update({name:code/name for name in ("load_next_model.py", "backup_models.py", "legacy_runtime.py", "support.py")})
    temporary = destination.with_name(destination.name+".pending")
    with zipfile.ZipFile(temporary,"w",zipfile.ZIP_DEFLATED) as archive:
        for name,path in files.items():
            archive.write(path,name)
    temporary.replace(destination)
    print("[export-model] "+str(destination),flush=True)
    return destination


def parser():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("audit-data", "alert-policy"):
        p = sub.add_parser(name)
        p.add_argument("--source-run", required=True, help="Completed run directory or review ZIP")
        p.add_argument("--output", required=True, help="Independent output; never inside source")
        p.add_argument("--month", choices=["202608"], default="202608")
        p.add_argument("--token", default="refit")
        if name == "audit-data":
            p.add_argument("--model", default="selected_preaug")
        else:
            p.add_argument("--models", default="selected_preaug,same_samples_c_0p001")
    p = sub.add_parser("prepare-mlp")
    p.add_argument("--source-run", default="run_splitter_model_validation_v1")
    p.add_argument("--legacy-dir", default="splitter_model_validation")
    p.add_argument("--output", default="run_splitter_next_m1_v1")
    for name in ("fit-mlp", "verify-models", "score-events", "score-leads", "replay", "summarize", "check-controls"):
        p = sub.add_parser(name)
        p.add_argument("--output", default="run_splitter_next_m1_v1")
        if name in ("score-events", "score-leads", "replay"):
            p.add_argument("--workers", type=int, choices=[1, 2, 3, 4], default=2)
            p.add_argument("--limit-anchors", type=int, default=0)
        elif name in ("summarize", "check-controls"):
            p.add_argument("--mode", choices=["events", "leads", "month"], default="events")
    for name in ("collect", "export-model"):
        p = sub.add_parser(name)
        p.add_argument("--output", required=True)
        p.add_argument("--destination")
    return parser


def main():
    args = parser().parse_args()
    if args.command == "audit-data":
        from cohort_audit import run_audit
        result=run_audit(args.source_run, args.output, month=args.month, model=args.model, token=args.token)
        audit=json.loads((result/"cohort_audit.json").read_text())
        print("[data audit] "+json.dumps(audit["classification_counts"],ensure_ascii=False),flush=True)
    elif args.command == "alert-policy":
        from alert_policy import run_policy
        models = tuple(x.strip() for x in args.models.split(",") if x.strip())
        run_policy(args.source_run, args.output, month=args.month, models=models, token=args.token)
    elif args.command == "collect":
        collect(args.output, args.destination)
    elif args.command == "export-model":
        export_model(args.output, args.destination)
    else:
        import backup_models as models
        if args.command == "prepare-mlp":
            models.prepare(args.source_run, args.output, args.legacy_dir)
        elif args.command == "fit-mlp":
            models.fit(args.output)
        elif args.command == "verify-models":
            report = models.verify_models(args.output)
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            import model_scoring as scoring
            if args.command == "check-controls":
                scoring.check_controls(args.output,args.mode)
            elif args.command == "summarize":
                from support import writer_lock
                with writer_lock(args.output):
                    scoring.summarize(args.output, args.mode)
            else:
                mode = {"score-events":"events", "score-leads":"leads", "replay":"month"}[args.command]
                scoring.execute(args.output, mode, args.workers, args.limit_anchors)


if __name__ == "__main__":
    main()
