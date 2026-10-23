"""Freeze existing fold artifacts and refit only the approved pre-August S2 HGB."""
from __future__ import annotations

import json
import pickle
import platform
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from followup_common import (atomic_csv, atomic_json, digest, freeze_output, protect_output,
                             require, value_digest, writer_lock)
from runtime_bridge import server_context
from rank_fusion import WEIGHTS, identity_digest

PHASES = ("march", "april", "july", "preaug")
MONTHS = dict(march="202603", april="202604", july="202607", preaug="202608")
HERE = Path(__file__).resolve().parent


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def code_hashes():
    return {p.name: digest(p) for p in sorted(HERE.glob("*.py")) if not p.name.startswith("test_")}


def versions():
    import sklearn
    return dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__)


def frozen_choices(selection):
    require(selection.get("selection_complete") is True, "Finish the original model selection first")
    champions = {s: selection["choices"][s]["champion"] for s in ("S2", "S3")}
    hgb = [x for x in selection["choices"]["S2"]["replay_candidates"] if x["kind"] == "histgb" and x["feature_group"] == "affected"]
    mlp = [x for x in selection["choices"]["S3"]["replay_candidates"] if x["kind"] == "mlp" and x["feature_group"] == "counter" and x.get("seed") == "ensemble"]
    require(len(hgb) == len(mlp) == 1, "Expected one frozen HGB and one counter MLP backup")
    expected = dict(max_leaf_nodes=7, learning_rate=.03, l2_regularization=10.0, max_iter=200, early_stopping=False)
    require(hgb[0]["config"] == expected, "S2 HGB differs from the approved fixed configuration")
    gates = selection["complex_gates"]
    for stage, entry in [("S2", hgb[0]), ("S3", mlp[0])]:
        match = [g for g in gates if g["stage"] == stage and g["model_name"] == entry["name"]]
        require(len(match) == 1 and match[0].get("passed") is True, "Frozen complex-model gate is not passed")
    ref = next(g["logistic_reference"] for g in gates if g["stage"] == "S3" and g["model_name"] == mlp[0]["name"])
    require(mlp[0].get("seeds") == [20261010, 20261011, 20261012], "Do not select a favorable MLP seed")
    return dict(champions=champions, histgb=hgb[0], mlp=mlp[0], counter_lr_name=ref)


def prepare(source_run, m1_run, legacy_dir, next_dir, output):
    source_run, m1_run, legacy_dir, next_dir, output = map(lambda p: Path(p).resolve(), (source_run, m1_run, legacy_dir, next_dir, output))
    for path in (source_run, m1_run, legacy_dir, next_dir, HERE):
        protect_output(path, output)
    data = server_context(source_run, legacy_dir, m1_run, next_dir)
    protect_output(data["original"]["source"], output)
    if data["original"].get("engine_dir"):
        protect_output(data["original"]["engine_dir"], output)
    require(data["original"]["training_candidate_pons"] == 346 and data["original"]["training_candidate_objects"] == 4590,
            "Preserve the frozen 346-PON / 4590-object training scope")
    choices = frozen_choices(_json(source_run / "selection_audit.json"))
    frozen_hgb = _load_entry(source_run, "july", choices["histgb"])
    hgb_columns = list(frozen_hgb["columns"])
    require(hgb_columns == data["runtime"].backend.feature_groups(data["original"]["columns"]["S2"])["affected"],
            "Frozen S2 HGB does not use the actual affected feature group")
    inputs = {str(source_run / name): digest(source_run / name) for name in
              ("experiment_contract.json", "selection_audit.json", "refit_audit.json", "samples/sample_audit.json",
               "models_preaug.pkl", "preaug_controls.pkl", *[f"models/{p}/manifest.json" for p in PHASES[:-1]])}
    inputs.update({str(m1_run / name): digest(m1_run / name) for name in ("next_contract.json", "fit_audit.json", "model_sets.pkl")})
    universe = data["m1_contract"]["full_network_universe"]
    require(identity_digest(data["candidates"]), "Empty universe identity")
    c = dict(schema="splitter_followup_m2_v1", source_run=str(source_run), m1_run=str(m1_run),
             legacy_dir=str(legacy_dir), next_dir=str(next_dir), frozen_inputs=inputs,
             legacy_code=data["runtime"].common.code_hashes(), m1_code=data["m1_contract"]["next_code"],
             choices=choices, phases=list(PHASES), months=MONTHS, weights=list(WEIGHTS),
             histgb_columns=hgb_columns, histgb_columns_sha256=value_digest(hgb_columns),
             full_network_universe=universe, score_identity_sha256=identity_digest(data["candidates"]),
             candidate_order_sha256=value_digest([(x["object_id"], x["stage"]) for x in data["candidates"]]),
             selection_phases=["march", "april", "july"], sensitivity_only_phases=["june"],
             august_use="development confirmation only; never alpha selection or early stopping",
             original_sampling="frozen rows/weights; no full-network background training", runtime_versions=versions())
    with writer_lock(output):
        freeze_output(output, c, "m2_contract.json")
        atomic_csv(output / "source_om_ledger.csv", data["ledger"])
    return _json(output / "m2_contract.json")


def load_contract(output):
    c = _json(Path(output) / "m2_contract.json")
    require(c["schema"] == "splitter_followup_m2_v1" and c["__code_sha256"] == code_hashes(),
            "Follow-up source changed; preserve this run and use a new output")
    require(c["runtime_versions"] == versions(), "Use the recorded Python/numpy/pandas/sklearn environment")
    installed_m1 = {p.name:digest(p) for p in sorted(Path(c["next_dir"]).glob("*.py")) if not p.name.startswith("test_")}
    require(installed_m1 == c["m1_code"], "Installed M1 code changed")
    for filename, expected in c["frozen_inputs"].items():
        require(Path(filename).is_file() and digest(filename) == expected, "Frozen source changed: " + filename)
    return c


def context(output, with_m1=False):
    c = load_contract(output)
    data = server_context(c["source_run"], c["legacy_dir"], c["m1_run"] if with_m1 else None,
                          c["next_dir"] if with_m1 else None)
    require(data["runtime"].common.code_hashes() == c["legacy_code"], "Installed validation code changed")
    require(identity_digest(data["candidates"]) == c["score_identity_sha256"], "Full-network object identities changed")
    require(value_digest([(x["object_id"], x["stage"]) for x in data["candidates"]]) == c["candidate_order_sha256"],
            "Candidate array order changed")
    require(len(data["candidates"]) == c["full_network_universe"]["objects"], "Candidate universe shrank")
    data["contract"] = c
    return data


def _load_entry(parent, phase, entry):
    original = Path(entry["path"])
    local = Path(parent) / "models" / phase / original.name
    path = local if local.is_file() else original
    require(path.is_file() and digest(path) == entry["sha256"], "Missing/changed frozen candidate: " + str(path))
    require(entry.get("audit", {}).get("converged") is True, "Candidate training was incomplete")
    with path.open("rb") as f:
        spec = pickle.load(f)
    require("pipeline" in spec and len(spec["columns"]) == len(set(spec["columns"])), "Invalid frozen model")
    return dict(spec, artifact_sha256=entry["sha256"])


def phase_entry(manifest, name, stage):
    matches = [e for e in manifest["entries"] if e["name"] == name and e["stage"] == stage]
    require(len(matches) == 1, "Frozen fold candidate is missing or ambiguous: " + stage + "/" + name)
    return matches[0]


def fit_phase(output, phase):
    require(phase in PHASES, "Unknown phase")
    output = Path(output).resolve()
    data = context(output, with_m1=phase == "preaug")
    c, rt = data["contract"], data["runtime"]
    parent, folder = Path(c["source_run"]), output / "models" / phase
    with writer_lock(output):
        if (folder / "fit_audit.json").exists():
            return load_phase(output, phase)[1]
        rows = {s: rt.common.load_training_rows(parent, phase, s) for s in ("S2", "S3")}
        row_hashes = {s: rt.benchmark._rows_signature(f) for s, f in rows.items()}
        start = pd.Timestamp(MONTHS[phase][:4] + "-" + MONTHS[phase][4:] + "-01")
        require(all(pd.to_datetime(f.decision_time).lt(start).all() and
                    pd.to_datetime(f.detected_max).lt(start).all() for f in rows.values()), "Validation labels leaked into training")
        provenance, audits = {}, []
        if phase != "preaug":
            manifest = _json(parent / "models" / phase / "manifest.json")
            require(manifest.get("complete") is True and manifest["training_rows_sha256"] == row_hashes,
                    "Frozen fold sample rows changed")
            choices = c["choices"]
            wanted = {"s2": ("S2", choices["champions"]["S2"]["name"]),
                      "s3": ("S3", choices["champions"]["S3"]["name"]),
                      "mlp": ("S3", choices["mlp"]["name"]),
                      "counter": ("S3", choices["counter_lr_name"]),
                      "hgb": ("S2", choices["histgb"]["name"])}
            specs = {}
            for key, (stage, name) in wanted.items():
                entry = phase_entry(manifest, name, stage)
                specs[key] = _load_entry(parent, phase, entry)
                require(specs[key].get("training_phase") == phase and
                        specs[key].get("training_rows_sha256") == row_hashes[stage],
                        "Fold model was trained on different rows/months")
                provenance[key] = entry["sha256"]
                audits.append(dict(role=key, source="reused_frozen_fold", stage=stage, **entry["audit"]))
        else:
            require(row_hashes == data["fit"]["training_rows_sha256"], "M1/preaug training rows changed")
            models = data["models"]
            specs = dict(s2=models["selected_preaug"]["S2"], s3=models["selected_preaug"]["S3"],
                         mlp=models["s3_mlp_preaug"]["S3"], counter=models["s3_counter_lr_preaug"]["S3"])
            config, frame = c["choices"]["histgb"]["config"], rows["S2"]
            columns = c["histgb_columns"]
            require(value_digest(columns) == c["histgb_columns_sha256"] and columns == specs["s2"]["columns"],
                    "S2 HGB and champion must use the frozen affected columns in the same order")
            fit_signature = value_digest(dict(contract=value_digest(c), rows=row_hashes["S2"], config=config))
            path, marker = folder / "histgb.pkl", folder / "histgb.json"
            if marker.exists():
                old = _json(marker)
                require(old["signature"] == fit_signature and path.is_file() and digest(path) == old["sha256"], "Changed HGB fit checkpoint")
                with path.open("rb") as stream:
                    hgb = pickle.load(stream)
                audit = old["audit"]
            else:
                hgb, audit = rt.backend.fit_model(frame, columns, "histgb", config,
                                                 seed=20261010, max_iter=5000, tol=1e-4)
                require(audit.get("converged") is True, "S2 HGB not publishable")
                hgb.update(stage="S2", name="s2_histgb_preaug", feature_group="affected", training_phase=phase,
                           training_rows_sha256=row_hashes["S2"])
                rt.common.atomic_pickle(path, hgb)
                atomic_json(marker, dict(signature=fit_signature, sha256=digest(path), audit=audit))
            require(audit.get("converged") is True, "Saved HGB fit is incomplete")
            refit = _json(parent / "refit_audit.json")
            reference = next(x for x in refit["fits"] if x["stage"] == "S2" and x["name"] == c["choices"]["champions"]["S2"]["name"])
            require(audit["effective_weights_sha256"] == reference["effective_weights_sha256"], "HGB and LR effective weights differ")
            specs["hgb"] = dict(hgb, artifact_sha256=digest(path))
            provenance = dict(m1_model_sha256=data["fit"]["model_sha256"], hgb_sha256=digest(path))
            audits.append(dict(role="hgb", source="fixed_config_refit", stage="S2", **audit))
        base = dict(selected={"S2": specs["s2"], "S3": specs["s3"]},
                    s3_counter_lr={"S2": specs["s2"], "S3": specs["counter"]},
                    s3_mlp={"S2": specs["s2"], "S3": specs["mlp"]},
                    s2_histgb={"S2": specs["hgb"], "S3": specs["s3"]})
        require(specs["mlp"]["columns"] == specs["counter"]["columns"], "Same-input LR/MLP columns differ")
        bundle = dict(schema="splitter_followup_inference_v1", phase=phase, model_sets=base,
                      universe=c["full_network_universe"], score_identity_sha256=c["score_identity_sha256"],
                      weights=list(WEIGHTS), runtime_versions=versions())
        rt.common.atomic_pickle(folder / "model_sets.pkl", bundle)
        backend = output / "runtime" / "model_backends.py"
        backend.parent.mkdir(parents=True, exist_ok=True)
        if backend.exists():
            require(digest(backend) == digest(Path(c["legacy_dir"]) / "model_backends.py"), "Saved inference backend changed")
        else:
            shutil.copyfile(Path(c["legacy_dir"]) / "model_backends.py", backend)
        report = dict(complete=True, phase=phase, contract_sha256=value_digest(c),
                      model_sha256=digest(folder / "model_sets.pkl"), backend_sha256=digest(backend),
                      runtime_versions=versions(), training_rows_sha256=row_hashes,
                      training_rows={s:len(f) for s, f in rows.items()}, training_months={s:sorted(f.data_month.astype(str).unique()) for s,f in rows.items()},
                      frozen_provenance=provenance, audits=audits,
                      inference_requires_full_stage_universe_for_fusion=True)
        atomic_csv(folder / "training_audit.csv", pd.DataFrame(audits))
        atomic_json(folder / "fit_audit.json", report)
        print(f"[M2 models] {phase} ready; original fold models reused; preaug HGB only is newly fitted", flush=True)
        return report


def load_phase(output, phase):
    c = load_contract(output)
    folder = Path(output) / "models" / phase
    audit = _json(folder / "fit_audit.json")
    require(audit["complete"] is True and audit["contract_sha256"] == value_digest(c), "Incomplete/mixed M2 model contract")
    require(audit["runtime_versions"] == versions(), "Model runtime versions changed")
    require(digest(folder / "model_sets.pkl") == audit["model_sha256"], "M2 model bytes changed")
    require(digest(Path(output) / "runtime/model_backends.py") == audit["backend_sha256"], "M2 inference backend changed")
    with (folder / "model_sets.pkl").open("rb") as f:
        bundle = pickle.load(f)
    require(bundle["phase"] == phase and bundle["score_identity_sha256"] == c["score_identity_sha256"], "Wrong phase/universe in model package")
    return bundle["model_sets"], audit
