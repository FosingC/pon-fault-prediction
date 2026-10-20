"""M1: independently refit the already selected S3 MLP and its fixed LR reference."""
from __future__ import annotations

import json
import pickle
import platform
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from legacy_runtime import load_runtime
from support import (atomic_csv, atomic_json, digest, freeze_output, protect_output,
                     require, value_digest, writer_lock)

SEEDS = (20261010, 20261011, 20261012)
HERE = Path(__file__).resolve().parent


def code_hashes():
    return {p.name: digest(p) for p in sorted(HERE.glob("*.py")) if not p.name.startswith("test_")}


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def universe_definition(keys, candidates, original):
    require(len(keys) == original["n_onus"] and len(candidates) == original["candidate_objects"],
            "Full-network topology/ONU count differs from the frozen contract")
    require(len({x["pon_key"] for x in candidates}) == original["candidate_pons"], "Full-network PON count changed")
    identities = sorted((str(x["object_id"]), str(x["stage"]), str(x["pon_key"]),
                         str(x.get("splitter_core_id", ""))) for x in candidates)
    require(len({x[0] for x in identities}) == len(identities), "Duplicate full-network object")
    require({x[1] for x in identities} == {"S2", "S3"}, "Invalid full-network stage")
    return dict(objects=len(identities), onus=len(keys), pons=original["candidate_pons"],
                stage_counts={stage:sum(x[1]==stage for x in identities) for stage in ("S2","S3")},
                identity_sha256=value_digest(identities))


def _entry_path(parent, entry):
    path = Path(entry["path"])
    # Prefer the installed run location if a complete run was moved.
    relocated = Path(parent) / "models" / "july" / path.name
    if relocated.exists():
        path = relocated
    require(path.is_file() and digest(path) == entry["sha256"], "Candidate artifact changed: " + str(path))
    return path


def frozen_choices(selection, manifest):
    """Choose from frozen audits, never inspect August performance."""
    require(selection.get("selection_complete") is True, "Original model selection is incomplete")
    choices = [x for x in selection["choices"]["S3"]["replay_candidates"]
               if x["kind"] == "mlp" and x["feature_group"] == "counter" and x.get("seed") == "ensemble"]
    require(len(choices) == 1, "Expected exactly one frozen S3 counter MLP backup")
    choice = choices[0]
    require(choice.get("seeds") == list(SEEDS), "Backup must retain all three declared seeds")
    require(choice["config"].get("hidden") == 32 and choice["config"].get("dropout") == .25 and
            choice["config"].get("weight_decay") == .001 and choice["config"].get("lr") == .001,
            "Backup configuration differs from the approved M1 branch; use a new design")
    gates = [g for g in selection["complex_gates"] if g["stage"] == "S3" and
             g["model_name"] == choice["name"]]
    require(len(gates) == 1 and gates[0].get("passed") is True, "Frozen MLP gate is missing or failed")
    reference = gates[0]["logistic_reference"]
    entries = manifest["entries"]
    lr = [e for e in entries if e["stage"] == "S3" and e["name"] == reference]
    require(len(lr) == 1 and lr[0]["kind"] == "logistic" and lr[0]["feature_group"] == "counter",
            "Missing frozen same-counter LR reference")
    members = [e for e in entries if e["stage"] == "S3" and e["kind"] == "mlp" and
               e["feature_group"] == "counter" and e["config"] == choice["config"] and e.get("seed") in SEEDS]
    require(len(members) == 3 and {m["seed"] for m in members} == set(SEEDS), "Missing MLP seed artifacts")
    members.sort(key=lambda e: e["seed"])
    epochs = [int(e["audit"]["selected_epochs"]) for e in members]
    require(min(epochs) > 0 and len(set(epochs)) == 1, "Seed epoch counts do not follow frozen replication protocol")
    require([e["sha256"] for e in members] == choice["audit"]["member_sha256"], "MLP ensemble members changed")
    return choice, lr[0], members


def prepare(parent, output, legacy_dir):
    parent, output, legacy_dir = Path(parent).resolve(), Path(output).resolve(), Path(legacy_dir).resolve()
    protect_output(parent, output)
    protect_output(legacy_dir, output)
    runtime = load_runtime(legacy_dir)
    original = runtime.common.load_contract(parent)
    keys, candidates, _, _, ledger, _ = runtime.common.context(original)
    universe = universe_definition(keys, candidates, original)
    require(original["training_candidate_pons"] == 346 and original["training_candidate_objects"] == 4590,
            "M1 must preserve the frozen 346-PON / 4590-object training scope")
    selection = _read(parent / "selection_audit.json")
    manifest = _read(parent / "models/july/manifest.json")
    choice, reference, members = frozen_choices(selection, manifest)
    required = ["experiment_contract.json", "selection_audit.json", "models/july/manifest.json",
                "models_preaug.pkl", "preaug_controls.pkl", "refit_audit.json",
                "samples/training_rows.pkl.gz", "samples/sample_audit.json"]
    old_models, _, complete = runtime.common.load_model_sets(parent, "refit")
    require(complete and {"selected_preaug", "same_samples_c_0p001"} <= set(old_models), "Complete August controls required")
    for entry in [choice, reference, *members]:
        _entry_path(parent, entry)
    columns = runtime.backend.feature_groups(original["columns"]["S3"])["counter"]
    # Read real archived artifacts to ensure the feature definition matches.
    for entry in [choice, reference, *members]:
        with _entry_path(parent, entry).open("rb") as stream:
            require(pickle.load(stream)["columns"] == columns, "Counter feature order changed")
    samples = {stage: runtime.common.load_training_rows(parent, "preaug", stage) for stage in ("S2", "S3")}
    rows = {stage: runtime.benchmark._rows_signature(frame) for stage, frame in samples.items()}
    require(rows == _read(parent / "refit_audit.json")["training_rows_sha256"], "Refit and M1 sample rows differ")
    for frame in samples.values():
        require(pd.to_datetime(frame.decision_time).lt("2026-08-01").all() and
                not frame.data_month.astype(str).eq("202608").any(), "August leaked into training")
    contract = dict(schema="splitter_next_m1_v1", parent=str(parent), legacy_dir=str(legacy_dir),
                    month="202608", training_phase="preaug", frozen_rows=rows,
                    full_network_universe=universe,
                    frozen_inputs={name: digest(parent / name) for name in required},
                    next_code=code_hashes(), legacy_code=runtime.common.code_hashes(),
                    backup=choice, counter_lr=reference, members=members,
                    counter_columns=columns, counter_columns_sha256=value_digest(columns),
                    seeds=list(SEEDS), scoring_models=["selected_preaug", "same_samples_c_0p001", "s3_counter_lr_preaug", "s3_mlp_preaug"],
                    diagnostic_models=[f"s3_mlp_seed_{seed}" for seed in SEEDS],
                    primary_metric="all_objects per-stage Top50; Top10 is a separate research tradeoff",
                    workers_default=2, august_policy="development only; no parameter or epoch selection from August")
    with writer_lock(output):
        freeze_output(output, contract, "next_contract.json")
        runtime.common.atomic_csv(output / "source_om_ledger.csv", ledger)
    print(f"[prepare M1] preserved {len(samples['S2'])}/{len(samples['S3'])} S2/S3 rows; backup={choice['name']}", flush=True)
    return contract


def load_contract(output):
    output = Path(output).resolve()
    contract = _read(output / "next_contract.json")
    require(contract["schema"] == "splitter_next_m1_v1" and contract["next_code"] == code_hashes(),
            "Next-experiment code changed; retain old results and use a new output")
    runtime = load_runtime(contract["legacy_dir"])
    require(runtime.common.code_hashes() == contract["legacy_code"], "Installed validation source changed")
    parent = Path(contract["parent"])
    for name, sha in contract["frozen_inputs"].items():
        require(digest(parent / name) == sha, "Frozen input changed: " + name)
    runtime.common.load_contract(parent)
    return contract, runtime


def _save_fit(output, runtime, contract, key, frame, kind, config, seed):
    directory = Path(output) / "models"
    path, proof = directory / (key + ".pkl"), directory / (key + ".json")
    signature = value_digest(dict(contract=value_digest(contract), job=key, config=config, seed=seed))
    if proof.exists():
        old = _read(proof)
        require(old["signature"] == signature and path.exists() and digest(path) == old["sha256"],
                "Damaged or mismatched completed model: " + key)
        require(old["audit"].get("converged") is True, "Unpublishable completed model")
        with path.open("rb") as stream:
            return pickle.load(stream), old
    spec, audit = runtime.backend.fit_model(frame, contract["counter_columns"], kind, config, seed=seed,
                                           max_iter=5000, tol=1e-4)
    require(audit.get("converged") is True, "Model not publishable: " + key)
    spec.update(stage="S3", name=key, feature_family="counter", feature_group="counter",
                training_phase="preaug", training_rows_sha256=contract["frozen_rows"]["S3"])
    runtime.common.atomic_pickle(path, spec)
    item = dict(signature=signature, sha256=digest(path), audit=audit,
                feature_columns_sha256=value_digest(spec["columns"]))
    atomic_json(proof, item)
    print(f"[fit M1] {key} rows={len(frame)} stop={audit['stop_reason']}", flush=True)
    return spec, item


def fit(output):
    output = Path(output).resolve()
    contract, runtime = load_contract(output)
    parent = Path(contract["parent"])
    models_path = output / "model_sets.pkl"
    with writer_lock(output):
        if (output / "fit_audit.json").exists():
            load_models(output, contract)
            return output / "fit_audit.json"
        frame = runtime.common.load_training_rows(parent, "preaug", "S3")
        require(runtime.benchmark._rows_signature(frame) == contract["frozen_rows"]["S3"], "Training rows changed")
        audits, members, seed_specs = {}, [], {}
        for entry in contract["members"]:
            key = f"s3_mlp_seed_{entry['seed']}"
            config = dict(contract["backup"]["config"], fixed_epochs=int(entry["audit"]["selected_epochs"]))
            spec, item = _save_fit(output, runtime, contract, key, frame, "mlp", config, entry["seed"])
            members.append(spec)
            seed_specs[key] = {"S3": spec}
            audits[key] = item
        lr, item = _save_fit(output, runtime, contract, "s3_counter_lr_preaug", frame, "logistic",
                             contract["counter_lr"]["config"], SEEDS[0])
        audits["s3_counter_lr_preaug"] = item
        weight_hashes = {item["audit"]["effective_weights_sha256"] for item in audits.values()}
        require(len(weight_hashes) == 1, "MLP and LR effective weights differ")
        ensemble = dict(pipeline=runtime.backend.ProbabilityEnsemble(members), columns=contract["counter_columns"],
                        kind="mlp", seeds=list(SEEDS), name="s3_mlp_preaug", stage="S3", feature_group="counter",
                        feature_family="counter", training_phase="preaug", training_rows_sha256=contract["frozen_rows"]["S3"])
        originals, _, complete = runtime.common.load_model_sets(parent, "refit")
        require(complete, "Original refit is incomplete")
        frozen_s2 = originals["selected_preaug"]["S2"]
        models = {"selected_preaug": originals["selected_preaug"],
                  "same_samples_c_0p001": originals["same_samples_c_0p001"],
                  "s3_counter_lr_preaug": {"S2": frozen_s2, "S3": lr},
                  "s3_mlp_preaug": {"S2": frozen_s2, "S3": ensemble}, **seed_specs}
        runtime.common.atomic_pickle(models_path, dict(model_sets=models, schema=contract["schema"]))
        audit = dict(complete=True, contract_sha256=value_digest(contract), model_sha256=digest(models_path),
                     original_selection_unchanged=digest(parent / "selection_audit.json") == contract["frozen_inputs"]["selection_audit.json"],
                     training_rows_sha256=contract["frozen_rows"], fits=audits, models=list(models),
                     diagnostics_only=contract["diagnostic_models"], runtime_versions=_versions(),
                     epoch_policy="Frozen corresponding July-fit epoch count; no August early stopping",
                     training_months=sorted(set(frame.data_month.astype(str))))
        atomic_csv(output / "training_audit.csv", pd.DataFrame([dict(name=name, **item["audit"]) for name, item in audits.items()]))
        # Standalone inference must not depend on raw, source runs or training matrices.
        backend_path = output / "runtime" / "model_backends.py"
        backend_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(contract["legacy_dir"]) / "model_backends.py", backend_path)
        atomic_json(output / "inference_manifest.json", dict(schema="splitter_next_inference_v1",
            model_sha256=audit["model_sha256"], backend_sha256=digest(backend_path),
            runtime_versions=audit["runtime_versions"], model_stages={k:sorted(v) for k,v in models.items()},
            columns={name:{stage:spec["columns"] for stage,spec in stages.items()} for name,stages in models.items()}))
        atomic_json(output / "fit_audit.json", audit)
    verify_models(output)
    return output / "fit_audit.json"


def _versions():
    import sklearn
    return dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__)


def load_models(output, contract=None):
    output = Path(output)
    contract = contract or load_contract(output)[0]
    audit = _read(output / "fit_audit.json")
    path = output / "model_sets.pkl"
    require(audit["complete"] is True and audit["contract_sha256"] == value_digest(contract) and
            digest(path) == audit["model_sha256"], "Model package is incomplete, damaged or changed")
    require(audit["runtime_versions"] == _versions(),
            "Use the exact training Python/numpy/pandas/sklearn versions to load these artifacts")
    with path.open("rb") as stream:
        models = pickle.load(stream)["model_sets"]
    require(set(models) == set(contract["scoring_models"] + contract["diagnostic_models"]), "Model package keys changed")
    return models, audit


def verify_models(output):
    contract, runtime = load_contract(output)
    models, audit = load_models(output, contract)
    reloaded, _ = load_models(output, contract)
    from load_next_model import load as standalone_load
    independent_models = standalone_load(output)
    frame = runtime.common.load_training_rows(contract["parent"], "preaug", "S3").iloc[:512]
    rows = []
    for name, stages in models.items():
        a, b = stages["S3"], reloaded[name]["S3"]
        x = frame[a["columns"]].replace([np.inf, -np.inf], np.nan)
        reference = a["pipeline"].predict_proba(x)
        independent = b["pipeline"].predict_proba(x)
        standalone = independent_models[name]["S3"]["pipeline"].predict_proba(x)
        chunks = np.concatenate([b["pipeline"].predict_proba(x.iloc[i:i+37]) for i in range(0, len(x), 37)])
        require(np.isfinite(reference).all(), "Non-finite independent inference")
        np.testing.assert_allclose(reference, independent, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(reference, standalone, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(reference, chunks, rtol=1e-12, atol=1e-12)
        rows.append(dict(model_name=name, rows=len(x), independent_load=True, chunk_consistency=True,
                         max_absolute_difference=float(np.max(np.abs(reference-chunks)))))
    report = dict(complete=True, model_sha256=audit["model_sha256"], checks=rows,
                  limitation="Inference verification on frozen training inputs; raw feature causality requires server window tests")
    atomic_json(Path(output) / "independent_inference_audit.json", report)
    return report
