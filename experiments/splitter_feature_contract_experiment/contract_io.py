"""Independent, read-only binding to the frozen validation and M1 engines."""
from __future__ import annotations

import contextlib
import hashlib
import importlib
import json
import pickle
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PHASES = ("march", "april", "june", "july", "preaug")
MONTHS = dict(march="202603", april="202604", june="202606", july="202607", preaug="202608")
SAMPLE_COLUMNS = ["sample_id", "object_id", "pon_key", "stage", "splitter_core_id", "decision_time",
                  "is_positive", "data_month", "detected_max", "weight"]
sys.dont_write_bytecode = True


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def value_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str, allow_nan=False).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".pending")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def atomic_pickle(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".pending")
    with tmp.open("wb") as stream:
        pickle.dump(value, stream, protocol=4)
    tmp.replace(path)


def atomic_csv(path, frame):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".pending")
    frame.to_csv(tmp, index=False, compression="gzip" if path.name.endswith(".gz") else None)
    tmp.replace(path)


@contextlib.contextmanager
def writer_lock(output):
    import fcntl
    folder = Path(output)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".feature_contract_writer.lock").open("a+") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("Another writer is using " + str(folder)) from exc
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def protect_output(source, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    require(source != output and source not in output.parents and output not in source.parents,
            "New output must be separate from read-only input: " + str(source))


def code_hashes(folder=HERE):
    return {p.name: digest(p) for p in sorted(Path(folder).glob("*.py")) if not p.name.startswith("test_")}


def versions():
    import sklearn
    return dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__)


def load_bridge(folder):
    folder = Path(folder).resolve()
    for name in ("followup_common", "runtime_bridge"):
        require((folder / (name + ".py")).is_file(), "Missing installed followup module: " + name)
        if name in sys.modules:
            require(Path(sys.modules[name].__file__).resolve().parent == folder, "Module from another engine: " + name)
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
    return importlib.import_module("runtime_bridge")


def membership(group):
    return dict(object_id=str(group["object_id"]), stage=str(group["stage"]), pon_key=str(group["pon_key"]),
                splitter_core_id=str(group["splitter_core_id"]), control_basis=str(group["control_basis"]),
                affected=sorted(int(i) for i in group["affected"]), controls=sorted(int(i) for i in group["controls"]))


def training_scope(data):
    path = Path(data["original"]["source"]) / "training_candidates.pkl"
    with path.open("rb") as stream:
        groups = pickle.load(stream)
    if isinstance(groups, dict):
        groups = groups.get("candidates", groups.get("training_candidates"))
    require(isinstance(groups, list), "Unknown frozen training-candidate format")
    require(len(groups) == 4590 and len({str(g["pon_key"]) for g in groups}) == 346,
            "Expected frozen 346 PON / 4590 training objects; these are not training-row counts")
    full = {str(g["object_id"]): g for g in data["candidates"]}
    require(len(full) == len(data["candidates"]), "Duplicate full-network object")
    ids = [str(g["object_id"]) for g in groups]
    require(len(set(ids)) == len(ids) and set(ids) <= full.keys(), "Training identities changed")
    mismatches = [g["object_id"] for g in groups if membership(g) != membership(full[str(g["object_id"])])]
    require(not mismatches, "Frozen training/full-network topology memberships differ. This is a topology change, "
            "not a feature-only experiment; inspect " + str(mismatches[:10]))
    return groups, path


def engine_files(data):
    common = data["runtime"].common
    modules = [getattr(common, name) for name in ("FEATURES", "BASE", "COMMON", "ORIGINAL", "EXPANDED", "PROTOCOL", "ENGINE_REPLAY")
               if getattr(common, name, None) is not None]
    if "current_risk_ranking" in sys.modules:
        modules.append(sys.modules["current_risk_ranking"])
    # Bind the actual imported engine, including its source dependencies/constants.
    folder = Path(data["original"]["engine_dir"]).resolve()
    files = {str(p.resolve()): digest(p) for p in sorted(folder.rglob("*.py"))
             if "__pycache__" not in p.parts and not p.name.startswith("test_")}
    for module in modules:
        file = Path(module.__file__).resolve()
        files[str(file)] = digest(file)
    require(bool(files), "No actual feature engine source files bound")
    return files


def _artifact(parent, phase, entry):
    original = Path(entry["path"])
    local = Path(parent) / "models" / phase / original.name
    path = local if local.is_file() else original
    require(path.is_file() and digest(path) == entry["sha256"], "Missing or changed control model: " + str(path))
    return path


def prepare(output, source_run, m1_run, legacy_dir, next_dir, followup_dir, batch_size=2048):
    from contract_features import columns_for, schema_manifest
    output = Path(output).resolve()
    paths = {k: str(Path(v).resolve()) for k, v in dict(source_run=source_run, m1_run=m1_run,
             legacy_dir=legacy_dir, next_dir=next_dir, followup_dir=followup_dir).items()}
    for path in (*paths.values(), HERE):
        protect_output(path, output)
    if output.exists() and not (output / "feature_contract.json").exists():
        require(not [p for p in output.iterdir() if p.name != ".feature_contract_writer.lock"],
                "First prepare requires an empty independent output directory")
    bridge = load_bridge(paths["followup_dir"])
    data = bridge.server_context(paths["source_run"], paths["legacy_dir"], paths["m1_run"], paths["next_dir"])
    source = Path(paths["source_run"])
    protect_output(data["original"]["source"], output)
    protect_output(data["original"]["engine_dir"], output)
    if data["original"].get("optimizer"):
        protect_output(data["original"]["optimizer"], output)
    for path in data["original"].get("baseline_paths", {}).values():
        protect_output(Path(path).parent, output)
    require(int(batch_size) > 0, "batch_size must be positive")
    groups, scope_path = training_scope(data)
    selection = read_json(source / "selection_audit.json")
    require(selection.get("selection_complete") is True, "Original selection is incomplete")
    champions = {stage: selection["choices"][stage]["champion"] for stage in ("S2", "S3")}
    inputs = {str(scope_path): digest(scope_path)}
    for name in ("experiment_contract.json", "selection_audit.json", "refit_audit.json", "models_preaug.pkl", "samples/sample_audit.json", "samples/training_rows.pkl.gz"):
        inputs[str(source / name)] = digest(source / name)
    for name in ("next_contract.json", "model_sets.pkl", "fit_audit.json"):
        inputs[str(Path(paths["m1_run"]) / name)] = digest(Path(paths["m1_run"]) / name)
    inventory, base_orders, column_audits = {}, {}, {}
    from contract_inference import validate_spec_columns
    for phase in PHASES:
        inventory[phase], column_audits[phase] = {}, {}
        manifest = None
        if phase != "preaug":
            manifest_path = source / "models" / phase / "manifest.json"
            manifest = read_json(manifest_path)
            require(manifest.get("complete") is True, "Incomplete source fold: " + phase)
            inputs[str(manifest_path)] = digest(manifest_path)
        for stage in ("S2", "S3"):
            if phase == "preaug":
                spec = data["models"]["selected_preaug"][stage]
                entry = dict(source="m1_selected_preaug", model_name=champions[stage]["name"])
            else:
                found = [e for e in manifest["entries"] if e["stage"] == stage and e["name"] == champions[stage]["name"]]
                require(len(found) == 1 and found[0].get("audit", {}).get("converged") is True,
                        "Missing/convergence-failed frozen champion: " + phase + "/" + stage)
                entry = dict(found[0])
                path = _artifact(source, phase, entry)
                inputs[str(path)] = digest(path)
                entry["resolved_path"] = str(path)
                entry["source_training_rows_sha256"] = manifest["training_rows_sha256"][stage]
                with path.open("rb") as stream:
                    spec = pickle.load(stream)
            # The extractor frame order is not necessarily the fitted pipeline order.
            # Validate the complete feature set before freezing the source order.
            actual_columns = columns_for(stage, "A", spec["columns"])
            if stage not in base_orders:
                base_orders[stage] = actual_columns
            require(actual_columns == base_orders[stage], "Champion input order differs between phases: " + phase + "/" + stage)
            require(spec.get("kind", "logistic") == "logistic", "A-D isolates features on the existing logistic champions")
            model = spec["pipeline"].named_steps["model"]
            require(np.isclose(float(model.C), float(champions[stage]["config"]["C"])), "Champion C is inconsistent")
            if phase == "preaug":
                require(data["fit"].get("complete") is True, "M1 refit is incomplete")
                entry["source_training_rows_sha256"] = data["fit"]["training_rows_sha256"][stage]
                refit = read_json(source / "refit_audit.json")
                fits = [a for a in refit["fits"] if a["stage"] == stage and a["name"] == champions[stage]["name"]]
                require(len(fits) == 1 and fits[0].get("converged") is True, "Original preaug champion did not converge")
                entry["audit"] = fits[0]
            column_audits[phase][stage] = validate_spec_columns(spec, stage, base_orders[stage], entry["audit"])
            inventory[phase][stage] = entry
    full = data["candidates"]
    resolved_schema = schema_manifest(base_orders)
    c = dict(implementation_version="1.1", schema="splitter_feature_contract_v1", **paths, batch_size=int(batch_size), seed=20261010,
             max_iter=5000, tol=1e-4, champions=champions, controls=inventory,
             frozen_inputs=inputs, legacy_code=data["runtime"].common.code_hashes(),
             next_code=code_hashes(paths["next_dir"]), followup_code=code_hashes(paths["followup_dir"]),
             engine_files=engine_files(data), code_sha256=code_hashes(), runtime_versions=versions(),
             feature_schema=resolved_schema, feature_schema_sha256=value_digest(resolved_schema),
             model_input_columns=resolved_schema["model_input_columns"], source_column_audits=column_audits,
             training_membership_sha256=value_digest([membership(g) for g in groups]),
             candidate_membership_sha256=value_digest([membership(g) for g in full]),
             candidate_order_sha256=value_digest([(g["object_id"], g["stage"]) for g in full]),
             keys_sha256=value_digest(list(data["keys"])),
             full_network_universe=dict(objects=len(full), pons=len({g["pon_key"] for g in full}),
                 S2=sum(g["stage"] == "S2" for g in full), S3=sum(g["stage"] == "S3" for g in full), onus=len(data["keys"])),
             phases=list(PHASES), selection_phases=["march", "april", "july"], sensitivity_only_phases=["june"],
             august_use="development confirmation only; no selection/early stopping",
             original_sampling="frozen sample IDs, row order, labels and weights; no background resampling",
             labels="unchanged; strict pre-OM; last allowed sample T-15min",
             daily_hard_cap=None, primary_board="all_objects", training_stop_separate_from_regularization=True)
    with writer_lock(output):
        target = output / "feature_contract.json"
        if target.exists():
            require(read_json(target) == c, "Inputs/rules changed; preserve this run and use a new output")
        else:
            atomic_json(target, c)
        atomic_csv(output / "source_om_ledger.csv", data["ledger"])
    return c


def load_contract(output):
    c = read_json(Path(output) / "feature_contract.json")
    require(c["schema"] == "splitter_feature_contract_v1" and c["code_sha256"] == code_hashes(),
            "Experiment source changed; use a new output and preserve existing results")
    require(c["runtime_versions"] == versions(), "Python/numpy/pandas/sklearn environment changed")
    for name, sha in c["frozen_inputs"].items():
        require(Path(name).is_file() and digest(name) == sha, "Frozen input changed: " + name)
    for field, key in (("next_dir", "next_code"), ("followup_dir", "followup_code")):
        require(code_hashes(c[field]) == c[key], "Installed engine code changed: " + c[field])
    for name, sha in c["engine_files"].items():
        require(Path(name).is_file() and digest(name) == sha, "Feature engine changed: " + name)
    return c


def context(output, with_m1=False):
    c = load_contract(output)
    bridge = load_bridge(c["followup_dir"])
    data = bridge.server_context(c["source_run"], c["legacy_dir"], c["m1_run"] if with_m1 else None,
                                 c["next_dir"] if with_m1 else None)
    require(data["runtime"].common.code_hashes() == c["legacy_code"], "Installed validation code changed")
    groups, _ = training_scope(data)
    require(value_digest([membership(g) for g in groups]) == c["training_membership_sha256"], "Training membership changed")
    require(value_digest([membership(g) for g in data["candidates"]]) == c["candidate_membership_sha256"], "Full topology changed")
    require(value_digest(list(data["keys"])) == c["keys_sha256"], "ONU cache row identity/order changed")
    data.update(contract=c, bridge=bridge, training_candidates=groups)
    return data


def load_control(data, phase, stage):
    c = data["contract"]
    entry = c["controls"][phase][stage]
    if phase == "preaug":
        if "models" not in data:
            other = data["bridge"].server_context(c["source_run"], c["legacy_dir"], c["m1_run"], c["next_dir"])
        else:
            other = data
        spec = dict(other["models"]["selected_preaug"][stage])
        audit = dict(entry["audit"], complete=True, source="frozen_m1_preaug",
                     source_model_sha256=other["fit"]["model_sha256"],
                     source_training_rows_sha256=entry["source_training_rows_sha256"])
    else:
        path = Path(entry["resolved_path"])
        require(digest(path) == entry["sha256"], "Control model overwritten")
        with path.open("rb") as stream:
            spec = pickle.load(stream)
        require(spec.get("training_phase") == phase and spec.get("training_rows_sha256") == entry["source_training_rows_sha256"],
                "Control fold/sample provenance changed")
        audit = dict(entry["audit"], source_model_sha256=entry["sha256"],
                     source_training_rows_sha256=entry["source_training_rows_sha256"])
    from contract_inference import validate_spec_columns
    validate_spec_columns(spec, stage, model_columns(c, stage, "A"), audit)
    return spec, audit


def model_columns(contract, stage, variant):
    """Read the frozen control order; defaults only support local canonical fixtures."""
    from contract_features import columns_for
    schema = contract.get("model_input_columns")
    if schema is None:
        schema = contract.get("feature_schema", {}).get("model_input_columns")
    if schema is None:
        return columns_for(stage, variant)
    actual = list(schema[stage][variant])
    require(actual == columns_for(stage, variant, schema[stage]["A"]), "Frozen model schema changed")
    return actual
