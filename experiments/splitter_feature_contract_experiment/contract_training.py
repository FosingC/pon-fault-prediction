"""Frozen-sample feature bank and separate A-D logistic model artifacts."""
from __future__ import annotations

import pickle
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

import contract_io as io
from contract_features import BASE_COLUMNS, VARIANTS, columns_for, iter_feature_sets, schema_manifest


def frame_digest(frame):
    # Same values, column order and row order, including datetime dtype metadata.
    return io.value_digest(dict(columns=list(frame.columns), dtypes=[str(t) for t in frame.dtypes],
                               values=pd.util.hash_pandas_object(frame, index=False).to_numpy().tobytes().hex()))


def sample_digest(frame):
    io.require(set(io.SAMPLE_COLUMNS) <= set(frame.columns), "Missing frozen sample metadata")
    return frame_digest(frame.loc[:, io.SAMPLE_COLUMNS])


def validate_rows(frame, stage):
    io.require(len(frame) > 0 and frame.sample_id.is_unique, "Empty or duplicate frozen training rows")
    sample_digest(frame)
    io.require(frame.stage.eq(stage).all(), "Training row stage changed")
    io.require(frame.weight.eq(1.0).all(), "Preserve original unit sample weights")
    io.require(set(frame.is_positive.unique()) == {0, 1}, "Training needs both frozen classes")
    io.require(set(BASE_COLUMNS) <= set(frame.columns), "Frozen training data lacks original 186 columns")


def union_rows(data):
    """Freeze the union once; overlapping folds cannot alter an existing sample."""
    pieces, provenance = [], {}
    for phase in io.PHASES:
        for stage in ("S2", "S3"):
            frame = data["runtime"].common.load_training_rows(data["contract"]["source_run"], phase, stage)
            validate_rows(frame, stage)
            provenance[f"{phase}/{stage}"] = dict(sample_manifest_sha256=sample_digest(frame), rows=len(frame),
                source_training_rows_sha256=data["runtime"].benchmark._rows_signature(frame))
            pieces.append(frame.loc[:, [*io.SAMPLE_COLUMNS, *BASE_COLUMNS]])
    joined = pd.concat(pieces, ignore_index=True)
    hashes = pd.util.hash_pandas_object(joined, index=False)
    check = pd.DataFrame(dict(sample_id=joined.sample_id.to_numpy(), signature=hashes.to_numpy()))
    io.require(check.groupby("sample_id").signature.nunique().le(1).all(), "Same sample differs across frozen folds")
    result = joined.drop_duplicates("sample_id", keep="first").reset_index(drop=True)
    io.require(not result.duplicated(["decision_time", "object_id"]).any(), "Multiple labels for the same object/anchor")
    return result, provenance


def bank_files(output, anchor):
    folder = Path(output) / "training_bank" / "anchors"
    stem = pd.Timestamp(anchor).strftime("%Y%m%dT%H%M%S")
    return folder / (stem + ".pkl"), folder / (stem + ".json")


def _bank_proof(output, data, anchor, old_rows, stamps):
    path, marker = bank_files(output, anchor)
    if not marker.exists():
        return None
    meta = io.read_json(marker)
    expected = dict(contract_sha256=io.value_digest(data["contract"]), anchor=str(pd.Timestamp(anchor)),
                    sample_manifest_sha256=sample_digest(old_rows), cache_stamps=stamps)
    io.require(all(meta.get(k) == v for k, v in expected.items()), "Training bank inputs/cache changed: " + str(anchor))
    io.require(meta.get("legacy_A_parity_passed") is True and path.is_file() and io.digest(path) == meta["sha256"], "Damaged/unverified training bank")
    return meta


def validate_legacy_parity(old_rows, frame):
    by_id = frame.set_index("object_id")
    io.require(by_id.index.is_unique and set(by_id.index) == set(old_rows.object_id), "Feature bank omitted/added training objects")
    actual = by_id.loc[old_rows.object_id, list(BASE_COLUMNS)].to_numpy(dtype=float)
    expected = old_rows.loc[:, BASE_COLUMNS].to_numpy(dtype=float)
    okay = np.isclose(actual, expected, atol=1e-10, rtol=1e-10, equal_nan=True)
    bad = np.argwhere(~okay)
    failures = [dict(sample_id=str(old_rows.iloc[int(r)].sample_id), column=BASE_COLUMNS[int(c)],
                     expected=str(expected[r,c]), actual=str(actual[r,c])) for r,c in bad[:30]]
    return dict(passed=not len(bad), cells=int(actual.size), mismatched_cells=int(len(bad)), examples=failures)


def prepare_training_bank(output):
    output = Path(output).resolve()
    data = io.context(output)
    common, c = data["runtime"].common, data["contract"]
    rows, provenance = union_rows(data)
    groups = {g["object_id"]: g for g in data["training_candidates"]}
    io.require(set(rows.object_id) <= groups.keys(), "Frozen row outside frozen training topology")
    anchors = list(rows.groupby("decision_time", sort=True))
    windows = []
    for anchor, part in anchors:
        status, problems, _ = common.window_status(c["source_run"], anchor)
        windows.append(dict(anchor=str(pd.Timestamp(anchor)), status=status, problems=str(problems), rows=len(part)))
    with io.writer_lock(output):
        io.atomic_csv(output / "training_window_audit.csv", pd.DataFrame(windows))
        io.require(all(w["status"] == "ready" for w in windows),
            "Frozen training windows unavailable. No samples dropped; inspect training_window_audit.csv. Restore caches before fitting B-D.")
        manifests = []
        for i, (anchor, part) in enumerate(anchors, 1):
            part = part.reset_index(drop=True)
            _, _, stamps = common.window_status(c["source_run"], anchor)
            previous = _bank_proof(output, data, anchor, part, stamps)
            if previous:
                manifests.append(previous)
                continue
            selected = [groups[x] for x in part.object_id]
            offline, present, compact, read_stamps = data["bridge"].read_group_window(data, anchor, selected)
            io.require(stamps == read_stamps, "Training cache changed before feature calculation")
            batches = {v: [] for v in VARIANTS}
            for sets in iter_feature_sets(offline, present, compact, batch_size=c["batch_size"]):
                for v in VARIANTS:
                    batches[v].append(sets[v])
            frames = {v: pd.concat(parts, ignore_index=True) for v, parts in batches.items()}
            parity = validate_legacy_parity(part, frames["A"])
            if not parity["passed"]:
                io.atomic_json(output / "training_parity_failure.json", dict(anchor=str(anchor), **parity))
            io.require(parity["passed"], "Recomputed A differs from frozen 186 training columns. BLOCKED; inspect training_parity_failure.json")
            saved = {}
            for v, frame in frames.items():
                io.require(frame.object_id.is_unique and set(frame.object_id) == set(part.object_id), "Variant sample mismatch")
                ordered = frame.set_index("object_id").loc[part.object_id].reset_index()
                saved[v] = pd.concat([part.loc[:, io.SAMPLE_COLUMNS].reset_index(drop=True),
                    ordered.loc[:, [*BASE_COLUMNS, *[x for x in ordered.columns if "__quality__" in x]]].reset_index(drop=True)], axis=1)
                io.require(sample_digest(saved[v]) == sample_digest(part), "Variant changed labels/order/weights")
            io.require(stamps == common.window_status(c["source_run"], anchor)[2], "Cache changed during training features")
            path, marker = bank_files(output, anchor)
            io.atomic_pickle(path, saved)
            meta = dict(contract_sha256=io.value_digest(c), anchor=str(pd.Timestamp(anchor)),
                sample_manifest_sha256=sample_digest(part), cache_stamps=stamps, sha256=io.digest(path),
                rows=len(part), legacy_A_parity_passed=True, feature_hashes={v:frame_digest(f) for v,f in saved.items()})
            io.atomic_json(marker, meta)
            manifests.append(meta)
            print(f"[contract training bank] {i}/{len(anchors)} {anchor} rows={len(part)} A-D shared", flush=True)
        audit = dict(complete=True, contract_sha256=io.value_digest(c), unique_rows=len(rows), anchors=len(anchors),
            sample_manifest_sha256=sample_digest(rows), frozen_folds=provenance, checkpoints=manifests,
            raw_metrics=["offline", "present"], resampled=False, legacy_A_parity_passed=True)
        io.atomic_json(output / "training_bank_audit.json", audit)
        return audit


def phase_frames(output, data, phase, stage):
    c, common = data["contract"], data["runtime"].common
    bank = io.read_json(Path(output) / "training_bank_audit.json")
    io.require(bank["complete"] and bank["contract_sha256"] == io.value_digest(c), "Prepare the complete training feature bank first")
    old = common.load_training_rows(c["source_run"], phase, stage)
    validate_rows(old, stage)
    provenance = bank["frozen_folds"][f"{phase}/{stage}"]
    io.require(provenance["source_training_rows_sha256"] == data["runtime"].benchmark._rows_signature(old)
               and provenance["sample_manifest_sha256"] == sample_digest(old), "Frozen source samples changed")
    pieces = {v: [] for v in VARIANTS}
    wanted = set(old.sample_id)
    for anchor in sorted(pd.to_datetime(old.decision_time).unique()):
        path, marker = bank_files(output, anchor)
        meta = io.read_json(marker)
        status, _, stamps = common.window_status(c["source_run"], anchor)
        io.require(status == "ready" and meta["cache_stamps"] == stamps and meta["contract_sha256"] == io.value_digest(c)
                   and io.digest(path) == meta["sha256"] and meta["legacy_A_parity_passed"], "Stale/damaged training feature bank")
        with path.open("rb") as stream:
            frames = pickle.load(stream)
        for v in VARIANTS:
            frame = frames[v]
            io.require(frame_digest(frame) == meta["feature_hashes"][v], "Bank feature content changed")
            pieces[v].append(frame.loc[frame.sample_id.isin(wanted)])
    result = {}
    for v, frames in pieces.items():
        joined = pd.concat(frames, ignore_index=True)
        io.require(joined.sample_id.is_unique and set(joined.sample_id) == wanted, "Training rows dropped/added")
        joined = joined.set_index("sample_id", drop=False).loc[old.sample_id].reset_index(drop=True)
        io.require(sample_digest(joined) == sample_digest(old), "Training sample metadata/order changed")
        result[v] = joined
    return old, result


def fit_phase(output, phase):
    io.require(phase in io.PHASES, "Unknown training phase")
    output = Path(output).resolve()
    data = io.context(output, with_m1=phase == "preaug")
    c, rt = data["contract"], data["runtime"]
    folder = output / "models" / phase
    if (folder / "fit_audit.json").exists():
        return load_phase(output, phase)[1]
    audits, models, sample_hashes, old_hashes, row_counts = [], {v:{} for v in VARIANTS}, {}, {}, {}
    with io.writer_lock(output):
        for stage in ("S2", "S3"):
            old, frames = phase_frames(output, data, phase, stage)
            old_hashes[stage] = rt.benchmark._rows_signature(old)
            sample_hashes[stage], row_counts[stage] = sample_digest(old), len(old)
            control, control_audit = io.load_control(data, phase, stage)
            io.require(control_audit["source_training_rows_sha256"] == old_hashes[stage], "A was trained on different rows")
            _, weights = rt.backend.balanced_weights(old.is_positive.to_numpy(dtype=int))
            weight_hash = rt.backend._array_digest(weights)
            if control_audit.get("effective_weights_sha256"):
                io.require(control_audit["effective_weights_sha256"] == weight_hash, "A effective weights differ")
            for v in VARIANTS:
                frame, columns = frames[v], io.model_columns(c, stage, v)
                signature = io.value_digest(dict(contract=io.value_digest(c), phase=phase, stage=stage, variant=v,
                    samples=sample_hashes[stage], features=frame_digest(frame[columns]), config=c["champions"][stage]["config"]))
                model_path, marker = folder / f"{stage}_{v}.pkl", folder / f"{stage}_{v}.json"
                if marker.exists():
                    meta = io.read_json(marker)
                    io.require(meta["signature"] == signature and io.digest(model_path) == meta["sha256"], "Model checkpoint overwritten")
                    with model_path.open("rb") as stream:
                        spec = pickle.load(stream)
                    audit = meta["audit"]
                else:
                    if v == "A":
                        spec, audit = dict(control), dict(control_audit, reused_frozen_control=True)
                    else:
                        spec, audit = rt.backend.fit_model(frame, columns, "logistic", dict(c["champions"][stage]["config"]),
                            seed=c.get("seed",20261010), max_iter=c.get("max_iter",5000), tol=c.get("tol",1e-4))
                        io.require(audit.get("effective_weights_sha256") == weight_hash, "Variant changed effective label weights")
                    io.require(audit.get("converged") is True, "Nonconverged candidate cannot publish: " + stage + "/" + v)
                    # A keeps its original columns and pipeline. Reordering only
                    # column metadata would change the meaning of fitted weights.
                    io.require(list(spec["columns"]) == columns, "Fitted model input order changed")
                    from contract_inference import validate_spec_columns
                    spec = dict(spec, contract_variant=v)
                    column_proof = validate_spec_columns(spec, stage, columns, audit)
                    spec.update(input_columns_sha256=column_proof["columns_sha256"],
                                contract_variant=v, stage=stage, training_phase=phase,
                                feature_group="feature_contract_"+v, sample_manifest_sha256=sample_hashes[stage])
                    io.atomic_pickle(model_path, spec)
                    io.atomic_json(marker, dict(signature=signature, sha256=io.digest(model_path), audit=audit))
                io.require(audit.get("converged") is True and spec["columns"] == columns and spec["contract_variant"] == v,
                           "Incomplete/mixed variant model checkpoint")
                models[v][stage] = spec
                audits.append(dict(phase=phase, stage=stage, variant=v, columns=len(columns), rows=len(frame),
                    sample_manifest_sha256=sample_hashes[stage], source_training_rows_sha256=old_hashes[stage],
                    feature_matrix_sha256=frame_digest(frame[columns]), training_rows_sha256=frame_digest(frame),
                    model_columns=columns, model_columns_sha256=spec["input_columns_sha256"],
                    effective_weights_sha256=weight_hash, model_sha256=io.digest(model_path), training_audit=audit))
                print(f"[contract fit] {phase}/{stage}/{v} rows={len(frame)} columns={len(columns)} converged=True", flush=True)
        io.atomic_pickle(folder / "models.pkl", dict(schema="feature_contract_models_v1", phase=phase, models=models,
            contract_sha256=io.value_digest(c), feature_schema=c.get("feature_schema", schema_manifest()), runtime_versions=io.versions()))
        runtime = output / "runtime"
        runtime.mkdir(parents=True, exist_ok=True)
        for source in (Path(c["legacy_dir"]) / "model_backends.py", Path(__file__).parent / "contract_features.py"):
            dest = runtime / source.name
            if dest.exists():
                io.require(io.digest(dest) == io.digest(source), "Saved inference dependency changed")
            else:
                shutil.copyfile(source, dest)
        audit = dict(complete=True, phase=phase, contract_sha256=io.value_digest(c), runtime_versions=io.versions(),
            model_sha256=io.digest(folder / "models.pkl"), source_training_rows_sha256=old_hashes,
            sample_manifest_sha256=sample_hashes, training_rows=row_counts, fits=audits,
            inference_runtime_sha256={p.name:io.digest(p) for p in runtime.glob("*.py")})
        io.atomic_json(folder / "fit_audit.json", audit)
        io.atomic_csv(folder / "training_audit.csv", pd.DataFrame([{**{k:v for k,v in a.items() if k != "training_audit"},
            "converged":a["training_audit"].get("converged"), "stop_reason":a["training_audit"].get("stop_reason"),
            "training_stopping":str(a["training_audit"].get("stopping")), "regularization":str(a["training_audit"].get("regularization"))} for a in audits]))
        return audit


def load_phase(output, phase):
    c = io.load_contract(output)
    folder = Path(output) / "models" / phase
    audit = io.read_json(folder / "fit_audit.json")
    io.require(audit["complete"] and audit["contract_sha256"] == io.value_digest(c) and audit["runtime_versions"] == io.versions(), "Model package contract changed")
    io.require(io.digest(folder / "models.pkl") == audit["model_sha256"], "Model package overwritten")
    for name, sha in audit["inference_runtime_sha256"].items():
        io.require(io.digest(Path(output) / "runtime" / name) == sha, "Inference dependency overwritten")
    io.context(output)  # imports the frozen actual backend before deserializing
    with (folder / "models.pkl").open("rb") as stream:
        bundle = pickle.load(stream)
    io.require(bundle["contract_sha256"] == io.value_digest(c) and bundle["phase"] == phase, "Wrong model package")
    for v in VARIANTS:
        for stage in ("S2", "S3"):
            from contract_inference import validate_spec_columns
            validate_spec_columns(bundle["models"][v][stage], stage, io.model_columns(c, stage, v))
    return bundle["models"], audit
