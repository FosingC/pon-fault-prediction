"""Standalone inference: requires only this package, numpy/pandas/sklearn.

No training run, source OM ledger or original cache path is opened here.
"""
from __future__ import annotations
import hashlib
import importlib
import json
import pickle
import platform
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from contract_features import VARIANTS, columns_for, iter_feature_sets

def require(condition, message):
    if not condition:
        raise ValueError(message)

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def validate_spec_columns(spec, stage, expected_columns=None, source_audit=None):
    """Never relabel a fitted pipeline to a different feature order."""
    variant = spec.get('contract_variant', 'A')
    actual = list(spec['columns'])
    base_size = 62 if stage == 'S2' else 186
    resolved = columns_for(stage, variant, actual[:base_size])
    require(actual == resolved, 'Model quality columns/order changed: '+stage+'/'+variant)
    if expected_columns is not None:
        require(actual == list(expected_columns), 'Frozen model input order changed: '+stage+'/'+variant)
    pipeline = spec['pipeline']
    names = getattr(pipeline, 'feature_names_in_', None)
    if names is None and hasattr(pipeline, 'named_steps'):
        steps = list(pipeline.named_steps.values())
        names = getattr(steps[0], 'feature_names_in_', None) if steps else None
    names_checked = names is not None
    if names_checked:
        require(list(names) == actual, 'Pipeline feature_names_in_ differs from model column order: '+stage)
    width = getattr(pipeline, 'n_features_in_', None)
    if width is not None:
        require(int(width) == len(actual), 'Pipeline input width differs from columns: '+stage)
    recorded = (source_audit or {}).get('columns_sha256', spec.get('input_columns_sha256'))
    column_hash = hashlib.sha256(json.dumps(actual, ensure_ascii=False).encode()).hexdigest()
    if recorded is not None:
        require(recorded == column_hash, 'Training audit column hash differs from model order: '+stage)
    require(names_checked or recorded is not None, 'Cannot prove the fitted model input order: '+stage)
    canonical = columns_for(stage,variant)
    return dict(columns=len(actual), columns_sha256=column_hash, pipeline_feature_names_checked=names_checked,
                training_audit_hash_checked=recorded is not None, differs_from_extractor_order=actual != canonical)

def membership_signature(candidates):
    fields = [dict(object_id=str(g['object_id']), stage=str(g['stage']), pon_key=str(g['pon_key']),
                   splitter_core_id=str(g['splitter_core_id']), control_basis=str(g['control_basis']),
                   affected=sorted(int(x) for x in g['affected']), controls=sorted(int(x) for x in g['controls'])) for g in candidates]
    return hashlib.sha256(json.dumps(fields, sort_keys=True, default=str, allow_nan=False).encode()).hexdigest()

def load_package(folder):
    """Load a trusted local package; pickle files must come from this experiment."""
    import sklearn
    folder = Path(folder).resolve()
    manifest = json.loads((folder / 'inference_manifest.json').read_text())
    versions = dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__)
    require(manifest['runtime_versions'] == versions, 'Inference environment differs from training')
    for name, sha in manifest['files'].items():
        require(Path(name).name == name and digest(folder / name) == sha, 'Inference package file changed: '+name)
    require(digest(Path(__file__)) == manifest['files']['contract_inference.py'] and
            digest(Path(sys.modules['contract_features'].__file__)) == manifest['files']['contract_features.py'],
            'Imported inference code differs from packaged code; start a clean Python process')
    backend = sys.modules.get('model_backends')
    if backend is not None:
        require(digest(backend.__file__) == manifest['files']['model_backends.py'], 'Different backend already imported')
    if str(folder) not in sys.path:
        sys.path.insert(0,str(folder))
    importlib.import_module('model_backends')
    with (folder/'models.pkl').open('rb') as stream:
        bundle = pickle.load(stream)
    with (folder/'topology.pkl').open('rb') as stream:
        topology = pickle.load(stream)
    require(bundle['phase'] == manifest['phase'] and digest(folder/'models.pkl') == manifest['model_sha256'], 'Wrong phase/model bytes')
    key_hash = hashlib.sha256(json.dumps(list(topology['keys']), sort_keys=True, default=str, allow_nan=False).encode()).hexdigest()
    require(key_hash == manifest['key_order_sha256'], 'ONU row order changed')
    require(membership_signature(topology['candidates']) == manifest['candidate_membership_sha256'], 'Wrong topology snapshot')
    for variant, parts in bundle['models'].items():
        for stage, spec in parts.items():
            require(spec['contract_variant'] == variant, 'Wrong model variant in package')
            expected = bundle['feature_schema']['model_input_columns'][stage][variant]
            validate_spec_columns(spec, stage, expected)
    return dict(models=bundle['models'], candidates=topology['candidates'], keys=topology['keys'], manifest=manifest)

def predict_window(package, offline, present, batch_size=2048):
    require(offline.shape == present.shape == (len(package['keys']),96), 'Wrong ONU cache row count/order')
    return score_arrays(offline,present,package['candidates'],package['models'],batch_size)

def score_arrays(offline, present, candidates, models, batch_size=2048):
    """All candidates share each cache read and variant feature calculation."""
    ids = [g["object_id"] for g in candidates]
    require(len(set(ids)) == len(ids), "Duplicate candidate IDs")
    for parts in models.values():
        for stage, spec in parts.items():
            validate_spec_columns(spec, stage)
    positions = {v: i for i, v in enumerate(ids)}
    scores = {name: np.full(len(ids), np.nan) for name in models}
    observed = np.full(len(ids), -1, dtype=np.int64)
    seen = np.zeros(len(ids), dtype=bool)
    stages = np.asarray([g["stage"] for g in candidates])
    variants = tuple(dict.fromkeys(spec.get("contract_variant", name) for name, parts in models.items() for spec in parts.values()))
    require(set(variants) <= set(VARIANTS), "Inference package has no valid variant definition")
    for sets in iter_feature_sets(offline, present, candidates, batch_size=batch_size, variants=variants):
        exemplar = next(iter(sets.values()))
        indices = np.asarray([positions[x] for x in exemplar.object_id], dtype=int)
        require(len(indices) == len(set(indices)) and not seen[indices].any(), "Duplicate feature rows")
        require(np.array_equal(stages[indices], exemplar.stage.astype(str)), "Feature stage mismatch")
        seen[indices] = True
        observed[indices] = exemplar.affected_observed_24h.to_numpy(dtype=np.int64)
        for name, parts in models.items():
            for stage, spec in parts.items():
                variant = spec.get("contract_variant", name)
                frame = sets[variant]
                require(frame.object_id.tolist() == exemplar.object_id.tolist(), "Variant sample order changed")
                part = frame.loc[frame.stage.eq(stage)]
                if part.empty:
                    continue
                values = part.loc[:, spec["columns"]]
                require(not np.isinf(values.to_numpy(dtype=float)).any(), "Infinite input features")
                pipeline = spec["pipeline"]
                probabilities = np.asarray(pipeline.predict_proba(values), dtype=float)
                classes = np.asarray(pipeline.classes_)
                positive = np.flatnonzero(classes == 1)
                require(len(positive) == 1 and probabilities.shape == (len(part), len(classes)), "Invalid probability output")
                idx = np.asarray([positions[x] for x in part.object_id], dtype=int)
                scores[name][idx] = probabilities[:, positive[0]]
    require(seen.all() and (observed >= 0).all(), "Feature engine omitted full-network candidates")
    for name, values in scores.items():
        require(np.isfinite(values).all() and ((values >= 0) & (values <= 1)).all(), "Invalid/nonfinite score: " + name)
    return scores, observed
