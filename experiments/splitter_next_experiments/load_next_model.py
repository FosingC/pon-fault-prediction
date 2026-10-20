"""Inference for a trusted M1 model package, without retraining or changing inputs."""
from __future__ import annotations

import importlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np

from backup_models import _versions
from support import digest, require


def load(output):
    output = Path(output).resolve()
    manifest = json.loads((output / "inference_manifest.json").read_text())
    require(manifest["schema"] == "splitter_next_inference_v1", "Wrong inference package")
    require(_versions() == manifest["runtime_versions"], "Inference dependency versions differ from training")
    path, backend = output / "model_sets.pkl", output / "runtime/model_backends.py"
    require(digest(path) == manifest["model_sha256"] and digest(backend) == manifest["backend_sha256"], "Inference artifact changed")
    if "model_backends" in sys.modules:
        require(digest(sys.modules["model_backends"].__file__) == manifest["backend_sha256"], "A different model backend is loaded")
    else:
        sys.path.insert(0, str(backend.parent))
        importlib.import_module("model_backends")
    with path.open("rb") as stream:
        models = pickle.load(stream)["model_sets"]
    require({k:sorted(v) for k,v in models.items()} == manifest["model_stages"], "Inference model identities changed")
    require({k:{s:v["columns"] for s,v in stages.items()} for k,stages in models.items()} == manifest["columns"],
            "Inference feature order changed")
    return models


def predict(models, name, stage, features):
    require(name in models and stage in models[name], "Unsupported model/stage")
    spec = models[name][stage]
    require(set(spec["columns"]) <= set(features), "Missing frozen feature columns")
    values = features[spec["columns"]].replace([np.inf, -np.inf], np.nan)
    probability = np.asarray(spec["pipeline"].predict_proba(values), dtype=float)
    classes = np.asarray(spec["pipeline"].classes_)
    positive = np.flatnonzero(classes == 1)
    require(len(positive) == 1 and probability.shape == (len(values), len(classes)) and np.isfinite(probability).all(),
            "Invalid probability output")
    return probability[:, int(positive[0])]
