"""M3-E0 frozen inputs. No model weights are loaded or fitted."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import pickle
import zipfile
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

ISSUES = (datetime(2026, 2, 16, 9), datetime(2026, 3, 2, 9))
WEEK = timedelta(days=7)
STEP = timedelta(minutes=15)
EXPECTED = [(33, 25, 36, 33), (22, 19, 35, 30)]
PINS = {
    "source_om_ledger.csv": "78e3ed97e86d83b77a53c51032b1c4c99111b6c01cb3f4d2ca68125a1f215fb1",
    "positive_eligibility_audit.csv": "06d03ddc3a2671c37112c63c42ecd5eef3b507e4ddec21a33375cbef8a189c95",
    "training_candidates.pkl": "ab66b3adad79845c0eb6e82a2e9e98607422bd182a8b96853039725bbb5cc70a",
    "topology.pkl": "5ea9b866ac07b54f422dd39910d610db90de4dfb5e9aae95413dcf26f17a4be9",
    "packaged_topology": "87277dbb6a90560adf2c4c314238594d7eb7e6494631ff41cbd6c2db9df0f5c2",
    "keys": "bc61db8c5927cf290677d1be1788b76ff2bc6c48793ba5d6630292768a79ca64",
    "training_members": "d951c933e300bfdfeb0fcd4eaf77433f7ce62aba23091a9f1cd6c60ea9fa326d",
    "legacy_scope_pons.csv": "84945f0a395a026692ed6e6de1cd046ed15ad6792027a3a0b881d6120240a6f7",
    "legacy_cache_manifest.csv": "b621471d52de6a5a053b91acc27d0a9c1ec33246af07d320018c73f8d2d8e0b5",
}


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def hashfile(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for part in iter(lambda: f.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def digest(value):
    return sha(json.dumps(value, sort_keys=True, default=str, allow_nan=False).encode())


def get_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))


def write_json(p, data):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2,
                              allow_nan=False, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, p)


def csvrows(b):
    return list(csv.DictReader(io.StringIO(b.decode("utf-8-sig"))))


def dump_csv(p, rows):
    check(rows, f"No rows to export for {p.name}")
    tmp = p.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8-sig") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    tmp.replace(p)


def pinned(b, name):
    check(sha(b) == PINS[name], "Wrong frozen input or changed bytes: " + name)
    return b


def calendar():
    periods = []
    for issue in ISSUES:
        end = issue.replace(hour=0)
        periods.append(dict(issue=str(issue), start=str(end-2*WEEK), cutoff=str(end),
                            label_start=str(issue+WEEK), label_end=str(issue+2*WEEK)))
    return periods


def label_data(validation):
    def table(name):
        if validation.is_file():
            with zipfile.ZipFile(validation) as z:
                b = z.read(name)
        else:
            b = (validation / name).read_bytes()
        return csvrows(pinned(b, name))
    source = table("source_om_ledger.csv")
    mapping = table("positive_eligibility_audit.csv")
    ledgers, links, counts, guards = [], [], [], {}
    for period, expected in zip(calendar(), EXPECTED):
        issue = period["issue"]
        group = {r["event_id"]: r for r in source
                 if period["label_start"] <= r["detected_time"] < period["label_end"]}
        targets = defaultdict(list)
        guarded = set()
        first_week = defaultdict(set)
        prior = defaultdict(set)
        for row in mapping:
            event = row["event_id"]
            if issue <= row["detected_time"] < period["label_start"] and row["in_full_topology"] == "True":
                first_week[row["object_id"]].add(event)
            if period["start"] <= row["detected_time"] < period["cutoff"] and row["in_full_topology"] == "True":
                prior[row["object_id"]].add(event)
            if event not in group:
                continue
            check(row["in_training_scope"] == row["in_full_topology"] == "True"
                  and row["detected_time"] == group[event]["detected_time"], "Target identity changed")
            targets[event].append(row)
        for event, r in group.items():
            ids = targets.get(event, [])
            check(len({t["object_id"] for t in ids}) == len(ids) == int(r["mapped_target_objects"])
                  and bool(ids) == (r["status"] == "rankable"), "Event accounting mismatch")
            for col in ("candidate_pons_json", "confirmed_pons_json"):
                guarded.update(json.loads(r[col] or "[]"))
            ledger = dict(issue=issue, om="OM " + r["reference_no"], event_id=event,
                          source_mapping_status=r["mapping_status"],
                          complete_stage_mapping=r["complete_stage_mapping"] or "unknown",
                          detected_time=r["detected_time"], mapped=len(ids), status=r["status"])
            ledgers.append(ledger)
            for t in ids:
                guarded.add(t["pon_key"])
                links.append(dict(**ledger, stage=t["stage"], object_id=t["object_id"],
                                  pon_key=t["pon_key"], event_weight=1.0 / len(ids),
                                  first_week_oms_posthoc=len(first_week[t["object_id"]]),
                                  prior_14d_oms_audit=len(prior[t["object_id"]])))
        selected = [v for v in links if v["issue"] == issue]
        actual = (len(group), len(targets), len(selected), len({t["object_id"] for t in selected}))
        check(actual == expected, f"Unexpected {issue} counts {actual}")
        counts.append(dict(**period, source=len(group), mapped=len(targets),
                           links=len(selected), positive_objects=actual[-1],
                           first_week_overlap_links=sum(t["first_week_oms_posthoc"] > 0 for t in selected),
                           prior_14d_overlap_links=sum(t["prior_14d_oms_audit"] > 0 for t in selected),
                           s2_events=len({x["event_id"] for x in selected if x["stage"]=="S2"}),
                           s3_events=len({x["event_id"] for x in selected if x["stage"]=="S3"})))
        guards[issue] = guarded
    return ledgers, links, counts, guards


class ArraysOnly(pickle.Unpickler):
    def find_class(self, module, name):
        check((module, name) in {
            ("numpy._core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "scalar"),
            ("numpy.core.multiarray", "_reconstruct"), ("numpy.core.multiarray", "scalar"),
            ("numpy._core.numeric", "_frombuffer"), ("numpy.core.numeric", "_frombuffer"),
            ("numpy", "dtype"), ("numpy", "ndarray")}, f"Unsupported topology type {module}.{name}")
        return super().find_class(module, name)


def load_topology(path):
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            buf = pinned(z.read("topology.pkl"), "packaged_topology")
    else:
        buf = pinned(path.read_bytes(), "topology.pkl")
    obj = ArraysOnly(io.BytesIO(buf)).load()
    check(len(obj["keys"]) == 975885 and len(obj["candidates"]) == 225672 and
          digest(list(obj["keys"])) == PINS["keys"], "Topology key order or count mismatch")
    return obj


def member(g):
    result = {k: str(g[k]) for k in ("pon_key", "object_id", "stage", "splitter_core_id", "control_basis")}
    result.update({k: sorted(map(int, g[k])) for k in ("affected", "controls")})
    return result


def training(path):
    buf = pinned(path.read_bytes(), "training_candidates.pkl")
    data = ArraysOnly(io.BytesIO(buf)).load()
    if isinstance(data, dict):
        data = data.get("candidates", data.get("training_candidates"))
    check(isinstance(data, list) and len(data) == 4590, "Expected the original 4590 training objects")
    groups = [member(g) for g in data]
    check(len({g["pon_key"] for g in groups}) == 346 and digest(groups) == PINS["training_members"],
          "Wrong frozen training members")
    return groups


def compact(topology, groups, links):
    """Keep all ONU keys in training PONs, including those not assigned to an S3."""
    ids = {r["object_id"] for r in groups}
    full = {r["object_id"]: r for r in topology["candidates"] if r["object_id"] in ids}
    check(len(ids) == len(groups) == len(full), "Candidate identity mismatch")
    pons = {g["pon_key"] for g in groups}
    keep = [i for i, (pon, _) in enumerate(topology["keys"]) if pon in pons]
    keys = [tuple(map(str, topology["keys"][i])) for i in keep]
    check(len(keys) == len(set(keys)), "Duplicate physical ONU key")
    remap = {old: i for i, old in enumerate(keep)}
    selected = {}
    for g in groups:
        oid = g["object_id"]
        check(member(full[oid]) == g, "Training topology membership mismatch")
        local = {**g, **{k: [remap[n] for n in g[k]] for k in ("affected", "controls")}}
        a, c = local["affected"], local["controls"]
        check(a and len(set(a+c)) == len(a+c) and all(keys[n][0] == g["pon_key"] for n in a+c),
              "Invalid member or control")
        selected[oid] = local
    for t in links:
        g = selected.get(t["object_id"])
        check(g and g["stage"] == t["stage"] and g["pon_key"] == t["pon_key"], "Missing target group")
    return dict(keys=keys, indices=keep, groups=selected)
