"""Read the audited August replay. Rank positions always come from the full board."""
from __future__ import annotations

import ast
import csv
import gzip
import hashlib
import json
import math
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

STEP = timedelta(minutes=15)
LEADS = (0, 15, 30, 60, 90, 120, 180, 360)
SMOKE = ("8/140", "8/412", "8/147", "8/6")
ZERO = {"8/140", "8/181", "8/412", "8/413", "8/418", "8/492", "8/537"}
OBSERVED = {"8/" + n for n in "6 88 116 135 147 154 185 241 256 271 375 378 407 416 441 462 509 541 672 739 771 787".split()}
# These digests bind the adapter to the review for which the 29 cases were identified.
AUDIT_SHA = "abc4820afbb13fa588b7092e514fc2de6b9cd1d7d086d05af1a9f3c334428a44"
SELECTION_SHA = "a3092ce94b1a830ef3d41ae03968f2ae117c81d7750e0d5db96e0c2b438c4f9d"
PACKAGE_MANIFEST_SHA = "2c6ba534f3f4e904b98e2b42a653fad81a12ccc0b962aed9dfd87f0c8aa911e9"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
        return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def records(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def primary_board(row):
    return row["model_name"] == "A" and row["board"] == "all_objects"


def read_audit(root):
    pointer = read_json(root / "preaug_month_latest.json")
    folder = root / "scores" / "preaug" / "month" / Path(pointer["directory"]).name
    check(sha(folder / "score_audit.json") == AUDIT_SHA, "August score audit differs from the reviewed version")
    audit = read_json(folder / "score_audit.json")
    check(audit["complete"] and audit["anchors_complete"] and
          audit["expected_anchors"] == audit["committed_anchors"] == 2976, "Incomplete August replay")
    for name in ("target_trajectories.csv.gz", "top50.csv.gz", "score_ties.csv", "source_cohort.csv",
                 "score_contract.json", "replay_manifest.csv"):
        check(sha(folder / name) == audit["export_hashes"][name], "Replay export changed: " + name)
    definition = read_json(folder / "score_contract.json")
    check(pointer["signature"] == audit["signature"] == definition["signature"] and
          definition["model_sha256"] == audit["model_sha256"], "Replay pointer/model mismatch")
    selection = read_json(root / "selection_audit.json")
    check(sha(root / "selection_audit.json") == read_json(root / "selection_commit.json")["sha256"] == SELECTION_SHA
          and selection["choices"] == {"S2": "A", "S3": "A"}, "Selection seal or selected models changed")
    contract = read_json(root / "feature_contract.json")
    fit = read_json(root / "models/preaug/fit_audit.json")
    check(digest(contract) == selection["contract_sha256"] == fit["contract_sha256"] and
          fit["complete"] and fit["model_sha256"] == audit["model_sha256"], "Fit/selection contract mismatch")
    return folder, contract, audit


def read_stamps(folder, signature):
    days = {}
    for i, row in enumerate(records(folder / "replay_manifest.csv")):
        expected = datetime(2026, 8, 1) + STEP * i
        check(row["signature"] == signature and row["anchor"] == str(expected), "Invalid month grid")
        for day, stamp in ast.literal_eval(row["cache_stamps"]).items():
            check(days.setdefault(day, stamp) == stamp, "Different cache versions for " + day)
    check(i + 1 == 2976, "Month manifest truncated")
    return days


def read_cases(folder, audit):
    cohort = {r["event_id"]: r for r in records(folder / "source_cohort.csv")}
    trajectories = defaultdict(lambda: defaultdict(list))
    for r in records(folder / "target_trajectories.csv.gz"):
        if primary_board(r):
            trajectories[r["event_id"]][r["object_id"]].append(r)
    check(len(cohort) == 85 and len(trajectories) == 65, "Calendar denominator changed")
    cases = {}
    for eid, groups in trajectories.items():
        src = cohort[eid]
        ref = src["reference_no"]
        detected = datetime.fromisoformat(src["detected_time"])
        before = detected - timedelta(microseconds=1)
        end = before.replace(minute=before.minute // 15 * 15, second=0, microsecond=0)
        primary = [r for group in groups.values() for r in group if r["is_primary_decision"] == "True"]
        check(len(primary) == len(groups) == int(src["mapped_target_objects"]), "Target count mismatch " + ref)
        if min(float(r["rank"]) for r in primary) <= 50:
            continue
        seen = sum(int(r["affected_observed_24h"]) > 0 for r in primary)
        check(ref in (OBSERVED if seen else ZERO) and ref not in cases, "Unexpected event grouping " + ref)
        case = dict(event_id=eid, reference_no=ref, detected_time=str(detected), primary_time=str(end),
                    event_group="observed_miss" if seen else "no_observation",
                    formal_eligible=src["formal_eligible"] == "True",
                    complete_stage_mapping=src["complete_stage_mapping"] == "True",
                    source_splitter_count=int(src["splitter_count"]), mapping_flags=src["review_reasons"],
                    mapped_objects=len(groups), observed_objects_24h=seen)
        targets = []
        for obj, rows in sorted(groups.items()):
            rows.sort(key=lambda r: r["decision_time"])
            check(len(rows) == 25, "Expected T-360 through T inclusive for " + obj)
            stage = rows[-1]["stage"]
            identity = dict(object_id=obj, stage=stage, pon_key=rows[-1]["pon_key"],
                            affected_onus=int(rows[-1]["affected_onus"]), control_onus=int(rows[-1]["control_onus"]))
            points = []
            for i, r in enumerate(rows):
                anchor = end - (24 - i) * STEP
                lead = (detected - anchor).total_seconds() / 60
                check(r["decision_time"] == str(anchor) and r["event_decision_time"] == str(end)
                      and r["latest_allowed_sample_time"] == str(anchor - STEP)
                      and r["detected_time"] == str(detected) and r["reference_no"] == ref
                      and r["stage"] == stage and (r["is_primary_decision"] == "True") == (i == 24)
                      and 0 < lead <= 375 and int(r["universe_size"]) == audit["full_network_universe"][stage],
                      "Trajectory time, stage or population mismatch " + ref)
                points.append(dict(decision_time=str(anchor), sample_time=str(anchor - STEP),
                                   offset_minutes=(24 - i) * 15, actual_lead_minutes=lead,
                                   within_6h=lead <= 360, rank=int(float(r["rank"])), risk_score=float(r["risk_score"]),
                                   observed_24h=int(r["affected_observed_24h"])))
            targets.append(dict(identity=identity, points=points))
        cases[ref] = dict(meta=case, targets=targets)
    check(set(cases) == ZERO | OBSERVED and sum(len(c["targets"]) for c in cases.values()) == 31,
          "Expected 7+22 events and 31 object-event pairs")
    return cases


def add_cutoffs(folder, cases):
    keys = {(p["decision_time"], t["identity"]["stage"]) for c in cases.values()
            for t in c["targets"] for p in t["points"]}
    ties = {(r["decision_time"], r["stage"]): r for r in records(folder / "score_ties.csv") if primary_board(r)}
    # Stream the large all-board export once, keeping only the required rank-50 objects.
    boundary = {}
    with gzip.open(folder / "top50.csv.gz", "rt", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        cols = {name: header.index(name) for name in header}
        for row in reader:
            if row[cols["rank"]] not in ("50", "50.0") or row[cols["model_name"]] != "A" or row[cols["board"]] != "all_objects":
                continue
            key = row[cols["decision_time"]], row[cols["stage"]]
            if key in keys:
                check(key not in boundary, "Duplicate board boundary " + str(key))
                boundary[key] = dict(zip(header, row))
    check(set(boundary) == keys, "Missing full-network rank 50")
    for case in cases.values():
        for target in case["targets"]:
            for p in target["points"]:
                key = p["decision_time"], target["identity"]["stage"]
                r, tie = boundary[key], ties[key]
                threshold = float(r["risk_score"])
                gap = threshold - p["risk_score"]
                check(threshold == float(tie["top50_threshold_score"]) and math.isfinite(gap)
                      and (gap == 0 or (gap > 0) == (p["rank"] > 50)), "Score/rank mismatch " + str(key))
                p.update(cutoff_id=r["object_id"], cutoff_score=threshold, cutoff_ties=int(tie["top50_threshold_ties"]),
                         score_shortfall=gap, rank_minus_50=p["rank"] - 50,
                         lost_cutoff_tie=gap == 0 and p["rank"] > 50)


def rank_summary(points):
    recent = [p for p in points if p["within_6h"]]
    best = min(recent, key=lambda p: p["rank"])
    last = points[-1]
    entries = [p for p in recent if p["rank"] <= 50]
    confirmed = [b for a, b in zip(recent, recent[1:]) if a["rank"] <= 50 and b["rank"] <= 50]
    return dict(primary_rank=last["rank"], primary_score=last["risk_score"], primary_cutoff=last["cutoff_score"],
                score_shortfall=last["score_shortfall"], cutoff_id=last["cutoff_id"],
                cutoff_ties=last["cutoff_ties"], lost_cutoff_tie=last["lost_cutoff_tie"],
                observed_24h=last["observed_24h"], best_rank_6h=best["rank"], best_time_6h=best["decision_time"],
                top50_points_6h=len(entries), first_top50_6h=entries[0]["decision_time"] if entries else None,
                last_top50_6h=entries[-1]["decision_time"] if entries else None,
                confirmation_6h=confirmed[0]["decision_time"] if confirmed else None,
                first_at_left_boundary=recent[0]["rank"] <= 50,
                score_change_from_best=last["risk_score"] - best["risk_score"],
                cutoff_change_from_best=last["cutoff_score"] - best["cutoff_score"])


def load_replay(root):
    folder, contract, audit = read_audit(root)
    cases = read_cases(folder, audit)
    add_cutoffs(folder, cases)
    return cases, read_stamps(folder, audit["signature"]), contract, audit
