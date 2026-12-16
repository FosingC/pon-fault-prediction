"""M3-E0 fixed-budget screening. No fitting or future-dependent ranking."""
from __future__ import annotations

import hashlib
from math import comb

import numpy as np
import pandas as pd

from e0_compare import METRIC_SIGN, comparable, matching
from e0_inputs import check

# One simple absolute-level reference, individual features and a predeclared tie rule.
REFERENCE = "rx_level"
RULES = ("rx_level", "rx_sync_p95", "rx_negative_fraction",
         "rx_worse_days", "rx_longest_decline", "rx_change", "sync_then_duration")
BUDGETS = (10, 20, 50)


def priorities(frame, rule):
    """Use a stable identifier only within a complete tie. No OM labels are read."""
    keys = ("rx_sync_p95", "rx_worse_days", "rx_change") if rule == "sync_then_duration" else (rule,)
    vals = pd.DataFrame({k: (comparable(frame, k) * METRIC_SIGN[k]).round(10) for k in keys})
    vals = vals[np.isfinite(vals).all(axis=1)].copy()
    vals["stable"] = [hashlib.sha256(("m3-e0-fixed-v1|" + i).encode()).hexdigest() for i in vals.index]
    vals.sort_values([*keys, "stable"], ascending=[False]*len(keys)+[True], inplace=True)
    # Ties include all score components but exclude the arbitrary hash.
    tied = vals[list(keys)].ne(vals[list(keys)].shift()).any(axis=1).cumsum()
    vals["rank"] = np.arange(1, len(vals)+1)
    vals["lo"] = vals["rank"].groupby(tied).transform("min")
    vals["hi"] = vals["rank"].groupby(tied).transform("max")
    return vals.drop(columns="stable")


def chance(n, m, take):
    """Probability of any and all of m marked objects in a uniform sample."""
    check(0 <= m <= n and 0 <= take <= n, "Bad tie pool")
    return 1 - comb(n-m, take)/comb(n, take), comb(take, m)/comb(n, m)


def fixed_k(ranking, events, budget):
    """Retain missing targets in both denominators, including multi-target events."""
    n = len(ranking)
    check(n >= budget, "Insufficient scored candidates for a fixed list")
    cutoff = ranking.iloc[budget-1]
    lo, hi = int(cutoff.lo), int(cutoff.hi)
    above = set(ranking.index[:lo-1])
    tied = set(ranking.index[lo-1:hi])
    selected = set(ranking.index[:budget])
    slots = budget - len(above)
    check(len(selected) == budget and len(tied) >= slots > 0, "Invalid K")
    audit = dict(valid=n, budget=budget, above=len(above), tied=len(tied), seats=slots)
    probs = []
    for ev, group in events.groupby("event_id", sort=True):
        ids = set(group.object_id)
        check(len(ids) == len(group) and ids, "Repeated or empty target in event")
        usable = sum(i in ranking.index for i in ids)
        top, edge = len(ids & above), len(ids & tied)
        pa, pb = chance(len(tied), edge, slots)
        ra, rb = chance(n, usable, budget)
        probs.append(dict(event_id=ev, targets=len(ids), usable=usable,
                          hits=len(ids & selected), any_hit=int(bool(ids & selected)),
                          all_hit=int(ids <= selected), guaranteed=int(bool(top) or edge > len(tied)-slots),
                          possible=int(bool(top+edge)), expected_any=1. if top else pa,
                          expected_all=pb if top+edge == len(ids) else 0.,
                          random_valid_any=ra, random_valid_all=rb if usable == len(ids) else 0.))
    return audit, pd.DataFrame(probs)


def matched(frame, group, excluded, key, when, stage):
    """Same-week unlabeled comparator. Effective-count matching is sensitivity only."""
    ref = frame[~frame.pon_key.isin(excluded)]
    value = comparable(frame, key) * METRIC_SIGN[key]
    for oid in sorted(group.object_id.unique()):
        target = frame.loc[oid]
        nearest = matching(target, ref, maximum=len(ref))
        for variant in ("matched", "same_count_one_per_pon") if key == "rx_sync_p95" else ("matched",):
            control = ref.loc[nearest.index]
            if variant != "matched":
                control = control[control.rx_sync_median_paired.eq(target.rx_sync_median_paired)]
                control = control.drop_duplicates("pon_key")
            valid = value.loc[control.index[:40]].dropna()
            win = np.nan
            if len(valid) >= 5 and np.isfinite(value[oid]):
                diff = value[oid] - valid
                win = float(((diff > 1e-10).astype(float) + .5*(diff.abs() <= 1e-10)).mean())
            yield dict(issue=when, stage=stage, object_id=oid, metric=key, comparison=variant,
                       n_controls=len(valid), win=win)


def save(table, dest, name):
    table.to_csv(dest / (name+".csv"), index=False, float_format="%.12g")


def evaluate(frames, links, guards, dest, budgets=BUDGETS):
    """The ranking universe is the entire fixed cohort, never guards or matched samples."""
    rows, detail, objects, controls, summaries = [], [], [], [], []
    previous = {}
    links = pd.DataFrame(links)
    check(set(links.issue) == set(frames) == set(guards), "Invalid issue set")
    for number, (when, data) in enumerate(sorted(frames.items())):
        check(data.object_id.is_unique, "Repeated candidate")
        for stage in ("S2", "S3"):
            f = data[data.stage.eq(stage)].set_index("object_id").sort_index()
            group = links[links.issue.eq(when) & links.stage.eq(stage)]
            check(not group.empty and set(group.object_id) <= set(f.index), "Missing stage or target")
            rankings = {r:priorities(f, r) for r in RULES}
            for rule, ranking in rankings.items():
                if rule != "sync_then_duration":
                    controls.extend(matched(f, group, guards[when], rule, when, stage))
                keep = set(ranking.index[:max(budgets)]) | set(group.object_id)
                for oid in sorted(keep):
                    rec = ranking.loc[oid] if oid in ranking.index else {}
                    objects.append(dict(issue=when, stage=stage, rule=rule, object_id=oid,
                        rank=rec.get("rank"), best=rec.get("lo"), worst=rec.get("hi")))
                for k in budgets:
                    header = dict(issue=when, stage=stage, rule=rule, k=k, alternate_weeks=int(number%2 == 0))
                    info, result = fixed_k(ranking, group, k)
                    loc = (stage, rule, k)
                    current = set(ranking.index[:k])
                    old = previous.get(loc)
                    previous[loc] = current
                    ref = set(rankings[REFERENCE].index[:k])
                    refhit = group.object_id.isin(ref).groupby(group.event_id).any()
                    result["reference_hit"] = result.event_id.map(refhit).astype(int)
                    result["change_vs_level"] = result.any_hit-result.reference_hit
                    result["new_vs_level"] = result.change_vs_level.eq(1).astype(int)
                    result["lost_vs_level"] = result.change_vs_level.eq(-1).astype(int)
                    result["any_usable"] = result.usable.gt(0).astype(int)
                    result["all_usable"] = result.usable.eq(result.targets).astype(int)
                    rows.append({**header, **info, "scope": len(f), "events":len(result),
                                 "repeat_previous":len(current & old) if old is not None else None,
                                 "new_previous":len(current - old) if old is not None else None,
                                 **result.drop(columns=["event_id"]).sum().to_dict()})
                    detail.append(result.assign(**header))
    ctr = pd.DataFrame(controls)
    merged = links.merge(ctr, on=["issue","stage","object_id"], how="left", validate="many_to_many")
    keys = ["issue", "stage", "metric", "comparison"]
    scores = merged.groupby(keys+["event_id"],as_index=False).agg(
        win=("win","mean"), usable=("win","count"), targets=("object_id","size"),
        prior=("prior_14d_oms_audit","max"), early=("first_week_oms_posthoc","max"))
    scores["all_target_win"] = scores.win.where(scores.usable.eq(scores.targets))
    scores["no_repeat_win"] = scores.win.where(scores.prior.eq(0) & scores.early.eq(0))
    summaries = scores.groupby(keys,as_index=False).agg(events=("win","size"), valid=("win","count"),
        mean_win=("win","mean"), all_valid=("all_target_win","count"), all_mean=("all_target_win","mean"),
        no_repeat_valid=("no_repeat_win","count"), no_repeat_mean=("no_repeat_win","mean"))
    obj = ctr.groupby(keys,as_index=False).agg(n_objects=("win","count"), object_mean=("win","mean"))
    save(summaries.merge(obj,on=keys,validate="one_to_one"), dest, "matched_summary")
    save(ctr,dest,"matched_objects")
    save(scores,dest,"matched_events")
    save(pd.DataFrame(objects),dest,"ranks_and_targets")
    save(pd.concat(detail,ignore_index=True),dest,"event_hits")
    save(pd.DataFrame(rows),dest,"topk")
    return dict(weeks_scored=len(frames), rules=RULES, budgets=budgets, cells=len(rows),
                reference=REFERENCE, mode_note="development_only_no_model_no_raw")


def history_check(frames, links, validation, dest):
    """Earlier, non-overlapping features only. Outcome masks are retrospective diagnostics."""
    import csv
    import io
    import zipfile
    from e0_inputs import pinned
    name = "positive_eligibility_audit.csv"
    if validation.is_file():
        with zipfile.ZipFile(validation) as z:
            raw = z.read(name)
    else:
        raw = (validation/name).read_bytes()
    mapping = list(csv.DictReader(io.StringIO(pinned(raw,name).decode("utf-8-sig"))))
    by_object = {}
    for row in mapping:
        if row["in_full_topology"] == "True":
            by_object.setdefault(row["object_id"], []).append(row["detected_time"])
    tables = {when:f.set_index("object_id") for when,f in frames.items()}
    values = {(when,k):comparable(f,k)*METRIC_SIGN[k] for when,f in tables.items() for k in RULES[:-1]}
    rows = []
    for target in links:
        when, oid = target["issue"], target["object_id"]
        prior = str(pd.Timestamp(when)-pd.Timedelta(days=14))
        if prior not in tables:
            continue
        end = pd.Timestamp(prior).normalize()
        start = end-pd.Timedelta(days=14)
        check(end == pd.Timestamp(when).normalize()-pd.Timedelta(days=14), "Overlapping reference")
        prior_count = sum(str(start)<=dt<str(end) for dt in by_object.get(oid,[]))
        for key in RULES[:-1]:
            score = values[when,key].loc[oid]
            old = values[prior,key].loc[oid]
            ok = np.isfinite(score) and np.isfinite(old)
            win = (.5 if abs(score-old)<=1e-10 else float(score>old)) if ok else np.nan
            rows.append(dict(issue=when,reference_issue=prior,event_id=target["event_id"],object_id=oid,
                stage=target["stage"],metric=key,reference_oms=prior_count,
                recent_oms=target["prior_14d_oms_audit"],early_oms=target["first_week_oms_posthoc"],
                win=win,clean_reference_win=win if prior_count==0 else np.nan))
    check(rows, "No earlier non-overlapping reference")
    save(pd.DataFrame(rows),dest,"self_history_posthoc")
