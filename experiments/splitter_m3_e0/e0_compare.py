"""Post-hoc effect sizes; labels never enter the feature builder."""
from __future__ import annotations

from collections import defaultdict
import numpy as np
import pandas as pd

from e0_inputs import check, digest
from e0_signals import DIRECTIONS

METRIC_SIGN = {**DIRECTIONS, "parent_rx_change":-1, "contrast_rx_change":-1,
               "child_rx_negative_fraction":1, "rx_small_sensitivity":-1}
CONTEXT = ["tx_change","ds_log_change","us_log_change","recv_error_deviation",
           "tx_discard_deviation","err_ratio_change"]


def pon_comparisons(frames, links, guards):
    """Descriptive cross-PON measurements. One row per metric and distinct PON/week."""
    rows = []
    for when,frame in frames.items():
        pons = frame.drop_duplicates("pon_key").set_index("pon_key")
        positives = {t["pon_key"] for t in links if t["issue"]==when}
        background = pons[~pons.index.isin(guards[when])]
        for metric in CONTEXT+["rx_change","coverage_change","offline_deviation"]:
            values = background["pon_"+metric].dropna().to_numpy()
            for p in sorted(positives):
                own = pons.at[p,"pon_"+metric]
                q = DIRECTIONS[metric]*(own-values)
                rows.append(dict(issue=when,pon_key=p,metric=metric,own=own,
                    n_unlabeled_pons=len(values),background_median=np.median(values) if len(values) else np.nan,
                    win_tie_half=np.mean((q>1e-10)+.5*(np.abs(q)<=1e-10))
                                  if len(values)>=5 and np.isfinite(own) else np.nan))
    return pd.DataFrame(rows)


def comparable(frame, metric):
    result = frame[metric].copy()
    if metric.startswith("rx_") and metric!="rx_small_sensitivity":
        result = result.where(frame.rx_supported.eq(1))
    elif metric=="contrast_rx_change":
        result = result.where(frame.rx_supported.eq(1) & frame.peer_rx_supported.eq(1))
    elif metric=="parent_rx_change":
        result = result.where(frame.parent_rx_supported.eq(1))
    elif metric.startswith("offline_") or metric=="counter_fall_rate":
        result = result.where(frame.offline_paired.mul(2).ge(frame.members))
    return result.where(frame.no_rows.eq(0))


def matching(own, background, maximum=40):
    # Match only on pre-period availability and topology size, never on recent degradation.
    dist = (np.abs(np.log2(background.members/own.members)) +
            4*np.abs(background.coverage_before-own.coverage_before))
    nearby = (background.members.between(own.members/2, 2*own.members) &
              (background.coverage_before-own.coverage_before).abs().le(.20))
    return dist[nearby].sort_values(kind="stable").iloc[:maximum]


def compare(frames, groups, links, guards, dest):
    check(len(frames)==2, "Expected two evaluation cross sections")
    frames = {t:f.sort_values("object_id").set_index("object_id",drop=False) for t,f in frames.items()}
    check(all(f.index.is_unique and set(f.index)==set(groups) for f in frames.values()),
          "Inconsistent candidate scope")
    by_object = defaultdict(list)
    other_targets = defaultdict(set)
    for t in links:
        by_object[t["issue"], t["object_id"]].append(t)
        other_targets[t["event_id"]].update(groups[t["object_id"]]["affected"])
    objectives = {k for k in by_object}
    pairs, contrasts, om_report, samples = [], [], [], []
    for when,frame in frames.items():
        alternative, = [k for k in frames if k!=when]
        cross = frames[alternative]
        valid = {metric:comparable(frame,metric) for metric in METRIC_SIGN}
        other_valid = {metric:comparable(cross,metric) for metric in METRIC_SIGN}
        for stage in ["S2","S3"]:
            subset = frame[frame.stage.eq(stage)]
            background = subset[~subset.pon_key.isin(guards[when])]
            candidates = [oid for oid in subset.index if (when,oid) in objectives]
            check(len(candidates)>0, "No targets in " + stage)
            # Independent, deterministic random comparator. Sampling does not call unlabeled rows normal.
            random_order = sorted(background.index, key=lambda oid: digest([20261215,when,stage,oid]))
            picked = random_order[:max(100,40*len(candidates))]
            for oid in candidates+picked:
                refs = by_object.get((when,oid),[])
                samples.append(dict(issue=when,stage=stage,object_id=oid,
                    sample_role="mapped_OM" if refs else "unlabeled",
                    positive_event_weight=sum(x["event_weight"] for x in refs),
                    source_events=len(refs)))
            for oid in candidates:
                target = subset.loc[oid]
                chosen = matching(target, background)
                ids = list(chosen.index)
                identity = dict(issue=when,stage=stage,object_id=oid)
                repeat = (alternative,oid) in objectives
                refs = by_object[when,oid]
                overlap = max(len(set(groups[oid]["controls"]) & other_targets[x["event_id"]]) for x in refs)
                for other, dist in chosen.items():
                    pairs.append(dict(**identity,matched_id=other,distance=dist,
                        size=target.members,matched_size=background.at[other,"members"],
                        early_coverage=target.coverage_before,
                        matched_early_coverage=background.at[other,"coverage_before"]))
                for t in refs:
                    om_report.append(dict(**t,control_basis=target.control_basis,
                        same_event_peer_overlap_posthoc=len(set(groups[oid]["controls"]) &
                                                            other_targets[t["event_id"]]),
                        n_background=len(ids),same_id_other_week_has_target=int(repeat),
                        **{k:target[k] for k in ["members","seen_before","seen_now","no_rows",
                          "rx_paired","rx_supported","rx_small_sensitivity","peer_rx_supported","offline_paired",
                          "coverage_before","coverage_now","rx_change","peer_rx_change","contrast_rx_change",
                          "parent_rx_change","rx_change_p10","rx_sync_p95","missing_run_hours",
                          "offline_deviation","ds_log_change","us_log_change","recv_error_deviation",
                          "context_available","context_suspect","other_scope_olt_coverage","silent_slots","silent_with_peer",
                          "silent_with_olt_silence","eligible_s3","child_rx_negative_fraction","upstream_basis"]}))
                clean = [i for i in ids if frame.at[i,"context_available"] and not frame.at[i,"context_suspect"]] \
                        if target.context_available and not target.context_suspect else []
                for metric,sign in METRIC_SIGN.items():
                    if metric=="child_rx_negative_fraction" and stage!="S2":
                        continue
                    val = valid[metric][oid]
                    peer = target.get("peer_"+metric,np.nan)
                    if (metric.startswith("rx_") and metric!="rx_small_sensitivity" and not target.peer_rx_supported or
                        (metric.startswith("offline_") or metric=="counter_fall_rate")
                            and target.peer_offline_paired*2<target.peer_members or
                        target.peer_no_rows):
                        peer = np.nan
                    for name, values in (
                        ("matched", valid[metric].loc[ids].dropna().to_numpy()),
                        ("matched_excluding_shared_silence", valid[metric].loc[clean].dropna().to_numpy()),
                        ("random", valid[metric].loc[picked].dropna().to_numpy()),
                        ("same_object_other_week_posthoc", np.array([other_valid[metric][oid] if not repeat else np.nan])),
                        ("topology_peer",np.array([peer]))):
                        if name=="topology_peer" and metric not in DIRECTIONS and metric!="rx_small_sensitivity":
                            continue
                        values = values[np.isfinite(values)]
                        ok = np.isfinite(val) and len(values)>=(5 if name.startswith("matched") or name=="random" else 1)
                        q = sign*(val-values) if ok else None
                        contrasts.append(dict(**identity,metric=metric,direction=sign,comparison=name,
                            own=val,comparator_median=np.median(values) if len(values) else np.nan,
                            n_valid=len(values),peer_overlap_posthoc=overlap,
                            directed_diff=sign*(val-np.median(values)) if ok else np.nan,
                            win_tie_half=np.mean((q>1e-10)+.5*(np.abs(q)<=1e-10)) if ok else np.nan))
    records = pd.DataFrame(contrasts)
    check(len(om_report)==len(links) and
          np.isclose(sum(x["positive_event_weight"] for x in samples),len({t["event_id"] for t in links})),
          "Event weights not conserved")
    def save(df,name):
        df.to_csv(dest/(name+".csv"),index=False,encoding="utf-8-sig",float_format="%.10g")
    save(pd.DataFrame(samples),"sample_inventory")
    save(pon_comparisons(frames,links,guards),"pon_context")
    save(pd.DataFrame(pairs,columns=["issue","stage","object_id","matched_id","distance","size",
         "matched_size","early_coverage","matched_early_coverage"]),"matched_pairs")
    save(pd.DataFrame(om_report),"event_targets")
    save(records,"object_comparisons")
    # Restore per-event overlap (the object-level maximum can cover multiple events).
    exploded = pd.DataFrame(om_report)[["event_id","stage","issue","object_id",
        "same_event_peer_overlap_posthoc","first_week_oms_posthoc","prior_14d_oms_audit"]].merge(
        records, on=["stage","issue","object_id"],how="left",validate="many_to_many")
    group = ["issue","stage","metric","comparison"]
    ev = exploded.groupby(group+["event_id"],as_index=False).agg(
        mapped_targets=("object_id","size"), usable_targets=("directed_diff","count"),
        signed_effect=("directed_diff","mean"), win_tie_half=("win_tie_half","mean"),
        peer_overlap=("same_event_peer_overlap_posthoc","max"),
        early_om=("first_week_oms_posthoc","max"),prior_om=("prior_14d_oms_audit","max"))
    ev["fully_usable"] = ev.usable_targets.eq(ev.mapped_targets)
    ev["win_complete"] = ev.win_tie_half.where(ev.fully_usable)
    ev["win_no_early_om"] = ev.win_tie_half.where(ev.early_om.eq(0))
    ev["win_no_overlap"] = ev.win_tie_half.where(ev.peer_overlap.eq(0))
    ev["win_no_prior_om"] = ev.win_tie_half.where(ev.prior_om.eq(0))
    save(ev,"event_comparisons")
    summary = ev.groupby(group,as_index=False).agg(
        mapped_events=("event_id","size"),valid_events=("signed_effect","count"),
        usable_target_links=("usable_targets","sum"),fully_usable_events=("fully_usable","sum"),
        valid_no_early_om=("win_no_early_om","count"),mean_no_early_om=("win_no_early_om","mean"),
        valid_no_overlap=("win_no_overlap","count"),mean_no_overlap=("win_no_overlap","mean"),
        valid_no_prior_om=("win_no_prior_om","count"),mean_no_prior_om=("win_no_prior_om","mean"),
        mean_fully_usable=("win_complete","mean"),median_signed_effect=("signed_effect","median"),
        mean_win_tie_half=("win_tie_half","mean"),same_event_peer_overlap=("peer_overlap",lambda x:(x>0).sum()))
    objects = records.groupby(group,as_index=False).agg(positive_objects=("object_id","size"),
        valid_objects=("directed_diff","count"),object_mean_win=("win_tie_half","mean"))
    summary = summary.merge(objects,on=group,validate="one_to_one")
    summary["shared_metric_caution"] = summary.metric.isin(CONTEXT)
    save(summary,"signal_summary")
    screen = summary.groupby(group[1:],as_index=False).agg(
        weeks_with_values=("mean_win_tie_half","count"),weeks_above_half=("mean_win_tie_half",lambda x:(x>.5).sum()),
        min_valid_events=("valid_events","min"),valid_events=("valid_events","sum"),
        mapped_events=("mapped_events","sum"),min_weekly_mean_win=("mean_win_tie_half","min"),
        min_object_win=("object_mean_win","min"),min_complete_win=("mean_fully_usable","min"),
        weeks_fully_usable=("mean_fully_usable","count"))
    screen["both_weeks_above_half"] = screen.weeks_above_half.eq(2)
    screen["shared_metric_caution"] = screen.metric.isin(CONTEXT)
    screen.loc[screen.weeks_with_values.lt(2),["min_weekly_mean_win","min_object_win"]] = np.nan
    screen.loc[screen.weeks_fully_usable.lt(2),"min_complete_win"] = np.nan
    save(screen,"two_week_screen")
    # A descriptive screen; no fitted model, tests of significance or threshold optimization.
    return dict(event_links=len(links),positive_object_weeks=len(by_object),matched_pairs=len(pairs),
                positives_without_five_matches=len({(r["issue"],r["object_id"]) for r in om_report
                                                   if r["n_background"]<5}),
                no_rows_links=sum(int(r["no_rows"]) for r in om_report),
                all_targets_small_events=int(pd.DataFrame(om_report).groupby("event_id").members.max().lt(3).sum()),
                peer_overlap_links=sum(int(r["same_event_peer_overlap_posthoc"]>0) for r in om_report),
                rx_supported_links=sum(int(r["rx_supported"]) for r in om_report))
