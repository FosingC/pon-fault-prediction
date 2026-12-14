"""Per-object evidence. Keep the 96-slot A formula separate from diagnostic statistics."""
from __future__ import annotations

from datetime import datetime
from itertools import groupby
import warnings

import numpy as np

from frozen_inputs import compact_group, lr_rows
from replay_evidence import LEADS, STEP, check, rank_summary


def number(x):
    return float(x) if np.isfinite(x) else None


def median(x):
    finite = x[np.isfinite(x)]
    return float(np.median(finite)) if finite.size else None


def age(mask):
    positions = np.flatnonzero(mask)
    return 15 * (len(mask) - int(positions[-1])) if positions.size else None


def longest(mask):
    return max((sum(1 for _ in run) for state, run in groupby(mask) if state), default=0)


def baseline(values):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(values, axis=1)


def diff(x, y):
    return None if x is None or y is None else x - y


def bits(mask):
    return "".join("1" if flag else "0" for flag in mask)


def snapshot(values, seen, end):
    """end is exclusive. Each point has its own causal 18-hour baseline."""
    win = values[:, end-96:end]
    masks = seen[:, end-96:end]
    current = win[:, -1]
    history = win[:, :72]
    support = np.isfinite(history).sum(axis=1)
    delta = current - baseline(history)
    paired = int(np.isfinite(delta).sum())
    n = len(current)
    return dict(members=n, present=int(masks[:, -1].sum()), numeric=int(np.isfinite(current).sum()),
                present_fraction=float(masks[:, -1].mean()) if n else None,
                observed_24h=int(masks.any(axis=1).sum()), finite_24h=int(np.isfinite(win).any(axis=1).sum()),
                baseline_usable=int((support > 0).sum()), baseline_single=int((support == 1).sum()),
                paired=paired, delta_median=median(delta), positive=int((delta > 0).sum()) if paired else None,
                negative=int((delta < 0).sum()) if paired else None,
                positive_fraction_paired=float((delta > 0).sum() / paired) if paired else None,
                negative_fraction_paired=float((delta < 0).sum() / paired) if paired else None,
                max_delta=float(np.nanmax(delta)) if paired else None,
                current_median=median(current), counter_decreases=int((current < win[:, -2]).sum()),
                consecutive_numeric_pairs=int((np.isfinite(current) & np.isfinite(win[:, -2])).sum()))


def cohort_stats(x, seen):
    win, masks = x[:, -96:], seen[:, -96:]
    history = win[:, :72]
    recent = win[:, -24:]
    finite = np.isfinite(win)
    support = np.isfinite(history).sum(axis=1)
    deltas = recent - baseline(history)[:, None]
    paired = np.isfinite(deltas)
    comparable = np.isfinite(win[:, -25:-1]) & np.isfinite(recent)
    decreases = (recent < win[:, -25:-1]) & comparable
    lost = masks[:, :72].any(axis=1) & ~masks[:, -4:].any(axis=1)
    return dict(members=len(win), observed_onus_24h=int(masks.any(axis=1).sum()),
                present_cells_24h=int(masks.sum()), present_slots_24h=int(masks.any(axis=0).sum()),
                effective_counter_cells_24h=int(finite.sum()), numeric_slots_24h=int(finite.any(axis=0).sum()),
                present_without_counter_24h=int((masks & ~finite).sum()),
                observed_onus_6h=int(masks[:, -24:].any(axis=1).sum()),
                numeric_onus_6h=int(finite[:, -24:].any(axis=1).sum()),
                numeric_onus_1h=int(finite[:, -4:].any(axis=1).sum()),
                baseline_valid_onus=int((support > 0).sum()), baseline_single_onus=int((support == 1).sum()),
                paired_onus_6h=int(paired.any(axis=1).sum()), paired_onus_1h=int(paired[:, -4:].any(axis=1).sum()),
                paired_slots_6h=int(paired.any(axis=0).sum()), positive_cells_6h=int((deltas > 0).sum()),
                negative_cells_6h=int((deltas < 0).sum()), delta_median_6h=median(deltas),
                adjacent_decreases_6h=int(decreases.sum()), consecutive_numeric_pairs_6h=int(comparable.sum()),
                baseline_seen_but_absent_last_hour=int(lost.sum()),
                longest_all_missing_slots_24h=longest(~masks.any(axis=0)),
                last_present_age_min_30h=age(seen.any(axis=0)), last_numeric_age_min_30h=age(np.isfinite(x).any(axis=0)),
                observed_before_24h=int(seen[:, :24].any(axis=1).sum()))


def by_onu(identity, times, values, seen, group, rows):
    out = []
    for role in ("affected", "controls"):
        for i in group[role]:
            x, mask = values[i], seen[i]
            base = x[24:96]
            m = median(base)
            d = x[-24:] - m if m is not None else np.full(24, np.nan)
            out.append(dict(identity, role=role, cache_row=int(rows[i]), first_slot=str(times[0]), last_slot=str(times[-1]),
                            present_mask_120="b" + bits(mask), numeric_mask_120="b" + bits(np.isfinite(x)),
                            present_slots_24h=int(mask[-96:].sum()), numeric_slots_24h=int(np.isfinite(x[-96:]).sum()),
                            longest_missing_slots_24h=longest(~mask[-96:]), last_present_age_min_30h=age(mask),
                            last_numeric_age_min_30h=age(np.isfinite(x)), baseline_support=int(np.isfinite(base).sum()),
                            baseline_median=m, last_counter=number(x[-1]), last_delta=number(d[-1]),
                            **{f"delta_T_minus_{(24-j)*15}m": number(value) for j, value in enumerate(d)},
                            min_delta_6h=number(np.min(d[np.isfinite(d)])) if np.isfinite(d).any() else None,
                            max_delta_6h=number(np.max(d[np.isfinite(d)])) if np.isfinite(d).any() else None,
                            positive_cells_6h=int((d > 0).sum()), negative_cells_6h=int((d < 0).sum()),
                            longest_positive_run_6h=longest(d > 0),
                            adjacent_decreases_6h=int((x[-24:] < x[-25:-1]).sum())))
    return out


def contribution_rows(identity, target, result, comparator):
    names = result["names"]
    check(names == comparator["names"], "Different LR feature orders")
    now = result["contributions"][-1]
    against = comparator["contributions"][-1]
    difference = against - now
    check(abs(float(difference.sum()) - float(comparator["logits"][-1] - result["logits"][-1])) < 1e-9,
          "Rank-50 feature contributions do not explain the logit gap")
    rows, drivers = [], []
    best = min((i for i, p in enumerate(target["points"]) if p["within_6h"]), key=lambda i: target["points"][i]["rank"])
    current_x, boundary_x = result["inputs"].iloc[-1], comparator["inputs"].iloc[-1]
    for idx in np.argsort(-np.abs(difference), kind="stable"):
        name = str(names[idx])
        source_name = name.removeprefix("missingindicator_")
        check(source_name in current_x.index, "Unknown transformed feature " + name)
        rows.append(dict(identity, cutoff_id=target["points"][-1]["cutoff_id"], feature=name,
                         is_missing_indicator=name != source_name, input_target=number(current_x[source_name]),
                         input_cutoff=number(boundary_x[source_name]), standardized_target=float(result["transformed"][-1, idx]),
                         standardized_cutoff=float(comparator["transformed"][-1, idx]),
                         target_logit_contribution=float(now[idx]), cutoff_logit_contribution=float(against[idx]),
                         cutoff_minus_target_logit=float(difference[idx]),
                         target_change_since_best=float(now[idx] - result["contributions"][best, idx])))
    for i, point in enumerate(target["points"]):
        if point["offset_minutes"] not in LEADS and i != best:
            continue
        v = result["contributions"][i]
        for direction, sign in (("up", 1), ("down", -1)):
            indices = [j for j in np.argsort(-sign * v, kind="stable") if sign * v[j] > 0][:5]
            for j in indices:
                drivers.append(dict(identity, decision_time=point["decision_time"], offset_minutes=point["offset_minutes"],
                                    best_in_6h=i == best, direction=direction, feature=str(names[j]),
                                    logit_contribution=float(v[j]), intercept=result["intercept"]))
    return rows, drivers


def evidence_flags(meta, rank, own, other, pon_size, pon_observed, olt_size, olt_observed, curve):
    flags = []
    if not meta["complete_stage_mapping"]:
        flags.append("partial_mapping")
    if meta["mapping_flags"]:
        flags.append("source_mapping_review")
    if not own["observed_onus_24h"]:
        flags.append("no_target_rows_24h")
        if own["observed_before_24h"]:
            flags.append("visible_24_to_30h_before_decision")
        if not pon_size:
            flags.append("no_other_frozen_pon_members")
        elif pon_observed:
            flags.append("other_pon_members_visible")
        else:
            flags.append("whole_frozen_pon_absent")
        if not olt_size:
            flags.append("no_other_pon_on_olt")
        else:
            flags.append("other_pons_on_olt_visible" if olt_observed else "other_pons_on_olt_absent")
    elif not own["numeric_onus_6h"]:
        flags.append("no_numeric_counter_6h")
    elif not own["paired_onus_6h"]:
        flags.append("no_usable_own_baseline_6h")
    elif not own["paired_onus_1h"]:
        flags.append("no_usable_delta_last_hour")
    if own["baseline_single_onus"]:
        flags.append("single_sample_baseline")
    if own["negative_cells_6h"]:
        flags.append("negative_vs_baseline")
    if own["adjacent_decreases_6h"]:
        flags.append("counter_fell_between_adjacent_samples")
    if not other["members"]:
        flags.append("no_frozen_control_members")
    elif not other["paired_onus_6h"]:
        flags.append("no_usable_control_delta_6h")
    if any(p["target_positive"] and p["target_delta_median"] is not None and p["target_delta_median"] <= 0
           for p in curve if p["within_6h"]):
        flags.append("positive_subset_with_nonpositive_median")
    if own["paired_slots_6h"] and not own["positive_cells_6h"] and not own["negative_cells_6h"]:
        flags.append("all_available_target_deltas_zero")
    if rank["top50_points_6h"]:
        flags.append("earlier_top50_then_dropped")
    if rank["lost_cutoff_tie"]:
        flags.append("lost_cutoff_tie")
    return flags


def older_presence(cache, end, indices):
    """Optional context outside the primary 24h, limited to stamped replay dates."""
    days = []
    observed = set()
    available = hits = 0
    latest = None
    for offset in range(1, 7):
        right = end - 96 * offset * STEP
        left = max(right - 96 * STEP, datetime(2026, 7, 31))
        if left >= right:
            break
        n = int((right - left) / STEP)
        entry = dict(start=str(left), stop_exclusive=str(right), slots=n)
        try:
            times, _, seen, _ = cache.read(right, indices, n, presence_only=True)
        except (ValueError, KeyError, OSError) as exc:
            days.append(dict(entry, status="unavailable", error_type=type(exc).__name__))
            continue
        active = np.flatnonzero(seen.any(axis=1))
        observed.update(active.tolist())
        slots = np.flatnonzero(seen.any(axis=0))
        available += n
        hits += len(slots)
        if latest is None and len(slots):
            latest = times[int(slots[-1])]
        days.append(dict(entry, status="checked", target_onus_seen=len(active), slots_seen=len(slots)))
    summary = dict(prior_24h_to_7d_slots_checked=available, prior_24h_to_7d_slots_seen=hits,
                   prior_24h_to_7d_onus_seen=len(observed), prior_latest_seen=str(latest) if latest else None,
                   prior_history_complete=available == 576)
    return summary, days


def diagnose_target(runtime, cache, meta, target):
    ident = target["identity"]
    end = datetime.fromisoformat(meta["primary_time"])
    group = runtime["groups"][ident["object_id"]]
    pon = group["pon_key"]
    check(group["stage"] == ident["stage"] and pon == ident["pon_key"] and
          len(group["affected"]) == ident["affected_onus"] and len(group["controls"]) == ident["control_onus"],
          "Frozen target membership mismatch " + ident["object_id"])
    rows = runtime["pon_rows"][pon]
    local = compact_group(group, rows)
    affected, controls = local["affected"], local["controls"]
    rest = np.setdiff1d(np.arange(len(rows)), affected)
    times, x, seen, network_counts = cache.read(end, rows)
    own = cohort_stats(x[affected], seen[affected])
    peer = cohort_stats(x[controls], seen[controls])
    rank = rank_summary(target["points"])
    result = lr_rows(runtime, local, x, seen)
    expected = [p["risk_score"] for p in target["points"]]
    errors = np.abs(result["scores"] - expected)
    check(float(errors.max()) <= 1e-10 and np.array_equal(result["observed"], [p["observed_24h"] for p in target["points"]])
          and own["observed_onus_24h"] == rank["observed_24h"],
          f'A score or coverage mismatch {meta["reference_no"]} {ident["object_id"]}, max error {errors.max()}')
    cutoff = runtime["groups"][rank["cutoff_id"]]
    check(cutoff["stage"] == ident["stage"], "Cutoff from another stage")
    boundary_rows = sorted(set(map(int, cutoff["affected"])) | set(map(int, cutoff["controls"])))
    _, cx, cm, _ = cache.read(end, boundary_rows, 96)
    comparator = lr_rows(runtime, compact_group(cutoff, boundary_rows), cx, cm)
    cutoff_error = abs(float(comparator["scores"][-1]) - rank["primary_cutoff"])
    check(cutoff_error <= 1e-10, f'Rank-50 score mismatch {rank["cutoff_id"]} error={cutoff_error}')
    ids = dict(event_id=meta["event_id"], reference_no=meta["reference_no"], **ident)
    gap, drivers = contribution_rows(ids, target, result, comparator)
    curve = []
    for i, point in enumerate(target["points"]):
        s = snapshot(x[affected], seen[affected], 96 + i)
        c = snapshot(x[controls], seen[controls], 96 + i)
        curve.append(dict(ids, **point, recomputed_score=float(result["scores"][i]), score_error=float(errors[i]),
                          control_basis=local["control_basis"], logit=float(result["logits"][i]),
                          **{"target_" + k: v for k, v in s.items()}, **{"peer_" + k: v for k, v in c.items()},
                          delta_median_contrast=diff(s["delta_median"], c["delta_median"]),
                          present_fraction_contrast=diff(s["present_fraction"], c["present_fraction"]),
                          positive_fraction_contrast=diff(s["positive_fraction_paired"], c["positive_fraction_paired"])))
    # The wider OLT slice is needed only for actually unseen targets, including mixed events.
    history, days = {}, []
    olt_n = olt_visible = None
    wider_counts = [None] * 120
    if not rank["observed_24h"]:
        history, days = older_presence(cache, end, group["affected"])
        other_rows = sorted(set(runtime["olt_rows"][pon.split("|")[0]]) - set(rows))
        _, _, wide, _ = cache.read(end, other_rows, presence_only=True)
        olt_n, olt_visible = len(other_rows), int(wide[:, -96:].any(axis=1).sum())
        wider_counts = wide.sum(axis=0).tolist()
    pon_visible = int(seen[rest, -96:].any(axis=1).sum())
    flags = evidence_flags(meta, rank, own, peer, len(rest), pon_visible, olt_n, olt_visible, curve)
    if history:
        if history["prior_24h_to_7d_onus_seen"]:
            flags.append("observed_in_earlier_history")
        elif history["prior_history_complete"]:
            flags.append("no_rows_in_all_7_days")
        if not history["prior_history_complete"]:
            flags.append("limited_prior_history")
    comparable = [p for p in curve if p["within_6h"] and p["target_paired"] and p["peer_paired"]]
    equal = [p for p in comparable if p["delta_median_contrast"] == 0 and p["positive_fraction_contrast"] == 0
             and p["present_fraction_contrast"] == 0]
    if len(comparable) == 24 and len(equal) == 24:
        flags.append("same_median_positive_fraction_and_coverage_all_24_points")
    gap_up = max(gap, key=lambda row: row["cutoff_minus_target_logit"])
    summary = dict(meta, **ident, **rank, **history, comparable_peer_slots_6h=len(comparable),
                   equal_peer_summary_slots_6h=len(equal), control_basis=local["control_basis"], other_onus_same_pon=len(rest),
                   other_onus_same_pon_seen_24h=pon_visible, other_pon_onus_same_olt=olt_n,
                   other_pon_onus_same_olt_seen_24h=olt_visible, max_score_error=float(errors.max()),
                   cutoff_score_error=cutoff_error, primary_logit=float(result["logits"][-1]),
                   cutoff_logit=float(comparator["logits"][-1]), top_gap_feature=gap_up["feature"],
                   top_gap_logit=gap_up["cutoff_minus_target_logit"], evidence_flags="|".join(flags),
                   **{"target_" + k: v for k, v in own.items()}, **{"peer_" + k: v for k, v in peer.items()})
    slots = []
    for i, t in enumerate(times):
        slots.append(dict(ids, sample_time=str(t), in_primary_window=i >= 24,
                          target_present=int(seen[affected, i].sum()), target_numeric=int(np.isfinite(x[affected, i]).sum()),
                          peer_present=int(seen[controls, i].sum()), peer_numeric=int(np.isfinite(x[controls, i]).sum()),
                          other_same_pon_present=int(seen[rest, i].sum()), other_pons_same_olt_present=wider_counts[i],
                          full_cache_matched_onus=network_counts[i]))
    return dict(objects=[summary], trajectory=curve, slot_evidence=slots,
                prior_visibility=[dict(ids, **d) for d in days], onu_coverage=by_onu(ids, times, x, seen, local, rows),
                feature_gap=gap, lr_drivers=drivers)


def interpretation(row):
    """Summarize auditable observations without inferring the physical cause."""
    flags = set(row["evidence_flags"].split("|"))
    notes = []
    if not row["complete_stage_mapping"]:
        notes.append("仅解释已映射目标，仍有目标待确认")
    if not row["observed_24h"]:
        if "no_other_frozen_pon_members" in flags:
            notes.append("同 PON 缺少其他冻结成员")
        elif "other_pon_members_visible" in flags:
            notes.append("目标 24 小时无行，同 PON 其他 ONU 有行")
        else:
            notes.append("冻结 PON 所有 ONU 在 24 小时内均无行")
        if "other_pons_on_olt_visible" in flags:
            notes.append("同 OLT 其他 PON 可见")
        if "other_pons_on_olt_absent" in flags:
            notes.append("同 OLT 其他冻结 PON 也无行")
        if "observed_in_earlier_history" in flags:
            notes.append("更早时段出现过目标 ONU")
        if "no_rows_in_all_7_days" in flags:
            notes.append("完整 7 天内未见目标 ONU")
        if "limited_prior_history" in flags:
            notes.append("可核实历史不足 7 天")
        if "raw_matching_time_and_port_cache_absent" in flags:
            notes.append("抽样 raw 存在时间及端口一致的目标行")
            action = "复核原始文件版本、键规范化和缓存过滤"
        elif "raw_target_address_seen" in flags:
            action = "核实 raw 目标地址对应的端口和时间"
        elif row["raw_status"] != "complete":
            action = "补查 raw 抽样缺口，再区分采集与映射"
        elif "raw_other_onus_visible_target_keys_absent" in flags:
            action = "对照事件时点资产开通状态、端口迁移和 ONU 身份"
        else:
            action = "核查采集范围、OLT 名称与资产快照时点"
    else:
        action = "对照第 50 名的特征贡献和有效样本，检查覆盖差异"
        if "earlier_top50_then_dropped" in flags:
            notes.append(f'登记前 6 小时内曾到第 {row["best_rank_6h"]} 名，最近一期已掉榜')
            action = "对比最佳时刻与最近一期分数、分界和特征贡献变化"
        else:
            notes.append("登记前 6 小时内未进入本层 Top50")
        if not row["target_numeric_onus_6h"]:
            notes.append("最近 6 小时无有效计数器")
            action = "核对计数器采集、缺数时段与最后可用样本"
        elif not row["target_paired_onus_6h"]:
            notes.append("最近 6 小时缺少可计算自身偏差的基准配对")
            action = "核查基准支持量及成员启用时间"
        elif not row["target_paired_onus_1h"]:
            notes.append("最近 1 小时没有可用偏差")
        if "positive_subset_with_nonpositive_median" in flags:
            notes.append("部分 ONU 出现正偏差时组中位数仍非正")
        if "all_available_target_deltas_zero" in flags:
            notes.append("最近 6 小时按主时刻基准计算的有效偏差均为零")
        if "counter_fell_between_adjacent_samples" in flags:
            notes.append("相邻有效时隙出现计数器下降，需核查重置")
    return "。".join(notes), action
