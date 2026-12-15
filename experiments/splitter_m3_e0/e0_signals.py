"""Label-blind features for two complete local weeks, computed once per ONU."""
from __future__ import annotations

import warnings
import tempfile
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd

from e0_inputs import check
from e0_cache import NAMES

# Signs are pre-specified research hypotheses, not alarm thresholds.
DIRECTIONS = {
    "coverage_change": -1, "lost_member_fraction": 1, "missing_run_hours": 1,
    "dropout_change": 1, "offline_positive_change": 1, "offline_negative_fraction": 1,
    "offline_positive_fraction": 1, "rx_same_slot_change": -1,
    "offline_deviation": 1, "counter_fall_rate": 1,
    "rx_level": -1, "rx_change": -1, "rx_change_p10": -1, "rx_negative_fraction": 1,
    "rx_iqr_change": 1, "rx_slope": -1, "rx_worse_days": 1,
    "rx_longest_decline": 1, "rx_unrecovered_fraction": 1, "rx_sync_p95": 1,
    "tx_change": -1, "ds_log_change": -1, "us_log_change": -1,
    "recv_error_deviation": 1, "tx_discard_deviation": 1, "err_ratio_change": 1,
}


def median(a, axis=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(a, axis=axis)


def quant(a, q, axis=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanquantile(a, q, axis=axis)


def longest(mask):
    cols = np.arange(1, mask.shape[1]+1)
    return np.max(cols - np.maximum.accumulate(np.where(mask, 0, cols), axis=1), axis=1)


def masked_rate(mask, good, minimum=1):
    n = good.sum(axis=1)
    return np.divide((mask & good).sum(axis=1), n, out=np.full(len(good), np.nan), where=n >= minimum)


def daily(a):
    x = a.reshape(len(a), 14, 96)
    val = median(x, 2)
    val[np.isfinite(x).sum(axis=2) < 24] = np.nan
    return val


def pair_weeks(days):
    def week(a):
        return np.where(np.isfinite(a).sum(axis=1) >= 4, median(a, 1), np.nan)
    return week(days[:, :7]), week(days[:, 7:])


def matched(a):
    # Same weekday and time. Drop unavailable pairs; never impute zeros.
    change = a[:, 672:] - a[:, :672]
    days = change.reshape(len(a), 7, 96)
    day_med = median(days, 2)
    day_med[np.isfinite(days).sum(axis=2) < 24] = np.nan
    return np.where(np.isfinite(day_med).sum(axis=1) >= 4, median(day_med, 1), np.nan)


def per_onu(seen, values):
    check(seen.ndim == 2 and seen.shape[1] == 1344 and values.shape == (*seen.shape, len(NAMES)),
          "Expected 1344 aligned samples per ONU")
    check(not np.isfinite(values[~seen]).any(), "A value exists outside the observation mask")
    before, now = seen[:, :672], seen[:, 672:]
    hist = before.mean(axis=1)
    cur = now.mean(axis=1)
    fields = dict(coverage_before=hist, coverage_now=cur, coverage_change=cur-hist,
                  lost_member_fraction=np.where(hist >= .5, (cur == 0).astype(float), np.nan),
                  missing_run_hours=longest(~now)/4,
                  dropout_change=(now[:, :-1] & ~now[:, 1:]).sum(axis=1) -
                                 (before[:, :-1] & ~before[:, 1:]).sum(axis=1),
                  recoveries=(~now[:, :-1] & now[:, 1:]).sum(axis=1))
    for i, name in enumerate(NAMES):
        x = values[:, :, i]
        if name == "rx":
            days = daily(x)
            prev, recent = pair_weeks(days)
            diff = recent - prev
            valid = np.isfinite(diff)
            fields.update(rx_level=recent, rx_change=diff,
                          rx_negative_fraction=np.where(valid, (diff < 0).astype(float), np.nan),
                          rx_same_slot_change=matched(x))
            xp = x.reshape(len(x), 14, 96)
            spread = quant(xp, .75, 2) - quant(xp, .25, 2)
            spread[~np.isfinite(days)] = np.nan
            l, r = pair_weeks(spread)
            fields["rx_iqr_change"] = r-l
            j,k = np.triu_indices(14, 1)
            fields["rx_slope"] = np.where(valid, median((days[:,k]-days[:,j])/(k-j),1), np.nan)
            last = days[:, 7:]
            worse = last < prev[:, None]
            fields["rx_worse_days"] = np.where(valid, worse.sum(axis=1), np.nan)
            fields["rx_longest_decline"] = np.where(valid, longest(worse), np.nan)
            fields["rx_unrecovered_fraction"] = np.where(valid & np.isfinite(last[:,-1]) &
                worse[:,:-1].any(axis=1), worse[:, -1].astype(float), np.nan)
            z = x[:, 672:] - x[:, :672]
            sync = np.where(np.isfinite(z), (z < 0).astype(np.float32), np.float32(np.nan))
        elif name in ("offline", "recv_error", "tx_discard"):
            early, late = x[:, :672], x[:, 672:]
            base, recent = pair_weeks(daily(x))
            delta = late - base[:,None]
            paired = np.isfinite(delta) & np.isfinite(recent[:,None])
            fields[name+"_deviation"] = np.where(np.isfinite(recent), median(delta,1), np.nan)
            if name == "offline":
                fields["offline_negative_fraction"] = masked_rate(delta < 0, paired)
                fields["offline_positive_fraction"] = masked_rate(delta > 0, paired)
                # Frequency of rises/falls is distinct from the signed cumulative deviation.
                rises = []
                for wk in (early,late):
                    step = np.diff(wk, axis=1)
                    rises.append(masked_rate(step > 0, np.isfinite(step), 96))
                fields["offline_positive_change"] = rises[1]-rises[0]
                fields["counter_fall_rate"] = masked_rate(step < 0, np.isfinite(step), 96)
        elif name in ("ds","us"):
            fields[name+"_log_change"] = matched(np.log1p(np.where(x >= 0, x, np.nan)))
        else:
            fields[name+"_change"] = matched(x)
    return fields, sync


def _blocks(n, seen, load_day, scratch, pon, pon_seen, pon_data):
    # Sequential unpack once. Keep at most a day's floats and a block in RAM for large scopes.
    days = []
    for j in range(14):
        s, x = load_day(j)
        check(s.shape == (n, 96) and x.shape == (n, 96, len(NAMES)), "Day shape mismatch")
        seen[:, j*96:(j+1)*96] = s
        for k,ix in enumerate(pon.values()):
            pon_seen[k,j*96:(j+1)*96] = s[ix].any(axis=0)
            # Collapse shared measurements at each slot before calculating any changes.
            pon_data[k,j*96:(j+1)*96] = median(x[ix],0)
        if scratch is None:
            days.append(np.asarray(x, dtype=np.float64).copy())
        else:
            path = Path(scratch)/f"{j}.npy"
            np.save(path, x, allow_pickle=False)
            days.append(path)
        del s, x
    for i in range(0, n, 512):
        cube = np.empty((min(512,n-i),1344,len(NAMES)), dtype=np.float64)
        for j, stored in enumerate(days):
            arr = stored if scratch is None else np.load(stored, mmap_mode="r", allow_pickle=False)
            cube[:,j*96:(j+1)*96] = arr[i:i+512]
            del arr
        yield per_onu(seen[i:i+512], cube)


def groups_for_window(groups, keys, load_day, scratch_root=None, memory_limit=4096):
    n = len(keys)
    seen = np.empty((n, 1344), dtype=bool)
    pon = defaultdict(list)
    olt = defaultdict(list)
    for i, (p, _) in enumerate(keys):
        pon[p].append(i)
        olt[p.split("|")[0]].append(i)
    pon_seen = np.empty((len(pon),1344),dtype=bool)
    pon_data = np.empty((*pon_seen.shape,len(NAMES)),dtype=np.float64)
    bag = defaultdict(list)
    matches = []
    with tempfile.TemporaryDirectory(dir=scratch_root) as folder:
        for f, sync in _blocks(n, seen, load_day, folder if n>memory_limit else None,
                               pon,pon_seen,pon_data):
            for k, val in f.items():
                bag[k].append(val)
            matches.append(sync)
    onu = {k: np.concatenate(v) for k, v in bag.items()}
    sync = np.vstack(matches)
    del matches
    pon_fields,_ = per_onu(pon_seen,pon_data)
    pon_metrics = {p:{"pon_"+k:v[i] for k,v in pon_fields.items()} for i,p in enumerate(pon)}
    del pon_data, pon_seen
    summary = {}

    def agg(indices):
        token = tuple(sorted(indices))
        if token in summary:
            return summary[token]
        ix = np.asarray(token, dtype=int)
        size = len(ix)
        obs = seen[ix]
        result = dict(members=size, seen_before=int(obs[:,:672].any(axis=1).sum()),
                      seen_now=int(obs[:,672:].any(axis=1).sum()),
                      rx_paired=int(np.isfinite(onu["rx_change"][ix]).sum()),
                      offline_paired=int(np.isfinite(onu["offline_deviation"][ix]).sum()))
        for k, vals in onu.items():
            a = vals[ix]
            a = a[np.isfinite(a)]
            use_mean = k.startswith("coverage") or k.endswith("_fraction")
            result[k] = (float(np.mean(a) if use_mean else np.median(a)) if len(a) else np.nan)
        rx = onu["rx_change"][ix]
        result["rx_change_p10"] = float(quant(rx,.10)) if len(rx) else np.nan
        signs = sync[ix]
        valid = np.isfinite(signs).sum(axis=0)
        use = valid >= max(3, (size+1)//2)
        result["rx_sync_slots"] = int(use.sum())
        result["rx_sync_min_paired"] = int(valid[use].min()) if use.any() else 0
        result["rx_sync_median_paired"] = float(np.median(valid[use])) if use.any() else np.nan
        result["rx_sync_p95"] = (float(np.quantile(np.nansum(signs[:,use], axis=0)/valid[use], .95))
                                 if use.sum() >= 96 else np.nan)
        result["rx_supported"] = int(result["rx_paired"] >= max(3,(size+1)//2))
        result["rx_small_sensitivity"] = result["rx_change"] if (
            result["rx_supported"] or (0<size<3 and result["rx_paired"]==size)) else np.nan
        result["no_rows"] = int(not obs.any())
        summary[token] = result
        return result

    parents = defaultdict(list)
    for oid,g in groups.items():
        if g["stage"]=="S2":
            parents[g["pon_key"]].append((oid,set(g["affected"])))
    parent_by_child, children = {},defaultdict(list)
    for oid,g in groups.items():
        if g["stage"]=="S3":
            members = set(g["affected"])
            found = [pid for pid, indexes in parents[g["pon_key"]] if members.intersection(indexes)]
            if len(found)==1 and members <= set(groups[found[0]]["affected"]):
                parent_by_child[oid] = found[0]
                children[found[0]].append(oid)
    rows = []
    olt_coverage = {}
    for oid,g in sorted(groups.items()):
        p = g["pon_key"]
        own = agg(g["affected"])
        peers = agg(g["controls"])
        upstream = parent_by_child.get(oid)
        parent = agg(groups[upstream]["affected"] if upstream else pon[p])
        child = [agg(groups[ch]["affected"]) for ch in children[oid]]
        shifts = [c["rx_change"] for c in child if c["rx_supported"]]
        row = dict(object_id=oid,stage=g["stage"],pon_key=p,control_basis=g["control_basis"],
                   upstream_basis="S2" if upstream else "PON",n_child_s3=len(child),
                   eligible_s3=len(shifts), child_rx_negative_fraction=float(np.mean(np.array(shifts)<0))
                   if len(shifts)>=2 else np.nan, **own, **pon_metrics[p])
        row["parent_rx_supported"] = parent["rx_supported"]
        for k in ("members","rx_paired","rx_supported","rx_small_sensitivity","offline_paired","seen_now","no_rows"):
            row["peer_"+k] = peers[k]
        for k in DIRECTIONS:
            row["peer_"+k] = peers[k]
            row["contrast_"+k] = own[k] - peers[k]
            row["parent_"+k] = parent[k]
        if p not in olt_coverage:
            same_olt = [i for i in olt[p.split("|")[0]] if keys[i][0]!=p]
            olt_coverage[p] = (seen[same_olt,672:].mean(axis=0) if same_olt else None)
        context = olt_coverage[p]
        row["other_scope_olt_coverage"] = float(context.mean()) if context is not None else np.nan
        silent = ~seen[g["affected"],672:].any(axis=0)
        row["silent_slots"] = int(silent.sum())
        row["silent_with_peer"] = int((silent & seen[g["controls"],672:].any(axis=0)).sum()) if g["controls"] else np.nan
        row["silent_with_olt_silence"] = int((silent & (context==0)).sum()) if context is not None else np.nan
        row["context_available"] = int(context is not None or len(g["controls"])>0)
        row["context_suspect"] = int(silent.any() and (
            (context is not None and (silent & (context==0)).any()) or
            (len(g["controls"]) and (silent & ~seen[g["controls"],672:].any(axis=0)).any())))
        rows.append(row)
    return pd.DataFrame(rows)
