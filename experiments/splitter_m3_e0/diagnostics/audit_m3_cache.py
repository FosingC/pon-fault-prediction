#!/usr/bin/env python3
"""Check visibility before and after the frozen topology join. No raw reads or model fitting."""
from __future__ import annotations
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from datetime import datetime, timezone
import zipfile

import numpy as np
import pandas as pd

RX="pmp_gpon_nni_optics_rx_power"
MINIMUM=(24,12,8)
ANCHORS=tuple(str(d) for d in pd.date_range("2026-03-16 09:00",periods=5,freq="7D"))


def require(ok,why):
    if not ok: raise ValueError(why)


def hashfile(path):
    with path.open('rb') as h:
        return hashlib.file_digest(h,'sha256').hexdigest()


def load_review(path):
    with zipfile.ZipFile(path) as z:
        manifest=json.loads(z.read("manifest.json"))
        require(z.testzip() is None and manifest and
                all(hashlib.sha256(z.read(n)).hexdigest()==v for n,v in manifest.items()),"Review changed")
        def read(name):
            return pd.read_csv(io.BytesIO(z.read(name)),compression='gzip' if name.endswith('.gz') else None,
                               float_precision="round_trip")
        frames={k:read('window_'+k[:10]+'.csv.gz').set_index('object_id') for k in ANCHORS}
        links=read("links.csv")
        checks=read("preflight.csv").merge(read("day_quality.csv"),on='day',validate='one_to_one',
                                            suffixes=('_cache','_day')).sort_values('day')
        require(len(links) and not checks.empty and checks.day.is_unique,
                "Review does not contain target links and day checks")
        return json.loads(z.read("audit.json")),frames,links,checks


def scope_for(repo,topology,audit,frames,links):
    module=repo/"experiments/splitter_m3_e0/e0_inputs.py"
    require(module.is_file(), "Cannot find the topology input reader: " + str(module))
    import importlib.util
    spec=importlib.util.spec_from_file_location("m3_scope",module)
    reader=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    topo=reader.load_topology(topology)
    ids=set(frames[ANCHORS[0]].index)
    groups=[reader.member(x) for x in topo['candidates'] if x['object_id'] in ids]
    scope=reader.compact(topo,groups,links.to_dict('records'))
    require(groups and scope.get("keys") and scope.get("groups"),
            "Topology does not overlap the review candidates")
    return scope


def longest_absence(mask):
    observed=np.flatnonzero(mask)
    return int(np.diff(np.r_[-1,observed,len(mask)]).max()-1)


def aggregate_day(frame,day,index,pon_names,pon_index,expected):
    """Match the original v2 cache semantics. Return counts only, discard signal values."""
    require(set(['sample_time','pon_key','ont',RX])<=set(frame.columns),"Unexpected cache columns")
    stamp=pd.to_datetime(frame.sample_time,format='mixed',errors='raise')
    require(stamp.dt.tz is None and stamp.dt.normalize().eq(pd.Timestamp(day)).all()
            and stamp.dt.floor("15min").eq(stamp).all(),"Invalid day/grid")
    slot=(stamp.dt.hour*4+stamp.dt.minute//15).to_numpy(dtype=int)
    require(set(slot)==set(range(96)),"Missing source slots")
    pos=frame.pon_key.astype(str).map(pon_index).fillna(-1).to_numpy(dtype=int)
    row=(frame.pon_key.astype(str)+'|'+frame.ont.astype(str)).map(index).fillna(-1).to_numpy(dtype=int)
    keep=row>=0
    require(int(keep.sum())==expected["matched"],"Matched row count differs from rolling audit")
    rx=np.isfinite(pd.to_numeric(frame[RX],errors='coerce').to_numpy(dtype=float,na_value=np.nan))
    require(int((keep&rx).sum())==expected["rx"],"RX count differs from rolling audit")
    def bypon(mask):
        return np.bincount(pos[mask]*96+slot[mask],minlength=len(pon_names)*96).reshape(len(pon_names),96)
    before=bypon(pos>=0)
    after=bypon(keep)
    valid=bypon(keep&rx)
    seen=np.zeros((len(index),96),dtype=bool)
    finite=np.zeros_like(seen)
    seen[row[keep],slot[keep]]=True
    require(seen.sum()==keep.sum(),"Duplicate ONU-slot")
    finite[row[keep&rx],slot[keep&rx]]=True
    rows=[]
    for j,pon in enumerate(pon_names):
        pre=before[j]>0
        post=after[j]>0
        ok=valid[j]>0
        gaps=np.diff(np.flatnonzero(pre))
        entry=dict(day=day,pon_key=pon,source_rows=before[j].sum(),matched_rows=after[j].sum(),
                   valid_rx_rows=valid[j].sum(),source_slots=pre.sum(),joined_slots=post.sum(),
                   rx_slots=ok.sum(),source_only_slots=(pre&~post).sum(),missing_run_source=longest_absence(pre),
                   median_gap_slots=float(np.median(gaps)) if len(gaps) else None,
                   source_00=pre[0::4].sum(),source_15=pre[1::4].sum(),source_30=pre[2::4].sum(),source_45=pre[3::4].sum(),
                   source_mask=np.packbits(pre).tobytes().hex(),joined_mask=np.packbits(post).tobytes().hex())
        rows.append(entry)
    return rows,seen.sum(axis=1),finite.sum(axis=1)


def qualify(counts,minimum):
    require(counts.ndim==2 and counts.shape[1]==14,"Invalid day matrix")
    ok=counts>=minimum
    return (ok[:,:7].sum(axis=1)>=4)&(ok[:,7:].sum(axis=1)>=4)


def analyse(scope,frames,links,by_day,seen,rx,dest):
    detail=[];results=[];members=scope["groups"]
    counts=pd.DataFrame(by_day)
    counts.to_csv(dest/'daily_pon.csv',index=False)
    pv=counts.groupby('pon_key',as_index=False).agg(source_slots=('source_slots','sum'),joined_slots=('joined_slots','sum'),
        lost_slots=('source_only_slots','sum'),rx_slots=('rx_slots','sum'),source_rows=('source_rows','sum'),
        joined_rows=('matched_rows','sum'),rx_rows=('valid_rx_rows','sum'),days_under_24_source=('source_slots',lambda s:int((s<24).sum())),
        days_under_24_joined=('joined_slots',lambda s:int((s<24).sum())))
    pv.to_csv(dest/'pon_summary.csv',index=False)
    for i,when in enumerate(ANCHORS):
        start=7*i
        f=frames[when]
        date_slice=slice(start,start+14)
        d=rx[:,date_slice];s=seen[:,date_slice]
        rates={k:qualify(d,k) for k in MINIMUM}
        good=qualify(s,24)
        hist=counts[counts.day.isin(sorted(counts.day.unique())[date_slice])]
        bypon=hist.pivot(index='pon_key',columns='day',values='source_slots')
        byjoined=hist.pivot(index='pon_key',columns='day',values='joined_slots')
        present=hist.pivot(index='pon_key',columns='day',values='rx_slots')
        for lhs,rhs in [('pon_coverage_before',byjoined.iloc[:,:7]),('pon_coverage_now',byjoined.iloc[:,7:])]:
            require(np.allclose(f[lhs].to_numpy(),f.pon_key.map(rhs.sum(axis=1)/672).to_numpy()),"PON coverage mismatch")
        block=[]
        for oid,g in members.items():
            ix=g["affected"];n=len(ix);threshold=max(3,(n+1)//2)
            row=dict(issue=when,object_id=oid,stage=g["stage"],pon_key=g["pon_key"],members=n,
                     seen_qualified=int(good[ix].sum()),required=threshold)
            for k,mask in rates.items():
                row[f"paired_{k}"]=int(mask[ix].sum())
                row[f"supported_{k}"]=int(row[f"paired_{k}"]>=threshold)
            block.append(row)
        table=pd.DataFrame(block).set_index("object_id")
        require(table.index.is_unique and set(table.index)==set(f.index),"Candidate mismatch")
        for key,orig in (("paired_24","rx_paired"),("supported_24","rx_supported")):
            require(np.array_equal(table.loc[f.index,key].values,f[orig].values),"RX baseline not reproducible")
        for stage,grp in table.groupby("stage"):
            for k in MINIMUM:
                results.append(dict(issue=when,stage=stage,minimum=k,candidates=len(grp),
                                    usable=int(grp[f"supported_{k}"].sum())))
        for item in links[links.issue.eq(when)].itertuples():
            oid=item.object_id;key=item.pon_key;ix=members[oid]['affected']
            out=dict(event_id=item.event_id,om=item.om,object_id=oid,**table.loc[oid].to_dict())
            for name,df in [('source',bypon),('joined',byjoined),('any_rx',present)]:
                y=df.loc[key].to_numpy()
                out[name+'_slots_pre']=int(y[:7].sum())
                out[name+'_slots_recent']=int(y[7:].sum())
                out[name+'_days_over24_pre']=int((y[:7]>=24).sum())
                out[name+'_days_over24_recent']=int((y[7:]>=24).sum())
            if out['supported_24']:reason="eligible"
            elif out["members"]<3:reason="small_group"
            elif min(out["source_days_over24_pre"],out["source_days_over24_recent"])<4:reason="source_cache_sparse"
            elif min(out["joined_days_over24_pre"],out["joined_days_over24_recent"])<4:reason="join_slot_loss"
            elif min(out["any_rx_days_over24_pre"],out["any_rx_days_over24_recent"])<4:reason="pon_rx_missing"
            elif out["seen_qualified"]<out["required"]:reason="member_observation_support"
            else:reason="member_rx_support"
            out["first_failed_check"]=reason
            out["rx_day_counts_per_member"]=json.dumps(d[ix].tolist(),separators=(',',':'))
            detail.append(out)
    tab=pd.DataFrame(detail)
    require(len(tab)==len(links) and tab.supported_24.notna().all(),"Changed target ledger")
    tab.to_csv(dest/'target_support.csv',index=False)
    ev=tab.groupby(['issue','stage','event_id','om'],as_index=False)[[f'supported_{k}'for k in MINIMUM]].max()
    require(len(ev) and ev.supported_24.notna().all(),"Changed event denominator")
    ev.to_csv(dest/'event_support.csv',index=False)
    pd.DataFrame(results).to_csv(dest/'candidate_support.csv',index=False)
    return {str(k):int(ev[f'supported_{k}'].sum())for k in MINIMUM}


def main():
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo",type=Path,required=True,
                        help="Project checkout containing experiments/splitter_m3_e0/e0_inputs.py")
    parser.add_argument("--review",type=Path,required=True,
                        help="Review ZIP containing manifest.json, window_*.csv.gz and day checks")
    parser.add_argument("--cache8",type=Path,required=True,
                        help="Verified cache root containing a days/ directory")
    parser.add_argument("--topology",type=Path,required=True,
                        help="Topology snapshot accepted by the project input reader")
    parser.add_argument("--output",type=Path,required=True,
                        help="New output directory for the diagnostic ZIP")
    args=parser.parse_args()
    repo=args.repo.resolve()
    bundle=args.output.resolve()
    bundle.mkdir(parents=True,exist_ok=True)
    review=args.review.resolve()
    audit,frames,links,checks=load_review(review)
    topo=args.topology.resolve()
    scope=scope_for(repo,topo,audit,frames,links)
    root=args.cache8.resolve()
    require((root/'days').is_dir(), "Cache root must contain a days/ directory")
    keys=scope['keys'];index={p+"|"+o:i for i,(p,o) in enumerate(keys)}
    pons=sorted(set(p for p,_ in keys));pon_index={v:i for i,v in enumerate(pons)}
    require(index and pons,"Invalid scope")
    folder=bundle
    require(not folder.is_symlink(),"Invalid output symlink")
    rows=[];seen=[];finite=[]
    for i,row in enumerate(checks.to_dict("records"),1):
        path=root/'days'/(row['day']+'.pkl.gz')
        require(hashfile(path)==row['sha256_cache'],"Cache digest mismatch "+row["day"])
        # Read only the project cache verified against the pinned original review.
        df=pd.read_pickle(path,compression='gzip')
        items,s,f=aggregate_day(df,row['day'],index,pons,pon_index,row)
        del df
        rows.extend(items);seen.append(s);finite.append(f)
        print(f"[cache] {i}/42 {row['day']}",flush=True)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        dest=Path(tmp)
        counts=analyse(scope,frames,links,rows,np.stack(seen,axis=1),np.stack(finite,axis=1),dest)
        audit=dict(source_review=hashfile(review),script=hashfile(Path(__file__)),cache_days=len(checks),raw_reads=0,
                   scope_objects=len(scope["groups"]),scope_onus=len(scope["keys"]),source_links=len(links),
                   eligible_by_daily_minimum=counts,
                   purpose='observability_only_no_rescoring',files={p.name:hashfile(p) for p in dest.iterdir()})
        (dest/'audit.json').write_text(json.dumps(audit,indent=2))
        stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
        target=folder/f'm3_e0_visibility_review_{stamp}.zip'
        tmpzip=dest/'review.tmp'
        with zipfile.ZipFile(tmpzip,'x',compression=zipfile.ZIP_DEFLATED) as z:
            for csv in sorted(dest.glob('*.csv')):z.write(csv,csv.name)
            z.write(dest/'audit.json','audit.json')
        with zipfile.ZipFile(tmpzip)as z:require(z.testzip() is None,"Bad archive")
        tmpzip.replace(target)
        print('[coverage]',counts)
        print('[review]',target)


if __name__=='__main__':main()
