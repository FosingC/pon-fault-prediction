"""Observed ranking workload. Unknown OM matches are never called false alarms."""
from __future__ import annotations
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
import contract_io as io


def report(top_path, mapped, folder):
    """Stream Top50 snapshots; gaps censor continuity instead of implying normal."""
    known = {str(k): sorted(pd.to_datetime(g.detected_time).unique()) for k,g in mapped.groupby('object_id')}
    stats, daily = {}, defaultdict(lambda:dict(objects=set(),new_entries=0,censored_entries=0))
    previous_time, previous_gap = {}, {}
    for chunk in pd.read_csv(top_path,chunksize=400000,dtype={'object_id':str}):
        if chunk.empty:
            continue
        chunk['decision_time']=pd.to_datetime(chunk.decision_time)
        for (anchor,name,board,stage), part in chunk.groupby(['decision_time','model_name','board','stage'],sort=False):
            for k in (10,20,50):
                scope=(name,board,stage,k)
                prev=previous_time.get(scope)
                if prev == anchor:
                    gap=previous_gap[scope]  # a CSV chunk may split this snapshot
                else:
                    gap=prev is not None and anchor-prev>pd.Timedelta(minutes=15)
                    previous_gap[scope]=gap
                day=daily[(*scope,str(anchor.date()))]
                for object_id in part.loc[part['rank'].le(k),'object_id']:
                    key=(*scope,object_id)
                    row=stats.setdefault(key,dict(snapshots=0,episodes=0,censored_entries=0,longest_run=0,current_run=0,
                        first=anchor,last=None,unmatched_known_om_episodes=0))
                    contiguous=row['last'] is not None and anchor-row['last']==pd.Timedelta(minutes=15)
                    if not contiguous:
                        row['episodes']+=1;day['new_entries']+=1
                        row['current_run']=0
                        if gap:
                            row['censored_entries']+=1;day['censored_entries']+=1
                        matches=known.get(object_id,[])
                        # Predeclared descriptive matching window, not a negative label.
                        matched=any(pd.Timestamp(t)>anchor and pd.Timestamp(t)<=anchor+pd.Timedelta(hours=6) for t in matches)
                        row['unmatched_known_om_episodes']+=int(not matched)
                    row['current_run']+=1
                    row['snapshots']+=1
                    row['longest_run']=max(row['longest_run'],row['current_run'])
                    row['last']=anchor
                    day['objects'].add(object_id)
                previous_time[scope]=anchor
    objects=[]
    for (name,board,stage,k,object_id),r in stats.items():
        objects.append(dict(model_name=name,board=board,stage=stage,top_k=k,object_id=object_id,
            in_board_snapshots=r['snapshots'],entry_episodes=r['episodes'],reentries=max(r['episodes']-1,0),
            censored_gap_entries=r['censored_entries'],longest_consecutive_snapshots=r['longest_run'],
            first_entry_time=str(r['first']),last_in_board_time=str(r['last']),
            unmatched_known_om_episodes=r['unmatched_known_om_episodes'],not_confirmed_false_alarms=True))
    days=[dict(model_name=n,board=b,stage=s,top_k=k,day=day,unique_objects=len(r['objects']),
               new_entry_episodes=r['new_entries'],censored_gap_entries=r['censored_entries'],daily_hard_cap=None)
          for (n,b,s,k,day),r in daily.items()]
    io.atomic_csv(Path(folder)/'object_board_workload.csv',pd.DataFrame(objects))
    io.atomic_csv(Path(folder)/'daily_board_workload.csv',pd.DataFrame(days))
    io.atomic_json(Path(folder)/'workload_definition.json',dict(continuity='exact 15-minute consecutive scored snapshots',
        gaps='new segment, censored continuity; not evidence of normality',unmatched_match_window_hours=6,
        unknown_match_interpretation='unmatched known OM is not a confirmed false alarm',daily_hard_cap=None))
