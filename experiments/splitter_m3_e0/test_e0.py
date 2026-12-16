"""Synthetic tests only. No production data, credentials or network required."""
from __future__ import annotations

import csv
import io
import json
import tempfile
import unittest
import zipfile
from argparse import Namespace
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import e0_cache as cache
import e0_inputs as source
import run_m3 as app
from e0_compare import comparable, compare, matching
from e0_signals import groups_for_window, per_onu

DAYS = [str((t.replace(hour=0)-2*source.WEEK+pd.Timedelta(days=i)).date())
        for t in source.ISSUES for i in range(14)]
A,B = map(str,source.ISSUES)


def fixture():
    keys, groups, links = [],{},[]
    for p in range(7):
        pon = f"OLT|1|{p}"
        first = len(keys)
        keys.extend((pon,str(j)) for j in range(6))
        x,y = list(range(first,first+3)),list(range(first+3,first+6))
        for k,stage,own,peers in (("a","S2",x+y,[]),("b","S3",x,y),("c","S3",y,x)):
            oid = k+str(p)
            groups[oid] = dict(stage=stage,object_id=oid,pon_key=pon,affected=own,controls=peers,
                               splitter_core_id=oid,control_basis="sibling" if peers else "none")
    for i,when in enumerate([A,B]):
        for j,oid in enumerate(["a"+str(i),"b"+str(i),"c"+str(i)]):
            record = groups[oid]
            links.append(dict(issue=when,event_id=str(i)+record["stage"],
                              object_id=oid,stage=record["stage"],pon_key=record["pon_key"],
                              event_weight=1. if j==0 else .5,first_week_oms_posthoc=int(j==1),
                              prior_14d_oms_audit=0))
    guards = {when:{f"OLT|1|{i}"} for i,when in enumerate([A,B])}
    return keys, groups, links, guards


def synthetic(n):
    seen = np.ones((n,1344),dtype=bool)
    values = np.full((n,1344,len(cache.COLS)),10.)
    values[:,:,0] = -20.
    values[:3,672:,0] -= 2
    values[:3,672:,4] -= 4
    return seen, values


def window(keys,groups,seen,x,**kwargs):
    return groups_for_window(groups,keys,lambda j:(seen[:,j*96:j*96+96],x[:,j*96:j*96+96]),**kwargs)


class E0(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_calendar_and_candidate_identity(self):
        cal = source.calendar()
        self.assertEqual(len(set(DAYS)),28)
        self.assertEqual(cal[0]["cutoff"],"2026-02-16 00:00:00")
        self.assertEqual(cal[1]["start"],cal[0]["cutoff"])
        self.assertEqual(cal[1]["label_end"],"2026-03-16 09:00:00")
        self.assertEqual(cal[0]["label_end"],B)
        keys, groups, links, _ = fixture()
        topology = dict(keys=keys,candidates=list(groups.values()))
        small = source.compact(topology,list(groups.values()),links)
        self.assertEqual(small["keys"],keys)
        groups["b1"]["controls"] = [0]
        with self.assertRaisesRegex(ValueError,"Invalid member"):
            source.compact(topology,list(groups.values()),links)

    def test_calendar_rejects_future_and_pinned_bytes(self):
        with self.assertRaisesRegex(ValueError,"changed bytes"):
            source.pinned(b"changed","source_om_ledger.csv")
        with self.assertRaisesRegex(ValueError,"future"):
            app.features([dict(day=d) for d in DAYS[1:]],{},self.root,"key",self.root)

    def test_negative_counters_missing_and_timing(self):
        seen,values = synthetic(6)
        seen[3:,672:] = False
        values[3:,672:] = np.nan
        values[0,-1,4] = 1
        values[1,-96:,0] = np.nan
        f,_ = per_onu(seen,values)
        self.assertEqual(f["offline_deviation"][0],-4)
        self.assertEqual(f["offline_negative_fraction"][0],1)
        self.assertGreater(f["counter_fall_rate"][0],0)
        self.assertEqual(f["rx_same_slot_change"][1],-2)
        self.assertTrue(np.isnan(f["rx_change"][3]))
        self.assertEqual(f["lost_member_fraction"][3],1)
        self.assertEqual(f["missing_run_hours"][3],168)
        self.assertTrue(np.isnan(f["offline_deviation"][3]))
        values[-1,-1,0] = 0
        with self.assertRaisesRegex(ValueError,"mask"):
            per_onu(seen,values)

    def test_blocks_future_invariance_and_silence(self):
        keys,groups,_,_ = fixture()
        s,x = synthetic(len(keys))
        future = np.concatenate([x,x],1)
        s[:6,-2:] = False
        future[:6,1342:1344] = np.nan
        a = window(keys,groups,s,future)
        future[:,1344:,:] = -999999.
        b = window(keys,groups,s,future,scratch_root=self.root,memory_limit=0)
        pd.testing.assert_frame_equal(a,b)
        r = a.set_index("object_id").loc["b0"]
        self.assertEqual((r.rx_change,r.contrast_rx_change,r.upstream_basis),(-2,-2,"S2"))
        self.assertEqual((r.context_suspect,r.silent_slots,r.silent_with_olt_silence),(1,2,0))
        self.assertEqual(a.set_index("object_id").loc["a0","child_rx_negative_fraction"],.5)

    def test_small_groups_are_a_separate_sensitivity(self):
        keys,groups,_,_ = fixture()
        groups["b0"]["affected"] = [0,1]
        s,x = synthetic(len(keys))
        frame = window(keys,groups,s,x).set_index("object_id")
        self.assertTrue(np.isnan(comparable(frame,"rx_change")["b0"]))
        self.assertEqual(comparable(frame,"rx_small_sensitivity")["b0"],-2)
        x[0,:,0] = np.nan
        frame = window(keys,groups,s,x).set_index("object_id")
        self.assertTrue(np.isnan(comparable(frame,"rx_small_sensitivity")["b0"]))

    def test_multitarget_background_and_ties(self):
        keys,groups,links,guards = fixture()
        s,x = synthetic(len(keys))
        x[3:6,:,0] = np.nan
        frame = window(keys,groups,s,x)
        info = compare({A:frame,B:frame.copy()},groups,links,guards,self.root)
        self.assertEqual(info["positive_object_weeks"],6)
        rows = pd.read_csv(self.root/"signal_summary.csv")
        r = rows[(rows.issue==A)&(rows.stage=="S3")&(rows.comparison=="matched")].set_index("metric")
        self.assertEqual(r.at["rx_change","valid_events"],1)
        self.assertEqual(r.at["rx_change","fully_usable_events"],0)
        self.assertEqual(r.at["rx_change","mean_win_tie_half"],1)
        self.assertEqual(r.at["coverage_change","mean_win_tie_half"],.5)
        self.assertEqual(r.at["rx_change","valid_no_overlap"],0)
        pairs = pd.read_csv(self.root/"matched_pairs.csv")
        self.assertFalse(pairs.loc[pairs.issue.eq(A),"matched_id"].str.endswith("0").any())
        inventory = pd.read_csv(self.root/"sample_inventory.csv")
        self.assertEqual(inventory.positive_event_weight.sum(),4.)
        context = pd.read_csv(self.root/"pon_context.csv")
        self.assertEqual(len(context),18)
        self.assertFalse(context.duplicated(["issue","pon_key","metric"]).any())
        self.assertTrue(context.n_unlabeled_pons.eq(6).all())
        self.assertTrue(pd.read_csv(self.root/"two_week_screen.csv")
                        .query("metric=='ds_log_change'").shared_metric_caution.all())
        self.assertTrue((inventory.source_events.eq(0)==inventory.sample_role.eq("unlabeled")).all())
        far = frame.assign(coverage_before=0.)
        self.assertTrue(matching(frame.iloc[0],far).empty)

    def test_raw_duplicate_missing_time_and_numeric(self):
        t = datetime(2026,2,2)
        path = self.root/"olt_202602020000_uni_port.csv"
        row = [str(t),"O-LT_A","0.1.0.2","0.1.0",-20,3,4,"",9,0,"NA","err"]
        second = row.copy()
        second[3:7] = ["0.1.1",-22,5,10]
        def write(rows):
            with path.open("w",newline="") as f:
                w = csv.writer(f)
                w.writerow(cache.ID+cache.COLS)
                w.writerows(rows)
            return cache.inventory(self.root,DAYS[0])[0]
        entry = write([row,row,second])
        def parse(entry,when=t):
            return cache.read_raw(entry,when,{"OLT|1|0|2":3},{"OLT"},chunksize=1)
        ids,values = parse(entry)
        self.assertEqual(ids.tolist(),[3])
        np.testing.assert_allclose(values[0],[-21,4,14,np.nan,9,0,np.nan,np.nan],equal_nan=True)
        with self.assertRaisesRegex(ValueError,"time mismatch"):
            parse(entry,t+source.STEP)
        second[3] = row[3]
        with self.assertRaisesRegex(ValueError,"Conflicting"):
            parse(write([row,second]))
        with self.assertRaisesRegex(ValueError,"changed"):
            parse(entry)

    def test_detect_shared_readings_and_missing_metric(self):
        keys = [("A","1"),("B","1"),("A","2"),("A","3")]
        data = np.full((4,96,8),np.nan)
        data[:,:,0] = -1.
        data[1,:,0] = -2.
        data[0,1,0] = -2.
        data[0,2,0] = np.nan
        data[:,:,2] = 0.
        result = cache.metric_audit(keys,data)
        self.assertEqual(result["rx"]["pon_slots_3plus"],95)
        self.assertEqual(result["rx"]["all_equal_nonzero"],94)
        self.assertEqual(result["ds"]["all_equal_nonzero"],0)
        self.assertEqual(result["ds"]["all_equal"],96)
        self.assertIsNone(result["tx"]["min_value"])

    def test_raw_only_preflight_and_optional_cache(self):
        keys = [("OLT|1|1","1"),("OLT|1|2","2")]
        active,plans = app.build_plans(keys,[],self.root,False)
        self.assertEqual(len(active),2)
        self.assertEqual(sum(r["missing_count"] for r in app.inspect_plan(plans)),2688)
        scope = {"OLT|1|2"}
        days = {k:{} for k in DAYS}
        pilot,plans = app.build_plans(keys,[(scope,days)],self.root,True)
        self.assertEqual(scope,pilot)
        self.assertTrue(all(not p["raw"] for p in plans))
        days.pop(DAYS[-1])
        self.assertFalse(app.build_plans(keys,[(scope,days)],self.root,True)[0])
        self.assertEqual(app.discover(Namespace(raw_only=True),self.root),[])

    def test_start_without_cache_stops_at_plan(self):
        keys,groups,links,guards = fixture()
        for i in range(7,346):
            keys.append((f"OLT|1|{i}","1"))
            groups[str(i)] = dict(groups["a0"],object_id=str(i),pon_key=keys[-1][0],
                                  affected=[len(keys)-1],controls=[])
        while len(groups)<4590:
            oid = "extra"+str(len(groups))
            groups[oid] = dict(groups["a0"],object_id=oid)
        args = Namespace(project_root=self.root,validation=self.root/"validation",source=self.root/"source",
                         raw_root=None,topology=self.root/"old/topology.pkl",action="start",output=self.root/"out",
                         raw_only=True,cache8=[],scope_csv=None,legacy_days=None,workers=2)
        counts = [dict(r,mapped=2,positive_objects=3) for r in source.calendar()]
        with patch.object(app,"label_data",return_value=([dict(a=1)],links,counts,guards)), \
                patch.object(app,"training",return_value=list(groups.values())), \
                patch.object(app,"load_topology",return_value=dict(keys=keys,candidates=list(groups.values()))), \
                patch.object(app,"extract",side_effect=AssertionError("unexpected scan")),redirect_stdout(io.StringIO()):
            app.execute(args)
        result, = args.output.glob("m3_e0_plan_review_*.zip")
        with zipfile.ZipFile(result) as z:
            audit = json.loads(z.read("audit.json"))
            self.assertEqual(audit["missing_slots"],2688)
            self.assertFalse(audit["complete"])
            self.assertNotIn("signal_summary.csv",z.namelist())
        self.assertFalse((args.output/"contract.json").exists())

    def test_slot_resume_and_bad_day(self):
        day = DAYS[0]
        plan = dict(day=day,raw=[dict(mock=i) for i in range(96)],raw_pons=["A"],caches=[])
        def snapshot(*args):
            return np.array([0]),np.ones((1,8))
        def build(**kwargs):
            return cache.build_day(plan,[("A","1")],self.root,"key",**kwargs)
        with patch.object(cache,"read_raw",side_effect=snapshot) as mock:
            build(smoke=True)
            self.assertEqual(mock.call_count,1)
            info,reused = build()
            self.assertFalse(reused)
            self.assertEqual(info["raw_reused"],1)
            self.assertTrue(build()[1])
            self.assertEqual(mock.call_count,96)
        (self.root/"days"/(day+".npz")).write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError,"checkpoint"):
            build()

    def test_legacy_port_and_slot_guard(self):
        day = DAYS[0]
        f = pd.DataFrame(dict(pon_key="A",ont="1",uni_port="p1",
                              sample_time=pd.date_range(day,periods=96,freq="15min")))
        f[cache.COLS] = 1.
        df = pd.concat([f,f.assign(uni_port="p2")],ignore_index=True)
        path = self.root/"cache.pkl.gz"
        def try_read(data):
            data.to_pickle(path,compression="gzip")
            item = dict(path=str(path),kind="all35",stamp=cache.stamp(path),sha=source.hashfile(path),rows=len(data))
            return cache.read_cache(item,day,{"A|1":0})
        r,t,values = try_read(df)
        self.assertEqual(len(r),96)
        self.assertEqual(values[0,2],2.)
        with self.assertRaisesRegex(ValueError,"slots"):
            try_read(f.iloc[:-1])

    def test_old_summary_requires_frozen_keys_not_count(self):
        scope = ["OLT|1|1","OLT|1|2"]
        pin = source.digest(scope)
        correct,wrong = self.root/"original.csv",self.root/"different.csv"
        source.dump_csv(correct,[dict(pon_key=p) for p in reversed(scope)])
        source.dump_csv(wrong,[dict(pon_key=p) for p in ["OLT|1|1","OLT|1|3"]])
        def resolve(**extra):
            return cache.resolve_v2_scope(dict(scope_pons=2,**extra),[wrong,correct],self.root)
        with self.assertRaisesRegex(ValueError,"No scope_sha256"):
            resolve()
        with patch.dict(cache.HISTORICAL_SCOPE_DIGESTS,{2:pin}):
            self.assertEqual(resolve(),(set(scope),"historical_csv_no_summary_hash",pin))
            self.assertEqual(resolve(scope_sha256=pin)[1],"summary_sha256")
            for value in ("",None,"0"*64):
                with self.assertRaisesRegex(ValueError,"scope_sha256|scope digest"):
                    resolve(scope_sha256=value)
            with self.assertRaisesRegex(ValueError,"scope digest"):
                cache.resolve_v2_scope({"scope_pons":2},[wrong],self.root)

    def test_old_scope_ignores_missing_observations_but_rejects_unexpected_keys(self):
        day = DAYS[0]
        path = self.root/"days"/(day+".pkl.gz")
        path.parent.mkdir()
        df = pd.DataFrame(dict(pon_key="A",ont="1",sample_time=pd.date_range(day,periods=96,freq="15min")))
        df[cache.COLS] = 1.
        item = dict(kind="v2",path=str(path),source_scope=["A","B"],scope_digest=source.digest(["A","B"]),
                    scope_verification="historical_csv_no_summary_hash",pons=["A","B"])
        def save(data):
            data.to_pickle(path,compression="gzip")
            item.update(sha=source.hashfile(path),stamp=cache.stamp(path),rows=len(data))
        coverage = []
        save(df)
        cache.read_cache(item,day,{"A|1":0},coverage)
        self.assertEqual(coverage[0]["assigned_without_rows"],1)
        self.assertEqual(coverage[0]["observed_pons"],1)
        item["sha"] = "0"*64
        with self.assertRaisesRegex(ValueError,"Cache changed"):
            cache.read_cache(item,day,{"A|1":0},coverage)
        save(pd.concat([df,df.iloc[:1].assign(pon_key="Z")],ignore_index=True))
        with self.assertRaisesRegex(ValueError,"outside"):
            cache.read_cache(item,day,{"A|1":0},coverage)

    def test_cache_start_two_workers_and_restart(self):
        self._cache_start(False)

    def test_legacy_summary_start_two_workers_and_restart(self):
        keys = sorted({p for p,_ in fixture()[0]})
        with patch.dict(cache.HISTORICAL_SCOPE_DIGESTS,{len(keys): source.digest(keys)}):
            self._cache_start(True)

    def _cache_start(self, legacy):
        keys, groups, links, guards = fixture()
        cache8 = self.root/"workspace/splitter_multimonth_pipeline/run_feb_apr_cache"
        folder = cache8/"days"
        folder.mkdir(parents=True)
        scope = sorted({p for p,_ in keys})
        scope_file = cache8.parent/"inputs_feb_apr/scope_pons.csv"
        scope_file.parent.mkdir()
        source.dump_csv(scope_file,[dict(pon_key=p)for p in scope])
        meta = dict(status="complete",scope_pons=len(scope),missing_snapshots=0,required_days=28,
                    cached_days=28,selected_days=28)
        if not legacy:
            meta["scope_sha256"] = source.digest(scope)
        source.write_json(cache8/"cache_summary.json",meta)
        original = source.hashfile(cache8/"cache_summary.json")
        rows = []
        for day in DAYS:
            path = folder/(day+".pkl.gz")
            df = pd.DataFrame([(p,n,t)for p,n in keys for t in pd.date_range(day,periods=96,freq="15min")],
                              columns=["pon_key","ont","sample_time"])
            df[cache.COLS] = 1.
            df["pon_key"] = df.pon_key.astype("category")
            df["ont"] = df.ont.astype("category")
            df.to_pickle(path,compression="gzip")
            row = dict(day=day,signature="fake"+day,source_files=96,missing_snapshots=0,
                       sha256=source.hashfile(path),output_onu_rows=len(df),cache_bytes=path.stat().st_size)
            source.write_json(folder/(day+".json"),row)
            rows.append(row)
        source.dump_csv(cache8/"daily_cache_manifest.csv",rows)
        args = Namespace(project_root=self.root,validation=self.root/"validation",source=self.root/"source",
                         raw_root=None,topology=self.root/"old/topology.pkl",action="start",output=self.root/"out",
                         raw_only=False,cache8=None if legacy else [cache8],scope_csv=None,legacy_days=None,workers=2)
        topology = dict(keys=keys,candidates=list(groups.values()))
        with patch.object(app,"label_data",return_value=([dict(a=1)],links,source.calendar(),guards)), \
                patch.object(app,"training",return_value=list(groups.values())), \
                patch.object(app,"load_topology",return_value=topology),redirect_stdout(io.StringIO()):
            for i,period in enumerate(source.calendar()):
                period.update(mapped=2,positive_objects=3)
                app.label_data.return_value[2][i] = period
            app.execute(args)
            self.assertEqual(args.action,"pilot")
            args.workers = 1
            app.execute(args)
        results = sorted(args.output.glob("*_review_*.zip"))
        self.assertEqual(len(results),2)
        self.assertEqual(source.hashfile(cache8/"cache_summary.json"),original)
        manifests = []
        for archive in results:
            with zipfile.ZipFile(archive) as z:
                audit = json.loads(z.read("audit.json"))
                self.assertTrue(audit["complete"])
                self.assertEqual(audit["raw_required"],0)
                method = "historical_csv_no_summary_hash" if legacy else "summary_sha256"
                self.assertEqual(audit["cache_scope_methods"],[method])
                rows = source.csvrows(z.read("cache_scope_audit.csv"))
                self.assertEqual(len(rows),28)
                self.assertTrue(all(row["scope_verification"]==method and
                                    row["assigned_without_rows"]=="0" for row in rows))
                self.assertEqual(audit["weeks"][0]["mapped"],2)
                manifest = json.loads(z.read("manifest.json"))
                self.assertTrue(all(source.sha(z.read(f))==h for f,h in manifest.items()))
                self.assertFalse(any(f.endswith((".pkl",".npz"))for f in z.namelist()))
                del manifest["audit.json"]
                manifests.append(manifest)
        self.assertEqual(*manifests)
        path.write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError,"seal"):
            app.discover(args,self.root)


if __name__ == "__main__":
    unittest.main()
