"""Synthetic-only tests for the M3-E0 rolling extension."""
import itertools
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import run_weeks as app
import weekly_scores as scores
import test_e0 as base


def example():
    return pd.DataFrame(dict(rx_sync_p95=[1.,1.,1.,1.,1.,.8,.6,.2],
        rx_worse_days=[2.,4.,5.,7.,1.,4.,6.,7.],rx_change=[0.,-1.,-1.,-2.,.2,1.,1.,1.],
        rx_supported=[1,1,1,1,0,1,1,1],no_rows=[0]*7+[1]),index=list("abcdefgh"))


class RollingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_isolated_calendar_and_cutoff(self):
        src=app.isolated("e0_inputs")
        src.ISSUES=app.ISSUES
        periods=src.calendar()
        self.assertEqual(len(app.inp.calendar()),2)
        self.assertEqual(len(app.cache.NEEDED),28)
        self.assertEqual(len({day for p in periods for day in app.dates(p)}),42)
        self.assertEqual(app.dates(periods[0])[0],"2026-03-02")
        self.assertEqual(app.dates(periods[-1])[-1],"2026-04-12")
        self.assertEqual(periods[-1]["label_end"],"2026-04-27 09:00:00")
        with self.assertRaisesRegex(ValueError,"cutoff"):
            app.dates(dict(periods[0],cutoff=periods[1]["cutoff"]))

    def test_missing_day_never_schedules_raw(self):
        plans,checks=app.make_plans({"a","b"},{"a":{"source_scope":["p"],"sha":"abc"}},{"p"})
        self.assertEqual(list(plans),["a"])
        self.assertFalse(plans["a"]["raw"])
        self.assertEqual(checks[1]["status"],"missing_or_incomplete_cache")
        with self.assertRaisesRegex(ValueError,"lacks"):
            app.make_plans({"a"},{"a":{"source_scope":["wrong"],"sha":"abc"}},{"p"})

    def test_exact_tie_probabilities(self):
        for n in range(1,9):
            for m in range(n+1):
                for k in range(n+1):
                    y=set(range(m))
                    chosen=list(map(set,itertools.combinations(range(n),k)))
                    pair=scores.chance(n,m,k)
                    self.assertAlmostEqual(pair[0],np.mean([bool(x&y) for x in chosen]))
                    self.assertAlmostEqual(pair[1],np.mean([y<=x for x in chosen]))

    def test_budget_and_ineligible(self):
        frame=example()
        rank=scores.priorities(frame,"rx_sync_p95")
        self.assertEqual(set(rank.index),set("abcdfg"))
        self.assertEqual(list(scores.priorities(frame,"sync_then_duration").index[:3]),list("dcb"))
        events=pd.DataFrame(dict(event_id=[1,1,2,2,3],object_id=list("abcea")))
        audit,res=scores.fixed_k(rank,events,2)
        self.assertEqual(audit["tied"],4)
        self.assertEqual(audit["seats"],2)
        np.testing.assert_allclose(res.expected_any,[5/6,.5,.5])
        np.testing.assert_allclose(res.expected_all,[1/6,0,.5])
        self.assertEqual(res.usable.tolist(),[2,1,1])
        self.assertTrue((res.any_hit>=res.guaranteed).all() and (res.any_hit<=res.possible).all())
        with self.assertRaisesRegex(ValueError,"Insufficient"):
            scores.fixed_k(rank,events,7)

    def test_row_order_and_future_labels(self):
        frame=example()
        rank=scores.priorities(frame,"rx_sync_p95")
        frame["future_labels"]=np.arange(len(frame))
        pd.testing.assert_frame_equal(rank,scores.priorities(frame.iloc[::-1],"rx_sync_p95"))

    def test_day_resume_one_and_two_workers(self):
        key="tiny"
        keys=[("A|1|0",str(i)) for i in range(3)]
        items={}
        for day in ("2026-03-02","2026-03-03"):
            df=pd.DataFrame({"sample_time":np.repeat(pd.date_range(day,periods=96,freq="15min"),3),
                 "pon_key":keys[0][0],"ont":[i for _,i in keys]*96,
                 **{k:-19. if j==0 else 0. for j,k in enumerate(app.cache.COLS)}})
            path=self.root/(day+".pkl.gz")
            df.to_pickle(path,compression="gzip")
            pons=[keys[0][0]]
            items[day]=dict(path=str(path),stamp=app.cache.stamp(path),kind="v2",source_scope=pons,
                sha=app.hashfile(path),rows=len(df),scope_digest=app.digest(pons),scope_verification="test")
        plans,_=app.make_plans(set(items),items,set(pons))
        first=app.run_days(plans,{"keys":keys},self.root,key,2)
        second=app.run_days(plans,{"keys":keys},self.root,key,1)
        self.assertEqual(first,second)
        self.assertEqual(first[0]["matched"],288)
        with self.assertRaisesRegex(ValueError,"checkpoint changed"):
            app.run_days(plans,{"keys":keys},self.root,"modified",1)

    def test_five_windows_no_lookahead_and_reuse(self):
        src=app.isolated("e0_inputs")
        src.ISSUES=app.ISSUES
        periods=src.calendar()
        days=sorted({d for p in periods for d in app.dates(p)})
        plans={d:dict(day=d) for d in days}
        dest=self.root/"export"
        dest.mkdir()
        scope=dict(groups={"example":{}},keys=[("A","1")])
        visited=[]
        def read(path, sig):
            visited.append(path.stem)
            return {"seen":np.ones((1,96)), "data":np.zeros((1,96,8))}
        def extract(groups,keys,load_day,output):
            for i in range(14):load_day(i)
            return pd.DataFrame({"object_id":["example"]})
        with patch.object(app.cache,"checked_npz",side_effect=read),patch.object(app,"groups_for_window",side_effect=extract):
            frames=app.features(periods,plans,scope,self.root,"test",dest)
            self.assertEqual(visited,[d for p in periods for d in app.dates(p)])
            self.assertEqual(len(frames),5)
            visited.clear()
            app.features(periods,plans,scope,self.root,"test",dest)
            self.assertFalse(visited)
            with self.assertRaisesRegex(ValueError,"checkpoint"):
                app.features(periods,plans,scope,self.root,"changed",dest)

    def test_separate_stages_and_denominators(self):
        keys,groups,links,guards=base.fixture()
        seen,values=base.synthetic(len(keys))
        f=base.window(keys,groups,seen,values)
        result=scores.evaluate({when:f.copy() for when in guards},links,guards,self.root,budgets=(2,))
        self.assertEqual(result["cells"],28)
        top=pd.read_csv(self.root/"topk.csv")
        self.assertTrue((top.events==1).all())
        self.assertTrue((top.loc[top.stage=="S3","targets"]==2).all())
        self.assertEqual(set(top.scope),{7,14})
        self.assertEqual(set(top.repeat_previous.dropna()),{2})
        self.assertTrue((top.loc[top.rule==scores.REFERENCE,"change_vs_level"]==0).all())

    def test_history_excludes_future_overlapping_and_prior_om(self):
        import e0_inputs
        keys,groups,links,guards=base.fixture()
        seen,values=base.synthetic(len(keys))
        f=base.window(keys,groups,seen,values)
        times=sorted(guards)
        frames={when:f.copy() for when in times}
        frames["2026-02-23 09:00:00"]=f.copy()
        path=self.root/"positive_eligibility_audit.csv"
        path.write_text("in_full_topology,object_id,detected_time\nTrue,b1,2026-02-05 15:15:00\n")
        with patch.dict(e0_inputs.PINS,{path.name:e0_inputs.hashfile(path)}):
            scores.history_check(frames,links,self.root,self.root)
        h=pd.read_csv(self.root/"self_history_posthoc.csv")
        self.assertEqual(set(h.reference_issue),{times[0]})
        self.assertEqual(set(h.issue),{times[1]})
        self.assertTrue(h[h.object_id=="b1"].clean_reference_win.isna().all())
        self.assertTrue(h[h.object_id=="c1"].clean_reference_win.eq(.5).all())
