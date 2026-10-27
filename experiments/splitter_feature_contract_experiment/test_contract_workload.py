"""Ranking workload continuity is observed, never an inferred normal label."""
import tempfile
import unittest
from pathlib import Path
import pandas as pd
from contract_workload import report


class WorkloadTests(unittest.TestCase):
    def test_gaps_censor_streaks_and_unmatched_is_not_false_positive(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            frame=pd.DataFrame([dict(decision_time=t,model_name='A',board='all_objects',stage='S2',object_id='g',rank=1)
                for t in ['2026-08-01 00:00','2026-08-01 00:15','2026-08-01 01:00']])
            frame.to_csv(root/'top.csv.gz',index=False,compression='gzip')
            mapped=pd.DataFrame(dict(object_id=['other'],detected_time=[pd.Timestamp('2026-08-01 00:30')]))
            report(root/'top.csv.gz',mapped,root)
            rows=pd.read_csv(root/'object_board_workload.csv')
            self.assertTrue(rows.entry_episodes.eq(2).all())
            self.assertTrue(rows.longest_consecutive_snapshots.eq(2).all())
            self.assertTrue(rows.censored_gap_entries.eq(1).all())
            self.assertTrue(rows.unmatched_known_om_episodes.eq(2).all())
            self.assertTrue(rows.not_confirmed_false_alarms.all())


if __name__=='__main__':
    unittest.main()
