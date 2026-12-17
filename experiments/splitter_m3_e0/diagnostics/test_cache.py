import numpy as np
import pandas as pd
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,main
import audit_m3_cache as tool


class TestCache(TestCase):
    def example(self):
        return pd.DataFrame({'sample_time':pd.date_range('2026-03-02',periods=96,freq='15min'),
                             'pon_key':['A']*96,'ont':['1']*50+['2']*46,tool.RX:[-25]*45+[np.nan]*51})
    def read(self,df,matched=50,rx=45):
        return tool.aggregate_day(df,"2026-03-02",{'A|1':0},['A','B'],{'A':0,'B':1},{'matched':matched,'rx':rx})
    def test_source_and_join(self):
        items,s,r=self.read(self.example())
        self.assertEqual([items[0][k] for k in ('source_slots','joined_slots','rx_slots','source_only_slots')],[96,50,45,46])
        self.assertEqual([s[0],r[0],items[1]['missing_run_source']],[50,45,96])
        self.assertEqual(items[0]['source_mask'],'ff'*12)
    def test_category_and_outside_scope(self):
        df=self.example()
        df.loc[50:,'pon_key']='C'
        df['pon_key']=df.pon_key.astype('category')
        items,s,r=self.read(df)
        self.assertEqual([items[0]['source_slots'],items[0]['joined_slots'],s[0],r[0]],[50,50,50,45])
    def test_duplicate(self):
        df=self.example()
        with self.assertRaisesRegex(ValueError,'Duplicate'):
            self.read(pd.concat([df,df.iloc[:1]],ignore_index=True),51,46)
    def test_gap(self):
        with self.assertRaisesRegex(ValueError,'Missing source slots'):
            self.read(self.example()[:-1])
    def test_timestamp(self):
        df=self.example()
        df.loc[0,'sample_time']=pd.Timestamp('2026-03-02 00:01')
        with self.assertRaisesRegex(ValueError,'Invalid day'):
            self.read(df)
    def test_wrong_version(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'bad.zip'
            path.write_bytes(b'wrong')
            with self.assertRaises((ValueError, __import__('zipfile').BadZipFile)):
                tool.load_review(path)
    def test_daily_gate(self):
        x=np.array([[24]*4+[0]*3+[24]*4+[0]*3,[24]*7+[24]*3+[23]*4,[12]*14,[8]*14,[0]*14])
        self.assertEqual(tool.qualify(x,24).tolist(),[True,False,False,False,False])
        self.assertEqual(tool.qualify(x,12).tolist(),[True,True,True,False,False])
        self.assertEqual(tool.qualify(x,8).tolist(),[True,True,True,True,False])
    def test_five_period_aggregation(self):
        groups={str(i):dict(affected=[3*i,3*i+1,3*i+2],stage='S2' if i%2 else 'S3',pon_key='a')for i in range(122)}
        seen=np.full((366,42),96,dtype=int);rx=seen.copy()
        rx[92*3:]=12
        frames={when:pd.DataFrame([dict(object_id=str(i),pon_key='a',rx_paired=3 if i<92 else 0,rx_supported=int(i<92),
                pon_coverage_before=1.,pon_coverage_now=1.)for i in range(122)]).set_index('object_id') for when in tool.ANCHORS}
        links=[]
        for i in range(122):
            ev=i%67 if i<92 else 67+(i-92)%21
            links.append(dict(event_id=str(ev),object_id=str(i),issue=tool.ANCHORS[ev%5],om=str(ev),pon_key='a'))
            groups[str(i)]['stage']='S2' if ev%2 else 'S3'
        table=[dict(day=str(d.date()),pon_key='a',source_slots=96,joined_slots=96,source_only_slots=0,rx_slots=96,
                    source_rows=96,matched_rows=96,valid_rx_rows=96)for d in pd.date_range('2026-03-02',periods=42)]
        with TemporaryDirectory() as tmp:
            counts=tool.analyse(dict(groups=groups),frames,pd.DataFrame(links),table,seen,rx,Path(tmp))
            self.assertEqual(counts,{'24':67,'12':88,'8':88})
            self.assertEqual(len(list(Path(tmp).glob('*.csv'))),5)
            frames[tool.ANCHORS[-1]].iloc[0,1]=0
            with self.assertRaisesRegex(ValueError,'not reproducible'):
                tool.analyse(dict(groups=groups),frames,pd.DataFrame(links),table,seen,rx,Path(tmp))

if __name__=="__main__":main(verbosity=2)
