"""Synthetic software tests only; no physical research run."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from . import data
from .data import BANDS,RANGES,damping_for,project
from wrist_phase1_v1.test_phase1 import fixture

class SeverityTests(unittest.TestCase):
    def test_predeclared_ranges_and_matched_quantiles(self):
        self.assertEqual(list(RANGES.values()),[(1.4,1.8),(1.8,2.4),(2.4,3.25),(3.25,5.5)])
        self.assertEqual(data.PROBE_ACTION.duration,2.5);self.assertEqual(data.PROBE_ACTION.hz,.5)
        for mask in range(8):
            arrays=[damping_for(22112000+mask,mask,b) for b in BANDS]
            for j in range(3):
                if mask&(1<<j):
                    qs=[]
                    for b,d in zip(BANDS,arrays):
                        lo,hi=RANGES[b];self.assertTrue(lo<=d[j]<hi);qs.append((d[j]-lo)/(hi-lo))
                    np.testing.assert_allclose(qs,[qs[0]]*4,atol=1e-14)
                else:
                    self.assertTrue(.75<=arrays[0][j]<1.35)
                    self.assertEqual([x[j] for x in arrays],[arrays[0][j]]*4)

    def test_actual_condition_execution_and_no_cross_band_reuse(self):
        calls=[]
        def sample(plant,damping,profile,noise):
            calls.append((tuple(damping),profile.duration,noise));return dict(values=[0.]*6,error=None)
        with tempfile.TemporaryDirectory() as td,patch.object(data,'sample',side_effect=sample):
            root=Path(td)
            rows=data.collect(root,object(),'train',2,22112000,'ph')
            self.assertEqual(len(calls),56)
            self.assertEqual(sum(t==2.5 for _,t,_ in calls),48)
            self.assertEqual(len({s for _,_,s in calls}),56)
            data.collect(root,object(),'train',2,22112000,'ph')
            self.assertEqual(len(calls),56)
            full=data.collect(root,object(),'train',2,22112000,'ph',['light1'])
            self.assertEqual(len(calls),356)
            self.assertEqual(len(project(full,'light1')[0]['rechecks']),25)
            self.assertEqual(len(project(full,'reference')[0]['rechecks']),0)

    def test_pipeline_seals_models_and_preserves_probe_duration(self):
        from . import run
        from wrist_phase1_v1.run import check
        with tempfile.TemporaryDirectory() as td:
            folder=Path(td);asset=folder/'asset';asset.mkdir();(asset/'panda.xml').write_text('artificial fixture only')
            root=folder/'out';calls=[]
            def collect(out,plant,split,count,start,ph,full=False):
                if split=='screen':check(out,'screen-model-seal.json')
                if split=='confirmation':check(out,'followup-seal.json')
                calls.append((split,full));rows=[]
                for i in range(count):
                    conditions={}
                    for band in BANDS:
                        c=fixture(i,bool(full and band in full))
                        if band=='light1':c['probe']=[dict(values=[0.]*6,error=None) for _ in range(6)]
                        conditions[band]={k:c[k] for k in ('probe','rechecks','baseline_error')}
                        conditions[band]['damping']=damping_for(start+i,i%8,band)
                    rows.append(dict(seed=start+i,fault_mask=i%8,conditions=conditions,protocol_hash=ph))
                (out/(split+('-full' if full else '-probes')+'.json')).write_text(json.dumps(rows))
                return rows
            args=['run','--asset-dir',str(asset),'--out',str(root),'--smoke']
            with patch.object(run,'make_plant',return_value=object()),patch.object(run,'collect',side_effect=collect),contextlib.redirect_stdout(io.StringIO()):
                with patch('sys.argv',args):run.main()
                s=json.loads((root/'screen-summary.json').read_text())
                self.assertEqual(s['eligible_bands'],['light1'])
                self.assertTrue(all(r['duration_s']==2.5 and r['initial_cost_s']==4.5 for r in s['results']))
                self.assertEqual(calls,[('train',False),('validation',False),('screen',False)])
                with patch('sys.argv',args+['--stage','followup']):run.main()
                f=json.loads((root/'followup-summary.json').read_text());self.assertEqual(len(f['results']),1)
                self.assertEqual(f['results'][0]['band'],'light1')
                self.assertEqual(calls[-1],('confirmation',['light1']))
                self.assertTrue((root/'damping_severity_accuracy.png').exists())
                with patch('sys.argv',args+['--stage','followup']):run.main()
                self.assertEqual(len(calls),6)

if __name__=='__main__':unittest.main()
