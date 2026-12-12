"""Synthetic software checks only; no physical simulation or research results."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from . import data
from .data import DURATIONS,key,probe_profile,project
from .analysis import followup_analysis
from wrist_phase1_v1.model import fit
from wrist_phase1_v1.test_phase1 import fixture

class ScreenTests(unittest.TestCase):
    def test_only_duration_changes(self):
        base=data.PROBE_ACTION
        for t in DURATIONS:
            p=probe_profile(t)
            self.assertEqual(p.duration,t)
            self.assertEqual(p.amplitude,base.amplitude);self.assertEqual(p.hz,base.hz)
            self.assertEqual(p.alternate,base.alternate)
            self.assertEqual((2+t)+4.5,6.5+t)

    def test_actual_execution_per_duration_and_resume(self):
        calls=[]
        def sample(plant,damping,profile,noise):
            calls.append((profile.duration,noise))
            return dict(values=[0.]*6,error=None)
        with tempfile.TemporaryDirectory() as td,patch.object(data,'sample',side_effect=sample):
            root=Path(td)
            rows=data.collect(root,object(),'train',1,18112000,'hash')
            self.assertEqual(len(calls),25)  # 1 baseline + 4 independently executed durations x 6
            for t in DURATIONS:self.assertEqual(sum(d==t for d,_ in calls),6)
            self.assertEqual(len({s for _,s in calls}),25)
            data.collect(root,object(),'train',1,18112000,'hash')
            self.assertEqual(len(calls),25)
            self.assertEqual(project(rows,.75)[0]['probe'],rows[0]['probes']['0.75'])

    def test_followup_upper_bound_and_no_mutation(self):
        rows=[fixture(i) for i in range(16)]
        model=fit(rows,26);model.threshold=.8
        before=json.dumps(rows)
        s=followup_analysis(model,rows,.75,0,[f'action{i}' for i in range(25)])
        self.assertGreaterEqual(s['hindsight_per_case_correct'],s['hindsight_best_fixed_correct'])
        self.assertEqual(json.dumps(rows),before)
        self.assertEqual(s['probe']['mean_acquisition_s'],2.75)
        self.assertEqual(s['fixed_followup']['mean_acquisition_s'],7.25)

    def test_pipeline_seals_screens_and_confirms_separately(self):
        from . import run
        from wrist_phase1_v1.run import check
        with tempfile.TemporaryDirectory() as td:
            folder=Path(td);asset=folder/'asset';asset.mkdir();(asset/'panda.xml').write_text('test fixture, no real physics')
            root=folder/'out';calls=[]
            def collect(out,plant,split,count,start,ph,full=False):
                if split=='screen':check(out,'screen-model-seal.json')
                if split=='confirmation':check(out,'followup-seal.json')
                calls.append((split,full));rows=[]
                for i in range(count):
                    r=fixture(i,full=full)
                    probes={}
                    for t in DURATIONS:
                        reps=fixture(i,False)['probe']
                        if t<2.5:reps=[dict(values=[0.]*6,error=None) for _ in range(6)]
                        probes[key(t)]=reps
                    r.pop('probe');r.update(seed=start+i,probes=probes,protocol_hash=ph);rows.append(r)
                (out/(split+('-full' if full else '-probes')+'.json')).write_text(json.dumps(rows))
                return rows
            args=['run','--asset-dir',str(asset),'--out',str(root),'--smoke']
            with patch.object(run,'make_plant',return_value=object()),patch.object(run,'collect',side_effect=collect),contextlib.redirect_stdout(io.StringIO()):
                with patch('sys.argv',args):run.main()
                summary=json.loads((root/'screen-summary.json').read_text())
                self.assertEqual(summary['eligible_durations'],[.75,1.,1.5])
                self.assertEqual(calls,[('train',False),('validation',False),('screen',False)])
                self.assertTrue((root/'probe_duration_accuracy.png').exists())
                with patch('sys.argv',args+['--stage','followup']):run.main()
                follow=json.loads((root/'followup-summary.json').read_text())
                self.assertEqual(len(follow['results']),3)
                self.assertEqual(calls[-1],('confirmation',True))
                with patch('sys.argv',args+['--stage','followup']):run.main()
                self.assertEqual(len(calls),6)

if __name__=='__main__':unittest.main()
