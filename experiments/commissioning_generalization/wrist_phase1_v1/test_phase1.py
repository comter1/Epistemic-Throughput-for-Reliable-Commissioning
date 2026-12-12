"""Deterministic interface tests and synthetic pipeline smoke; no MuJoCo run."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from .model import Model,Observation,fit,calibrate
from .planning import execute,Planner
from .data import Acquisition,validation_histories
from .reporting import score

class ToyModel:
    actions=3
    prior=np.array([.5,.5])
    def update(self,w,obs):return np.array([.9,.1]) if obs.values[0]>0 else np.array([.1,.9])
    def diagnose(self,w):return dict(states=[0,0,0],posterior=w.tolist(),marginal=[0.,0.,0.],resolved=True)

class SpyPlanner:
    def __init__(self):self.calls=[]
    def plan(self,belief,counts,steps):
        seq=[1 if belief[0]>.5 else 2]*steps
        self.calls.append(dict(belief=belief.tolist(),steps=steps,sequence=seq.copy()))
        return seq

def fixture(i,full=True):
    mask=i%8
    groups=[]
    for a in range(26 if full else 1):
        reps=[]
        for k in range(6):
            v=[.01*((mask>>j)&1)+.000001*(k-2.5) for j in range(3)]
            reps.append(dict(values=v+[abs(x) for x in v],error=None))
        groups.append(reps)
    return dict(seed=i,fault_mask=mask,damping=[1.,1.,1.],baseline_error=None,probe=groups[0],rechecks=groups[1:])

class Phase1Tests(unittest.TestCase):
    def run_toy(self,mode):
        planner=SpyPlanner();actions=[]
        def acquire(a):
            # Plan-Once must have committed B actions before the first real observation.
            if not actions:self.assertEqual(planner.calls[0]['steps'],3)
            actions.append(a);return Observation(a,(-1.,0.,0.,0.,0.,0.))
        result=execute(ToyModel(),planner,Observation(0,(1.,0.,0.,0.,0.,0.)),acquire,3,mode)
        return planner,actions,result

    def test_plan_once_commits_before_outcomes(self):
        planner,actions,r=self.run_toy('plan_once')
        self.assertEqual(len(planner.calls),1);self.assertEqual(actions,[1,1,1])
        self.assertEqual(r['committed'],[1,1,1]);self.assertEqual(r['acquisition_s'],18.)

    def test_adaptive_uses_new_evidence(self):
        planner,actions,r=self.run_toy('adaptive')
        self.assertEqual(actions,[1,2,2]);self.assertEqual(len(planner.calls),3)
        self.assertEqual(r['acquisition_s'],18.)

    def test_identical_initial_evidence_and_planner(self):
        a,_,_=self.run_toy('plan_once');b,_,_=self.run_toy('adaptive')
        self.assertEqual(a.calls[0],b.calls[0])

    def test_unexecuted_records_and_truth_cannot_change_probe(self):
        row=fixture(3);source=Acquisition(row);probe=source.probe()
        row['fault_mask']=7;row['damping']=[999.]*3;row['rechecks'][24][0]['values']=[999.]*6
        self.assertEqual(source.probe(),probe)
        self.assertEqual(source.counts,[0]*26)
        for _ in range(6):source(1)
        with self.assertRaises(RuntimeError):source(1)

    def test_unknown_not_normal(self):
        row=dict(truth=0,states=[-1]*3,status='unresolved',acquisition_s=13.5,planning_s=0.,diagnosis_s=0.)
        self.assertEqual(score([row])['correct'],0)
        row['states']=[0,0,0];self.assertEqual(score([row])['correct'],1)

    def test_model_calibration_and_real_beam(self):
        train=[fixture(i) for i in range(16)]
        model=fit(train,26);cal=calibrate(model,validation_histories(train,True),True)
        self.assertTrue(np.isfinite(model.means).all());self.assertLess(cal['threshold'],1.)
        b=model.update(model.prior,Acquisition(train[3]).probe())
        seq=Planner(model,width=2,scenarios=2).plan(b,[0]*26,2)
        self.assertEqual(len(seq),2);self.assertTrue(all(1<=x<=25 for x in seq))

    def test_mocked_pipeline_gate_freeze_and_outputs(self):
        from . import run
        with tempfile.TemporaryDirectory() as td:
            base=Path(td);asset=base/'asset';asset.mkdir();(asset/'panda.xml').write_text('synthetic test only')
            out=base/'run';calls=[]
            def fake_collect(root,plant,split,count,start,ph,full=False):
                if split=='test':run.check(root,'phase1-seal.json')
                if split=='screen':run.check(root,'probe-seal.json')
                calls.append((split,full));rows=[]
                for i in range(count):
                    row=fixture(i,full);row.update(seed=start+i,protocol_hash=ph);rows.append(row)
                (root/(split+('-full' if full else '-probe')+'.json')).write_text(json.dumps(rows))
                return rows
            class CheapPlanner:
                def __init__(self,*args):pass
                def plan(self,belief,counts,steps):return [1]*steps
            args=['run','--asset-dir',str(asset),'--out',str(out),'--smoke']
            with patch.object(run,'make_plant',return_value=object()),patch.object(run,'collect',side_effect=fake_collect),patch.object(run,'Planner',CheapPlanner),contextlib.redirect_stdout(io.StringIO()):
                with patch('sys.argv',args):run.main()
                self.assertEqual(calls,[('train',False),('validation',False),('screen',False)])
                self.assertTrue(json.loads((out/'probe-check.json').read_text())['saturated'])
                with patch('sys.argv',args+['--stage','phase1']):
                    with self.assertRaises(SystemExit):run.main()
                self.assertFalse(any(full for _,full in calls))
                with patch('sys.argv',args+['--stage','phase1','--allow-saturated']):run.main()
                s=json.loads((out/'summary.json').read_text());self.assertEqual(len(s['summaries']),10)
                self.assertTrue((out/'accuracy_by_budget.png').exists());self.assertTrue((out/'paired_difference.pdf').exists())
                for r in s['summaries']:self.assertEqual(r['mean_acquisition_s'],4.5+4.5*r['budget'])
                with (out/'model.npz').open('ab') as f:f.write(b'tamper')
                with self.assertRaises(ValueError):run.check(out,'phase1-seal.json')

if __name__=='__main__':unittest.main()
