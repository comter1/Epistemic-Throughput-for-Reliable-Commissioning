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

class FrictionTests(unittest.TestCase):
    def test_original_damping_and_matched_nuisance(self):
        from .data import friction_for
        self.assertEqual(list(RANGES.values()),[0.,.25,.5,1.])
        self.assertEqual(data.PROBE_ACTION.duration,2.5)
        self.assertEqual(len(data.ACTIONS),25)
        for mask in range(8):
            arrays=[damping_for(26112000+mask,mask,b) for b in BANDS]
            for arr in arrays:self.assertEqual(arr,arrays[0])
            for j,v in enumerate(arrays[0]):
                lo,hi=(3.25,5.5) if mask&(1<<j) else (.75,1.35)
                self.assertTrue(lo<=v<hi)
            fs=[np.array(friction_for(26112000+mask,b)) for b in BANDS]
            np.testing.assert_array_equal(fs[0],[0.,0.,0.])
            np.testing.assert_allclose(fs[1]*4,fs[3])
            np.testing.assert_allclose(fs[2]*2,fs[3])

    def test_runtime_friction_constraints_without_stepping(self):
        # Minimal engine integration check, not a Panda physical research trial.
        import mujoco
        m=mujoco.MjModel.from_xml_string('<mujoco><worldbody><body><joint type="hinge"/><geom type="sphere" size=".1" mass="1"/></body></worldbody></mujoco>')
        for friction in (0.,.5,0.):
            m.dof_frictionloss[0]=friction
            state=mujoco.MjData(m);mujoco.mj_forward(m,state)
            self.assertEqual(state.nefc, int(friction>0))
            self.assertEqual(state.time,0.)

    def test_private_parameters_not_used_as_features(self):
        from .baseline import training_arrays
        import copy
        rows=[fixture(i,False) for i in range(8)]
        before=training_arrays(rows)
        poisoned=copy.deepcopy(rows)
        for r in poisoned:r.update(damping=[999]*3,friction_nm=[999]*3,seed=-1)
        self.assertEqual(before,training_arrays(poisoned))

    def test_confidence_abstention_does_not_create_headroom(self):
        from .analysis import screen
        from .baseline import fit_forest
        from wrist_phase1_v1.model import fit
        rows=[fixture(i,False) for i in range(16)]
        model=fit(rows,1);model.threshold=1.01
        forest=fit_forest(rows)
        result=screen(model,rows,[1e9]*3,'f1',forest)
        self.assertEqual(result['diagnoser']['correct'],0)
        self.assertEqual(result['forced_probe_correct'],16)
        self.assertFalse(result['eligible_followup'])
        rows[0]['probe'][0]=dict(values=None,error='injected software-test failure')
        result=screen(model,rows,[1e9]*3,'f1',forest)
        self.assertEqual(result['diagnoser']['failures'],1)
        self.assertEqual(result['forest_baseline']['n'],16)
        self.assertFalse(result['eligible_followup'])

    def test_actual_condition_execution_and_no_cross_band_reuse(self):
        calls=[]
        def sample(plant,damping,profile,noise):
            calls.append((tuple(damping),profile.duration,noise,tuple(plant.model.dof_frictionloss[4:7])));return dict(values=[0.]*6,error=None)
        with tempfile.TemporaryDirectory() as td,patch.object(data,'sample',side_effect=sample):
            root=Path(td)
            from types import SimpleNamespace
            plant=SimpleNamespace(model=SimpleNamespace(dof_frictionloss=np.zeros(7)))
            rows=data.collect(root,plant,'train',2,26112000,'ph')
            self.assertEqual(len(calls),56)
            self.assertEqual(sum(t==2.5 for _,t,_,_ in calls),48)
            self.assertEqual(len({s for _,_,s,_ in calls}),56)
            data.collect(root,plant,'train',2,26112000,'ph')
            self.assertEqual(len(calls),56)
            full=data.collect(root,plant,'train',2,26112000,'ph',['f1'])
            self.assertEqual(len(calls),356)
            expected=tuple(data.friction_for(26112000,'f1'))
            self.assertTrue(all(c[3]==expected for c in calls[56:206]))
            expected=tuple(data.friction_for(26112001,'f1'))
            self.assertTrue(all(c[3]==expected for c in calls[206:]))
            self.assertTrue(all(c[3]==(0.,0.,0.) for c in calls[:7]))
            self.assertEqual(len(project(full,'f1')[0]['rechecks']),25)
            self.assertEqual(len(project(full,'f0')[0]['rechecks']),0)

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
                        if band=='f1':c['probe']=[dict(values=[0.]*6,error=None) for _ in range(6)]
                        conditions[band]={k:c[k] for k in ('probe','rechecks','baseline_error')}
                        conditions[band]['damping']=damping_for(start+i,i%8,band)
                    rows.append(dict(seed=start+i,fault_mask=i%8,conditions=conditions,protocol_hash=ph))
                (out/(split+('-full' if full else '-probes')+'.json')).write_text(json.dumps(rows))
                return rows
            args=['run','--asset-dir',str(asset),'--out',str(root),'--smoke']
            with patch.object(run,'make_plant',return_value=object()),patch.object(run,'collect',side_effect=collect),contextlib.redirect_stdout(io.StringIO()):
                with patch('sys.argv',args):run.main()
                s=json.loads((root/'screen-summary.json').read_text())
                self.assertEqual(s['eligible_bands'],['f1'])
                self.assertTrue(all(r['duration_s']==2.5 and r['initial_cost_s']==4.5 for r in s['results']))
                self.assertEqual(calls,[('train',False),('validation',False),('screen',False)])
                with patch('sys.argv',args+['--stage','followup']):run.main()
                f=json.loads((root/'followup-summary.json').read_text());self.assertEqual(len(f['results']),1)
                self.assertEqual(f['results'][0]['band'],'f1')
                self.assertEqual(calls[-1],('confirmation',['f1']))
                self.assertTrue((root/'friction_screen_accuracy.png').exists())
                with patch('sys.argv',args+['--stage','followup']):run.main()
                self.assertEqual(len(calls),6)

if __name__=='__main__':unittest.main()
