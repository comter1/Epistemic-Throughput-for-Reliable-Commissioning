"""Software/mock checks only. No Panda physics experiments."""
import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from wrist_phase1_v1.model import Observation,fit
from wrist_phase1_v1.test_phase1 import fixture,ToyModel
from .planning import execute,Planner
from .data import PhysicalCase
from . import data

class ToyPlanner:
    def __init__(self,*args):self.next_calls=0
    def pair(self,w):return [1,1],.5
    def next(self,w):
        self.next_calls+=1
        return (2 if w[1]>w[0] else 1),.6

class ExperimentTests(unittest.TestCase):
    def test_only_adaptive_revises_after_first_observation(self):
        outputs=[]
        for method in ('plan_once','adaptive'):
            actions=[];planner=ToyPlanner()
            def acquire(a):
                actions.append(a);return Observation(a,(-1.,0.,0.,0.,0.,0.))
            r=execute(ToyModel(),planner,Observation(0,(1.,0.,0.,0.,0.,0.)),acquire,method)
            outputs.append(r)
            self.assertEqual(actions,[1,1] if method=='plan_once' else [1,2])
            self.assertEqual(planner.next_calls,int(method=='adaptive'))
            self.assertEqual(r['acquisition_s'],13.5)
        self.assertEqual(outputs[0]['trace'][0],outputs[1]['trace'][0])
        self.assertEqual(outputs[0]['committed'],outputs[1]['committed'])

    def test_enumerated_pair_matches_scalar_objective_and_ignores_threshold(self):
        model=fit([fixture(i) for i in range(16)],26);planner=Planner(model,4)
        belief=model.prior
        pair,value=planner.pair(belief)
        first,second=planner.likelihoods(belief,2);candidates=[]
        for a in range(25):
            for b in range(25):
                v,e=planner.utility((np.log(belief)[None,:]+first[a]+second[b])[None,:,:])
                candidates.append((float(v[0]),float(e[0]),a+1,b+1))
        best=min(candidates,key=lambda x:(-x[0],-x[1],x[2],x[3]))
        self.assertEqual(pair,list(best[2:]));self.assertAlmostEqual(value,best[0])
        model.threshold=1.01
        self.assertEqual(planner.pair(belief),(pair,value))
        self.assertTrue(1<=planner.next(belief)[0]<=25)

    def test_paired_cache_independent_repeats_and_fixed_friction(self):
        calls=[]
        def sample(plant,damping,profile,noise):
            calls.append((tuple(plant.model.dof_frictionloss[4:7]),noise))
            return dict(values=[float(len(calls))]*6,error=None)
        plant=SimpleNamespace(model=SimpleNamespace(dof_frictionloss=np.zeros(7)))
        with tempfile.TemporaryDirectory() as td,patch.object(data,'sample',side_effect=sample):
            case=PhysicalCase(Path(td),plant,0,30112000,'ph');case.probe()
            one=case.acquisition();adaptive=case.acquisition()
            first=one(1);second=one(1)
            self.assertEqual(first,adaptive(1));self.assertEqual(second,adaptive(1))
            self.assertNotEqual(first,second);self.assertEqual(len(calls),4)
            self.assertEqual(len({n for _,n in calls}),4)
            self.assertTrue(all(f==tuple(case.row['friction_nm']) for f,_ in calls))
            with self.assertRaises(ValueError):one(2)
            resumed=PhysicalCase(Path(td),plant,0,30112000,'ph')
            self.assertEqual(resumed.probe(),case.probe());self.assertEqual(len(calls),4)
            case.row['observations']['probe']['values'][0]=999
            data.atomic_json(case.path,case.row)
            with self.assertRaises(ValueError):PhysicalCase(Path(td),plant,0,30112000,'ph')

    def test_private_truth_and_unacquired_cache_do_not_change_choices(self):
        from wrist_phase1_v1.data import Acquisition
        model=fit([fixture(i) for i in range(16)],26);planner=Planner(model,4)
        row=fixture(3);original=Acquisition(row).probe()
        plan=planner.pair(model.update(model.prior,original))
        row['fault_mask']=0;row['damping']=[999]*3;row['friction_nm']=[999]*3
        row['rechecks'][-1][0]['values']=[999]*6
        acquired=Acquisition(row).probe()
        self.assertEqual(plan,planner.pair(model.update(model.prior,acquired)))

    def test_failure_retained_in_primary_and_confidence_scores(self):
        from .reporting import summarize
        good=dict(forced_mask=0,truth=0,status='completed',states=[-1]*3,resolved=False,
            acquisition_s=13.5,planning_s=0.,diagnosis_s=0.,changed_second=False)
        bad={**good,'forced_mask':None,'status':'failed'}
        s=summarize([dict(truth=0,probe_forced_mask=0,plan_once=good,adaptive=bad)])
        self.assertEqual(s['summaries'][0]['correct'],1)
        self.assertEqual(s['summaries'][0]['confidence_correct'],0)
        self.assertEqual(s['summaries'][1]['failures'],1)
        self.assertEqual(s['paired']['losses'],1)

    def test_source_import_uses_only_sealed_train_validation(self):
        from .data import import_source
        from wrist_phase1_v1.run import seal,save
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            protocol=dict(version='unknown-dry-friction-screen-v1',smoke=False,bands={'f1':[0.,1.]},
                base_damping=[.75,1.35],high_damping=[3.25,5.5],probe=vars(data.PROBE_ACTION),
                actions=[vars(x) for x in data.ACTIONS],splits={s:dict(start=start,count=16) for s,start in [('train',26112000),('validation',26312000)]})
            save(root/'protocol.json',protocol)
            for split in ('train','validation'):
                rows=[]
                for i in range(16):
                    case=protocol['splits'][split]['start']+i;r=fixture(i)
                    r.update(damping=data.damping_for(case,i%8,'f1'),friction_nm=data.friction_for(case,'f1'))
                    rows.append(dict(seed=case,fault_mask=i%8,conditions={'f1':{k:v for k,v in r.items() if k not in ('seed','fault_mask')}}))
                save(root/(split+'-full.json'),rows)
            # This must never be parsed or used for fitting/selection.
            (root/'confirmation-full.json').write_text('THIS IS NOT JSON')
            seal(root,'followup-seal.json',['protocol.json','train-full.json','validation-full.json'])
            rows,provenance=import_source(root)
            self.assertEqual(len(rows['train']),16)
            self.assertNotIn('confirmation-full.json',provenance)
            with (root/'train-full.json').open('a') as f:f.write(' ')
            with self.assertRaises(ValueError):import_source(root)

    def test_mock_pipeline_freezes_before_test_and_resumes(self):
        from . import run
        from wrist_phase1_v1.run import check,sha
        with tempfile.TemporaryDirectory() as td:
            base=Path(td);asset=base/'asset';asset.mkdir();(asset/'panda.xml').write_text('software fixture only')
            source=base/'source';source.mkdir();root=base/'out'
            (source/'protocol.json').write_text(json.dumps(dict(asset_hashes={'panda.xml':sha(asset/'panda.xml')},versions={'mujoco':run.mujoco.__version__})))
            rows={s:[fixture(i) for i in range(16)] for s in ('train','validation')}
            rows['validation']=[{**r,'seed':100+r['seed']} for r in rows['validation']]
            plant=SimpleNamespace(model=SimpleNamespace(dof_frictionloss=np.zeros(7)))
            calls=[]
            def sample(plant,damping,profile,noise):
                check(root,'model-seal.json');calls.append(noise)
                v=[.01*int(x>3.) for x in damping]
                return dict(values=v+v,error=None)
            args=['run','--source-run',str(source),'--asset-dir',str(asset),'--out',str(root),'--smoke']
            with patch.object(run,'import_source',return_value=(rows,{'fixture':'not-real-data'})),patch.object(run,'make_plant',return_value=plant),patch.object(run,'Planner',ToyPlanner),patch.object(data,'sample',side_effect=sample),contextlib.redirect_stdout(io.StringIO()),patch('sys.argv',args):
                run.main();n=len(calls);self.assertGreater(n,0)
                s=json.loads((root/'summary.json').read_text())
                self.assertEqual([x['n'] for x in s['summaries']],[16,16])
                self.assertTrue((root/'adaptive_comparison.png').exists())
                run.main();self.assertEqual(len(calls),n)
                check(root,'result-seal.json')
                with (root/'model.npz').open('ab') as f:f.write(b'tamper')
                with self.assertRaises(ValueError):run.main()

if __name__=='__main__':unittest.main()
