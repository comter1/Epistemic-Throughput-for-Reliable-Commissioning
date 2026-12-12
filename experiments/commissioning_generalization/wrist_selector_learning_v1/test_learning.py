"""Artificial fixtures test software only; never reported as physical evidence."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import contextlib
import io
import numpy as np
from .selection import Selector,Probe
from .learning import label_vector,fit_models,evaluate,summarize,public_probe
from .run import check_seal,seal_files,sha,save
from wrist_three_joint_pilot.run import ACTIONS

PROFILES=[vars(p) for p in ACTIONS]
Q=dict(baseline=[0.,0.,0.],scale=[1.,1.,1.])

def fixture(i):
    m=i%8
    slope=[float(bool(m&(1<<j)))+.001*i for j in range(3)]
    pairs=[];masks=[]
    for profile in PROFILES:
        amp=np.asarray(profile['amplitude'])
        alt=np.asarray(profile['alternate'] or [0.,0.,0.])
        active=sum(1<<j for j in range(3) if abs(amp[j])+abs(alt[j])>0)
        mask=m&active
        trial=dict(rms_rad=[.03 if mask&(1<<j) else 0. for j in range(3)],physical_seconds=4.5,contact_ticks=0)
        pairs.append([trial,trial]);masks.append([mask,mask])
    return dict(seed=i,fault_mask=m,damping=[999.,999.,999.],failed=None,
        probes={'1.0':dict(failed=None,observation=dict(slope=slope,physical_seconds=2.5,contact_ticks=0))},
        rechecks=pairs,masks=masks)

class SelectorTests(unittest.TestCase):
    def test_feature_dimension_and_all_625_pairs(self):
        s=Selector(PROFILES,**dict(baseline=Q['baseline'],scale=Q['scale']))
        self.assertEqual(len(s.pairs),625)
        self.assertEqual(s.features(Probe((1.,2.,3.))).shape,(625,27))
        with self.assertRaises(TypeError):s.choose('raw',fixture(1))

    def test_full_not_any_and_multiple_good_actions(self):
        masks=[[1,1],[3,3],[3,3]]
        pairs=[(i,j) for i in range(3) for j in range(3)]
        y=label_vector(masks,pairs)
        self.assertEqual(y[0],0.);self.assertEqual(float(y.sum()),4.)
        self.assertEqual(float(label_vector([[0,0]],[(0,0)]).sum()),0.)

    def test_private_truth_cannot_change_selection(self):
        s=Selector(PROFILES,Q['baseline'],Q['scale'])
        a=fixture(3);b=copy.deepcopy(a)
        b.update(seed=-100,fault_mask=7,damping=[-999.]*3,masks=[[7,7]]*25)
        for method in ('raw','normalized','joint_rule','fixed_train'):
            self.assertEqual(s.choose(method,public_probe(a)),s.choose(method,public_probe(b)))

    def test_joint_rule_can_choose_multi_axis(self):
        s=Selector(PROFILES,Q['baseline'],Q['scale'])
        pair=s.choose('joint_rule',Probe((1.,1.,.1)))
        self.assertEqual(PROFILES[pair[0]]['name'],'axes_56')
        self.assertEqual(pair[0],pair[1])

    def test_train_evaluate_and_freeze_on_artificial_fixtures(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            train=[fixture(i) for i in range(32)]
            val=[fixture(i+1000) for i in range(16)]
            # Keep validation feature distribution ordinary while IDs remain distinct.
            for i,r in enumerate(val):r['probes']['1.0']['observation']['slope']=fixture(i)['probes']['1.0']['observation']['slope']
            selector=fit_models(train,val,PROFILES,Q,root/'models',smoke=True)
            results=evaluate(selector,[fixture(i+32) for i in range(8)])
            summaries=summarize(results)
            self.assertEqual(len(results),56);self.assertEqual(len(summaries),7)
            self.assertTrue(all(r['acquisition_s']==13.5 for r in results))
            self.assertTrue(all(not r['complete'] for r in results if r['target']==0))
            self.assertFalse(selector.models['gradient_boosting'].early_stopping)
            # Freeze checker rejects any changed model artifact.
            save(root/'seal.json',dict(files={'models/selector.joblib':sha(root/'models/selector.joblib')}))
            check_seal(root)
            with (root/'models/selector.joblib').open('ab') as f:f.write(b'changed')
            with self.assertRaises(ValueError):check_seal(root)

    def test_pipeline_seals_before_test_and_resumes(self):
        from . import run
        with tempfile.TemporaryDirectory() as td:
            folder=Path(td);asset=folder/'asset';asset.mkdir();(asset/'panda.xml').write_text('artificial fixture only')
            out=folder/'run';observed=[]
            def fake_collect(plant,root,split,count,start,protocol_hash):
                if split=='test':check_seal(root)
                observed.append(split)
                rows=[]
                for i in range(count):
                    r=fixture(i);r.update(seed=start+i,split=split,protocol_sha256=protocol_hash);rows.append(r)
                (root/(split+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in rows))
                return rows
            args=['run','--asset-dir',str(asset),'--out',str(out),'--smoke']
            with patch('sys.argv',args),patch.object(run,'make_plant',return_value=object()),patch.object(run,'qualify',return_value=Q),patch.object(run,'collect',side_effect=fake_collect),contextlib.redirect_stdout(io.StringIO()):
                run.main()
                self.assertEqual(observed,['train','validation','test'])
                self.assertTrue((out/'report.md').exists())
                self.assertEqual(json.loads((out/'test-summary.json').read_text())['n'],32)
                run.main()
                self.assertEqual(observed,['train','validation','test'])

    def test_training_failure_not_silently_removed(self):
        row=fixture(1);row['failed']='physical failure'
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):fit_models([row],[],PROFILES,Q,Path(td),smoke=True)

if __name__=='__main__':unittest.main()
