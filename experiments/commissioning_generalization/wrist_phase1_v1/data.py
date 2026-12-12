"""Independent physical observations. Cached repetitions are consumed once per policy."""
import json
from pathlib import Path
import time
import numpy as np
from wrist_selector_learning_v1.physical import make_plant,atomic_json
from wrist_three_joint_pilot.run import B0,PROBE_ACTION,ACTIONS,execute,seed
from .model import Observation


def sample(plant,damping,profile,noise_seed):
    start=time.perf_counter()
    try:
        r=execute(plant,damping,profile,noise_seed)
        return dict(values=r['slope']+r['rms_rad'],error=None,saturation_ticks=r['saturation_ticks'],wall_s=time.perf_counter()-start)
    except Exception as exc:return dict(values=None,error=type(exc).__name__+': '+str(exc),wall_s=time.perf_counter()-start)

def collect(root,plant,split,count,start,ph,full=False):
    folder=root/'case-cache'/split;folder.mkdir(parents=True,exist_ok=True);rows=[]
    for i in range(count):
        path=folder/f'{i:06d}.json';case=start+i
        if path.exists():
            r=json.loads(path.read_text())
            if r['protocol_hash']!=ph or r['seed']!=case or r['fault_mask']!=i%8:raise ValueError('Resume protocol mismatch')
        else:
            rng=np.random.default_rng(case);d=rng.uniform(.75,1.35,3)
            for j in range(3):
                if i%8&(1<<j):d[j]=rng.uniform(3.25,5.5)
            base=sample(plant,d,B0,seed(case,'baseline',0))
            probe=[sample(plant,d,PROBE_ACTION,seed(case,'probe',k)) for k in range(6)] if not base['error'] else [dict(values=None,error=base['error']) for _ in range(6)]
            r=dict(seed=case,fault_mask=i%8,damping=d.tolist(),protocol_hash=ph,
                   baseline_error=base['error'],probe=probe,rechecks=[])
            atomic_json(path,r)
        if full:
            for j in range(len(r['rechecks']),25):
                records=[sample(plant,r['damping'],ACTIONS[j],seed(case,j,k)) for k in range(6)] if not r['baseline_error'] else [dict(values=None,error=r['baseline_error']) for _ in range(6)]
                r['rechecks'].append(records);atomic_json(path,r)
        rows.append(r)
        if (i+1)%8==0:print(f"{split} {'full' if full else 'probe'}: {i+1}/{count}",flush=True)
    out=root/(split+('-full' if full else '-probe')+'.json')
    # Probe-only snapshot remains unchanged when rechecks are subsequently collected.
    snapshot=rows if full else [{**r,'rechecks':[]} for r in rows]
    content=json.dumps(snapshot,allow_nan=False)
    if out.exists() and out.read_text()!=content:raise ValueError('Completed snapshot changed')
    if not out.exists():out.write_text(content)
    return snapshot

class Acquisition:
    def __init__(self,row):
        self._row=row;self.counts=[0]*26
    def probe(self):
        r=self._row['probe'][0]
        if self._row['baseline_error'] or r['error']:raise RuntimeError('Baseline/probe failed')
        return Observation(0,tuple(r['values']))
    def __call__(self,action):
        if not 1<=action<=25 or self.counts[action]>=6:raise RuntimeError('Illegal/over-budget cached acquisition')
        k=self.counts[action];self.counts[action]+=1
        r=self._row['rechecks'][action-1][k]
        if r['error']:raise RuntimeError(r['error'])
        return Observation(action,tuple(r['values']))

def validation_histories(rows,full):
    rng=np.random.default_rng(86429);result=[]
    for row in rows:
        source=Acquisition(row)
        try:
            history=[source.probe()]
            if full:
                for _ in range(int(rng.integers(0,7))):history.append(source(int(rng.integers(1,26))))
        except RuntimeError:history=None
        result.append((history,row['fault_mask']))
    return result

def fit_probe_thresholds(rows):
    thresholds=[]
    for j in range(3):
        if any(r['baseline_error'] or r['probe'][0]['error'] for r in rows):raise ValueError('Training failures cannot be discarded')
        xs=sorted(set(r['probe'][0]['values'][j] for r in rows))
        candidates=[xs[0]-1.,*[(a+b)/2 for a,b in zip(xs,xs[1:])],xs[-1]+1.]
        thresholds.append(min(candidates,key=lambda t:sum((r['probe'][0]['values'][j]>t)!=bool(r['fault_mask']&(1<<j)) for r in rows)))
    return thresholds
