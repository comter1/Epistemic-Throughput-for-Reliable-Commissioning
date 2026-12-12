"""Actual shortened executions, never cropped full-duration records."""
from dataclasses import replace
import json
import numpy as np
from wrist_phase1_v1.data import sample,make_plant,atomic_json,B0,PROBE_ACTION,ACTIONS,seed

DURATIONS=(.75,1.,1.5,2.5)
def key(duration):return format(duration,'.2f')
def probe_profile(duration):
    if duration not in DURATIONS:raise ValueError('Unregistered probe duration')
    return replace(PROBE_ACTION,duration=duration)

def collect(root,plant,split,count,start,ph,full=False):
    folder=root/'case-cache'/split;folder.mkdir(parents=True,exist_ok=True);rows=[]
    for i in range(count):
        path=folder/f'{i:06d}.json';case=start+i
        if path.exists():
            r=json.loads(path.read_text())
            if r['protocol_hash']!=ph or r['seed']!=case or r['fault_mask']!=i%8:raise ValueError('Resume mismatch')
        else:
            rng=np.random.default_rng(case);d=rng.uniform(.75,1.35,3)
            for j in range(3):
                if (i%8)&(1<<j):d[j]=rng.uniform(3.25,5.5)
            base=sample(plant,d,B0,seed(case,'baseline',0))
            r=dict(seed=case,fault_mask=i%8,damping=d.tolist(),protocol_hash=ph,
                   baseline_error=base['error'],probes={},rechecks=[])
            atomic_json(path,r)
        for duration in DURATIONS:
            name=key(duration)
            if name not in r['probes']:
                profile=probe_profile(duration)
                r['probes'][name]=[sample(plant,r['damping'],profile,seed(case,'short-probe-'+name,k)) for k in range(6)] if not r['baseline_error'] else [dict(values=None,error=r['baseline_error']) for _ in range(6)]
                atomic_json(path,r)
        if full:
            for j in range(len(r['rechecks']),25):
                r['rechecks'].append([sample(plant,r['damping'],ACTIONS[j],seed(case,j,k)) for k in range(6)] if not r['baseline_error'] else [dict(values=None,error=r['baseline_error']) for _ in range(6)])
                atomic_json(path,r)
        rows.append(r)
        if (i+1)%8==0:print(f"{split} {'followup-bank' if full else 'four-probes'}: {i+1}/{count}",flush=True)
    snapshot=rows if full else [{**r,'rechecks':[]} for r in rows]
    path=root/(split+('-full' if full else '-probes')+'.json');content=json.dumps(snapshot,allow_nan=False)
    if path.exists() and path.read_text()!=content:raise ValueError('Completed snapshot changed')
    if not path.exists():path.write_text(content)
    return snapshot

def project(rows,duration):
    return [{**{k:v for k,v in r.items() if k!='probes'},'probe':r['probes'][key(duration)]} for r in rows]
