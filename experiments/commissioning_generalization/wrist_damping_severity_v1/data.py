"""Severity-only physical screen; unchanged 2.5-second coarse excitation."""
import json
import numpy as np
from wrist_phase1_v1.data import sample,make_plant,atomic_json,B0,PROBE_ACTION,ACTIONS,seed

RANGES={'light1':(1.40,1.80),'light2':(1.80,2.40),'light3':(2.40,3.25),'reference':(3.25,5.50)}
BANDS=tuple(RANGES)
def key(band):
    if band not in RANGES:raise ValueError('Unregistered severity band')
    return band

def damping_for(case,mask,band):
    rng=np.random.default_rng(case);d=rng.uniform(.75,1.35,3)
    for j in range(3):
        if mask&(1<<j):d[j]=rng.uniform(*RANGES[band])
    return d.tolist()

def collect(root,plant,split,count,start,ph,full=False):
    # full is False or the frozen list of bands requiring additional evidence.
    selected=set(full) if full else set()
    if not selected.issubset(BANDS):raise ValueError('Invalid followup bands')
    folder=root/'case-cache'/split;folder.mkdir(parents=True,exist_ok=True);rows=[]
    for i in range(count):
        path=folder/f'{i:06d}.json';case=start+i
        if path.exists():
            r=json.loads(path.read_text())
            if r['protocol_hash']!=ph or r['seed']!=case or r['fault_mask']!=i%8:raise ValueError('Resume mismatch')
        else:r=dict(seed=case,fault_mask=i%8,protocol_hash=ph,conditions={})
        for band in BANDS:
            if band not in r['conditions']:
                d=damping_for(case,i%8,band)
                base=sample(plant,d,B0,seed(case,'severity-'+band+'-baseline',0))
                probes=[sample(plant,d,PROBE_ACTION,seed(case,'severity-'+band+'-probe',k)) for k in range(6)] if not base['error'] else [dict(values=None,error=base['error']) for _ in range(6)]
                r['conditions'][band]=dict(damping=d,baseline_error=base['error'],probe=probes,rechecks=[])
                atomic_json(path,r)
            if band in selected:
                c=r['conditions'][band]
                for j in range(len(c['rechecks']),25):
                    c['rechecks'].append([sample(plant,c['damping'],ACTIONS[j],seed(case,'severity-'+band+'-'+str(j),k)) for k in range(6)] if not c['baseline_error'] else [dict(values=None,error=c['baseline_error']) for _ in range(6)])
                    atomic_json(path,r)
        rows.append(r)
        if (i+1)%8==0:print(f"{split} {'followup-bank' if full else 'four-severities'}: {i+1}/{count}",flush=True)
    snapshot=rows if full else [{**r,'conditions':{b:{**c,'rechecks':[]} for b,c in r['conditions'].items()}} for r in rows]
    path=root/(split+('-full' if full else '-probes')+'.json');content=json.dumps(snapshot,allow_nan=False)
    if path.exists() and path.read_text()!=content:raise ValueError('Completed snapshot changed')
    if not path.exists():path.write_text(content)
    return snapshot

def project(rows,band):
    return [{**{k:v for k,v in r.items() if k!='conditions'},**r['conditions'][band]} for r in rows]
