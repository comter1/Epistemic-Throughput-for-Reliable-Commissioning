"""Unknown per-case dry friction; original damping and trajectories unchanged."""
import json
import numpy as np
from wrist_phase1_v1.data import sample,make_plant,atomic_json,B0,PROBE_ACTION,ACTIONS,seed

RANGES={'f0':0.,'f025':.25,'f05':.5,'f1':1.}
from wrist_multifault_pilot.plant import AXES
BANDS=tuple(RANGES)
def key(band):
    if band not in RANGES:raise ValueError('Unregistered friction band')
    return band

def damping_for(case,mask,band):
    rng=np.random.default_rng(case);d=rng.uniform(.75,1.35,3)
    for j in range(3):
        if mask&(1<<j):d[j]=rng.uniform(3.25,5.5)
    return d.tolist()

def friction_for(case,band):
    # Separate nuisance stream, independent of labels; matched quantiles across bands.
    return (np.random.default_rng(seed(case,'dry-friction',0)).uniform(0.,1.,3)*RANGES[band]).tolist()

def set_friction(plant,values):
    values=np.asarray(values,dtype=float)
    if values.shape!=(3,) or not np.isfinite(values).all() or np.any(values<0):
        raise ValueError('Invalid joint dry-friction torque')
    # Set before each execution creates fresh MjData. Never change nominal controller.
    plant.model.dof_frictionloss[AXES]=values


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
                friction=friction_for(case,band)
                set_friction(plant,friction)
                base=sample(plant,d,B0,seed(case,'friction-'+band+'-baseline',0))
                probes=[sample(plant,d,PROBE_ACTION,seed(case,'friction-'+band+'-probe',k)) for k in range(6)] if not base['error'] else [dict(values=None,error=base['error']) for _ in range(6)]
                r['conditions'][band]=dict(damping=d,friction_nm=friction,baseline_error=base['error'],probe=probes,rechecks=[])
                atomic_json(path,r)
            if band in selected:
                c=r['conditions'][band]
                set_friction(plant,c['friction_nm'])
                for j in range(len(c['rechecks']),25):
                    c['rechecks'].append([sample(plant,c['damping'],ACTIONS[j],seed(case,'friction-'+band+'-'+str(j),k)) for k in range(6)] if not c['baseline_error'] else [dict(values=None,error=c['baseline_error']) for _ in range(6)])
                    atomic_json(path,r)
        rows.append(r)
        if (i+1)%8==0:print(f"{split} {'followup-bank' if full else 'four-frictions'}: {i+1}/{count}",flush=True)
    snapshot=rows if full else [{**r,'conditions':{b:{**c,'rechecks':[]} for b,c in r['conditions'].items()}} for r in rows]
    path=root/(split+('-full' if full else '-probes')+'.json');content=json.dumps(snapshot,allow_nan=False)
    if path.exists() and path.read_text()!=content:raise ValueError('Completed snapshot changed')
    if not path.exists():path.write_text(content)
    return snapshot

def project(rows,band):
    return [{**{k:v for k,v in r.items() if k!='conditions'},**r['conditions'][band]} for r in rows]
