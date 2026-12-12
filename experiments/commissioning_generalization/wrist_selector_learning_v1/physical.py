"""Original three-joint physics with fresh split seeds and per-case resume."""
import json
from pathlib import Path
import time
import numpy as np
from wrist_three_joint_pilot.run import B0,PROBE_ACTION,ACTIONS,execute,seed
from wrist_multifault_pilot.plant import Plant
from wrist_multifault_pilot.run import clean
from payload_change_v1 import physics


def atomic_json(path,data):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,allow_nan=False));tmp.replace(path)

def make_plant(asset):
    physics.ASSET=Path(asset).resolve();physics._compiled.cache_clear()
    return Plant()

def qualify(plant):
    nominal=[execute(plant,[1.,1.,1.],x,seed(6100000,i,0)) for i,x in enumerate(ACTIONS)]
    low=execute(plant,[1.,1.,1.],PROBE_ACTION,seed(6100001,0,0));base=np.array(low['slope']);scale=[];checks=[]
    for axis in range(3):
        d=np.ones(3);d[axis]=4.
        prob=execute(plant,d,PROBE_ACTION,seed(6100010,axis,0))
        ver=execute(plant,d,ACTIONS[axis],seed(6100020,axis,0))
        scale.append(prob['slope'][axis]-base[axis]);checks.append(ver)
    q=dict(nominal_max_rms_deg=float(np.degrees(max(max(x['rms_rad']) for x in nominal))),baseline=base.tolist(),scale=scale,high_checks=checks)
    if q['nominal_max_rms_deg']>=.15 or min(scale)<=0 or any(checks[i]['rms_rad'][i]<=np.radians(1.25) for i in range(3)):
        raise RuntimeError('Original source qualification failed; do not continue')
    return q

def collect_case(plant,case,mask):
    rng=np.random.default_rng(case);damping=rng.uniform(.75,1.35,3)
    for axis in range(3):
        if mask&(1<<axis):damping[axis]=rng.uniform(3.25,5.5)
    row=dict(seed=case,fault_mask=mask,active_joints=[j+5 for j in range(3) if mask&(1<<j)],
        damping=damping.tolist(),failed=None,probes={'1.0':{'failed':'baseline not completed'}})
    start=time.perf_counter()
    try:
        execute(plant,damping,B0,seed(case,'baseline',0))
        obs=clean(plant.run(damping,PROBE_ACTION,seed(case,'probe',0),noise_scale=1.),2.5)
        row['probes']['1.0']=dict(failed=None,observation=obs)
        pairs=[[execute(plant,damping,action,seed(case,i,k)) for k in range(2)] for i,action in enumerate(ACTIONS)]
        masks=[[sum(1<<j for j,v in enumerate(r['rms_rad']) if v>np.radians(1.25)) for r in pair] for pair in pairs]
        row.update(rechecks=pairs,masks=masks,success=[bool(x&y) for x,y in masks])
    except Exception as exc:
        row['failed']=type(exc).__name__+': '+str(exc)
    row['bank_wall_s']=time.perf_counter()-start
    return row

def collect(plant,root,split,count,start,protocol_hash):
    folder=root/'case-cache'/split;folder.mkdir(parents=True,exist_ok=True)
    rows=[]
    for i in range(count):
        path=folder/f'{i:06d}.json'
        if path.exists():
            row=json.loads(path.read_text())
            if row['protocol_sha256']!=protocol_hash or row['seed']!=start+i or row['fault_mask']!=i%8 or row['split']!=split:
                raise ValueError('Resume cache does not match frozen protocol')
        else:
            row=collect_case(plant,start+i,i%8)
            row.update(split=split,protocol_sha256=protocol_hash);atomic_json(path,row)
        rows.append(row)
        if (i+1)%16==0:print(f'{split}: {i+1}/{count}',flush=True)
    path=root/(split+'.jsonl')
    content=''.join(json.dumps(r,allow_nan=False)+'\n' for r in rows)
    if path.exists() and path.read_text()!=content:raise ValueError('Completed bank differs from resume cache')
    if not path.exists():
        tmp=path.with_suffix('.jsonl.tmp');tmp.write_text(content);tmp.replace(path)
    return rows
