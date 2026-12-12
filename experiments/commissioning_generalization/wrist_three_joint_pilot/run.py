"""Source qualification followed by paired exploratory three-joint evaluation."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import platform
import time
import numpy as np
import mujoco
from payload_change_v1 import physics
from .plant import Plant,Profile,BASELINE,PROBE,VERIFY,CAP

B0=Profile('rest_checkout',(0.,0.,0.),0.,BASELINE)
PROBE_ACTION=Profile('probe_all',tuple([.14/np.sqrt(3)]*3),.5,PROBE)
# Norm-limited simultaneous profiles plus sequential profiles; equal duration.
ACTIONS=[]
for n in (1,2,3):
    for subset in itertools.combinations(range(3),n):
        amp=tuple(.205/np.sqrt(n) if j in subset else 0. for j in range(3))
        ACTIONS.append(Profile('axes_'+''.join(str(j+5) for j in subset),amp,1.,VERIFY))
for a,b in itertools.permutations(range(3),2):
    for switch in (1.,2.,3.):
        first=tuple(.205 if j==a else 0. for j in range(3))
        second=tuple(.205 if j==b else 0. for j in range(3))
        ACTIONS.append(Profile(f'seq_{a+5}_{b+5}_{switch}',first,1.,VERIFY,second,switch))


def seed(case,action,repeat):
    return int.from_bytes(hashlib.sha256(f'three-joint/{case}/{action}/{repeat}'.encode()).digest()[:8],'big')


def save(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False))


def execute(plant,damping,profile,noise):
    r=plant.run(damping,profile,noise)
    if r['contact_ticks'] or abs(r['physical_seconds']-profile.duration)>1e-8:
        raise RuntimeError('Contact or duration mismatch')
    return {k:r[k] for k in ('rms_rad','slope','physical_seconds','contact_ticks','saturation_ticks')}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--asset-dir',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--cases',type=int,default=96)
    a=p.parse_args()
    if a.cases<1:raise ValueError('Positive case count required')
    a.out.mkdir(parents=True,exist_ok=False)
    physics.ASSET=a.asset_dir.resolve();physics._compiled.cache_clear()
    plant=Plant()
    protocol={'type':'exploratory pilot','joints':[5,6,7],'target':'same joint RMS >1.25 degrees in two independent resets',
        'cases':a.cases,'seed_start':5212000,'prior':[.12,.88/3,.88/3,.88/3],
        'base_range':[.75,1.35],'high_range':[3.25,5.5],'cap_s':CAP,
        'actions':[vars(x) for x in ACTIONS],'probe':vars(PROBE_ACTION),
        'source_sha256':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in Path(__file__).parent.glob('*.py')},
        'asset_sha256':{str(f.relative_to(a.asset_dir)):hashlib.sha256(f.read_bytes()).hexdigest() for f in a.asset_dir.rglob('*') if f.is_file()},
        'versions':{'python':platform.python_version(),'numpy':np.__version__,'mujoco':mujoco.__version__},
        'not_claimed':'exact optimum, calibrated confidence, or cross-system generalization'}
    save(a.out/'protocol.json',protocol)
    # Qualification uses separately specified source cases only; no evaluation labels.
    nominal=[execute(plant,[1.,1.,1.],x,seed(5100000,i,0)) for i,x in enumerate(ACTIONS)]
    low=execute(plant,[1.,1.,1.],PROBE_ACTION,seed(5100001,0,0))
    baseline=np.asarray(low['slope']);scale=[];qualification=[]
    for axis in range(3):
        for high in (3.25,4.,5.5):
            damping=np.ones(3);damping[axis]=high
            probe=execute(plant,damping,PROBE_ACTION,seed(5100010+axis,int(high*100),0))
            verify=execute(plant,damping,ACTIONS[axis],seed(5100020+axis,int(high*100),0))
            qualification.append({'joint':axis+5,'damping':high,'probe':probe,'verify':verify})
            if high==4.:scale.append(probe['slope'][axis]-baseline[axis])
    q={'nominal_max_rms_deg':float(np.degrees(max(max(x['rms_rad']) for x in nominal))),
       'normalization_baseline':baseline.tolist(),'normalization_scale':scale,'high_cases':qualification}
    save(a.out/'qualification.json',q)
    if q['nominal_max_rms_deg']>=.15 or min(scale)<=0:
        raise RuntimeError('Qualification failed; stop before comparative evaluation')
    for axis in range(3):
        if max(x['verify']['rms_rad'][axis] for x in qualification if x['joint']==axis+5)<=np.radians(1.25):
            raise RuntimeError(f'Joint {axis+5} never crosses confirmation threshold; redesign requires new protocol')
    rows=[];start=time.perf_counter()
    with (a.out/'cases.jsonl').open('x') as stream:
        for case in range(5212000,5212000+a.cases):
            rng=np.random.default_rng(case);family=int(rng.choice(4,p=[.12,.88/3,.88/3,.88/3]))
            damping=rng.uniform(.75,1.35,3)
            if family:damping[family-1]=rng.uniform(3.25,5.5)
            row={'seed':case,'family':family,'damping':damping.tolist(),'failed':None}
            try:
                execute(plant,damping,B0,seed(case,'baseline',0))
                probe=execute(plant,damping,PROBE_ACTION,seed(case,'probe',0))
                scores=(np.asarray(probe['slope'])-baseline)/np.asarray(scale)
                # Selection is finalized before any verification bank exists.
                row.update(raw_choice=int(np.argmax(probe['slope'])),normalized_choice=int(np.argmax(scores)),probe=probe)
                runs=[[execute(plant,damping,act,seed(case,i,k)) for k in range(2)] for i,act in enumerate(ACTIONS)]
                masks=[[sum(1<<j for j,v in enumerate(r['rms_rad']) if v>np.radians(1.25)) for r in pair] for pair in runs]
                row.update(rechecks=runs,success=[bool(x&y) for x,y in masks],
                           mixed_pair_success=any(x[0]&y[1] for x in masks for y in masks))
            except Exception as exc:row['failed']=str(exc)
            rows.append(row);stream.write(json.dumps(row)+'\n');stream.flush()
            if len(rows)%16==0:print(f'{len(rows)}/{a.cases}',flush=True)
    success=np.asarray([r.get('success',[False]*len(ACTIONS)) for r in rows])
    raw=np.array([not r['failed'] and r['success'][r['raw_choice']] for r in rows])
    norm=np.array([not r['failed'] and r['success'][r['normalized_choice']] for r in rows])
    oracle=success.any(axis=1);fixed=int(np.argmax(success.sum(axis=0)))
    report={'cases':len(rows),'failed':sum(bool(r['failed']) for r in rows),'raw_rule_success':int(raw.sum()),
        'normalized_rule_success':int(norm.sum()),'best_fixed_success':int(success[:,fixed].sum()),
        'best_fixed_action':ACTIONS[fixed].name,'bank_oracle_success':int(oracle.sum()),
        'raw_missed_feasible':int((oracle&~raw).sum()),'normalized_missed_feasible':int((oracle&~norm).sum()),
        'mixed_bank_oracle_success':sum(r.get('mixed_pair_success',False) for r in rows),
        'by_family':{str(f):{'n':sum(r['family']==f for r in rows),'raw':sum(bool(raw[i]) for i,r in enumerate(rows) if r['family']==f),
                            'normalized':sum(bool(norm[i]) for i,r in enumerate(rows) if r['family']==f),
                            'oracle':sum(bool(oracle[i]) for i,r in enumerate(rows) if r['family']==f)} for f in range(4)},
        'policy_acquisition_s':CAP,'wall_s':time.perf_counter()-start,'candidate_count':len(ACTIONS),
        'scope':'exploratory finite candidate-bank comparison; fixed selected post hoc on this split, not deployment fit'}
    save(a.out/'summary.json',report);print(json.dumps(report,indent=2))

if __name__=='__main__':main()
