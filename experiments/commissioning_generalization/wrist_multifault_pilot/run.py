"""Eight predeclared high-damping combinations; nominal noise, same verification."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import time
import numpy as np
import mujoco
from payload_change_v1 import physics
from wrist_three_joint_pilot.run import B0,PROBE_ACTION,ACTIONS,seed,execute
from .plant import Plant


def save(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False))


def clean(result, duration):
    if result['contact_ticks'] or abs(result['physical_seconds']-duration)>1e-8:
        raise ValueError('Contact/duration violation')
    return {k:result[k] for k in ('rms_rad','slope','physical_seconds','contact_ticks','saturation_ticks')}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--asset-dir',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--cases',type=int,default=256)
    a=p.parse_args()
    a.levels=[1.]
    if a.cases<8 or a.cases>100000 or a.cases%8:
        raise ValueError('Case count must be a positive multiple of eight')
    a.out.mkdir(parents=True,exist_ok=False)
    physics.ASSET=a.asset_dir.resolve();physics._compiled.cache_clear();plant=Plant()
    root=Path(__file__).resolve().parent.parent
    sources=[*Path(__file__).parent.glob('*.py'),*(root/'wrist_three_joint_pilot').glob('*.py'),*(root/'payload_change_v1').glob('*.py'),*(root/'src/cgx').rglob('*.py')]
    protocol={'type':'balanced multi-joint high-damping combinations','seed_start':7212000,'cases':a.cases,'levels':a.levels,
        'sampling':'eight strata, equal counts; not original prior or deployment prevalence','mask_bits':{'1':5,'2':6,'4':7},'base_damping':[.75,1.35],'high_damping':[3.25,5.5],
        'noise':'Original nominal encoder noise throughout; no noise sweep in this experiment',
        'position_std_rad_base':1e-4,'velocity_std_rad_s_base':1e-3,'cap_s':13.5,'tolerance_deg':1.25,
        'probe':vars(PROBE_ACTION),'actions':[vars(x) for x in ACTIONS],
        'normalization':'Same nominal single-fault source calibration as prior noise pilot; no multi-fault evaluation fitting',
        'pairing':'All methods share cases; rechecks have independent reset seeds. No hidden-state access by selector.',
        'versions':{'python':platform.python_version(),'numpy':np.__version__,'mujoco':mujoco.__version__},
        'source_sha256':{str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest() for f in sources},
        'asset_sha256':{str(f.relative_to(a.asset_dir)):hashlib.sha256(f.read_bytes()).hexdigest() for f in a.asset_dir.rglob('*') if f.is_file()}}
    save(a.out/'protocol.json',protocol)
    # Separate source qualification; never tunes on evaluation outcomes.
    nominal=[execute(plant,[1.,1.,1.],x,seed(6100000,i,0)) for i,x in enumerate(ACTIONS)]
    low=execute(plant,[1.,1.,1.],PROBE_ACTION,seed(6100001,0,0));base=np.array(low['slope']);scale=[];high_checks=[]
    for axis in range(3):
        d=np.ones(3);d[axis]=4.
        prob=execute(plant,d,PROBE_ACTION,seed(6100010,axis,0))
        ver=execute(plant,d,ACTIONS[axis],seed(6100020,axis,0))
        scale.append(prob['slope'][axis]-base[axis]);high_checks.append(ver)
    q={'nominal_max_rms_deg':float(np.degrees(max(max(x['rms_rad']) for x in nominal))),
       'baseline':base.tolist(),'scale':scale,'high_checks':high_checks}
    save(a.out/'qualification.json',q)
    if q['nominal_max_rms_deg']>=.15 or min(scale)<=0 or any(high_checks[i]['rms_rad'][i]<=np.radians(1.25) for i in range(3)):
        raise RuntimeError('Qualification failed; do not continue')
    rows=[];start=time.perf_counter()
    with (a.out/'cases.jsonl').open('x') as out:
        for case in range(7212000,7212000+a.cases):
            rng=np.random.default_rng(case);family=(case-7212000)%8
            damping=rng.uniform(.75,1.35,3)
            for axis in range(3):
                if family & (1<<axis):damping[axis]=rng.uniform(3.25,5.5)
            row={'seed':case,'fault_mask':family,'active_joints':[j+5 for j in range(3) if family&(1<<j)],'damping':damping.tolist(),'failed':None,'probes':{}}
            try:
                execute(plant,damping,B0,seed(case,'baseline',0))
                for level in a.levels:
                    obs={'failed':None}
                    try:
                        result=clean(plant.run(damping,PROBE_ACTION,seed(case,'probe',0),noise_scale=level),2.5)
                        # Decisions made before constructing verification bank; no labels used.
                        obs.update(observation=result,raw_choice=int(np.argmax(result['slope'])),normalized_choice=int(np.argmax((np.array(result['slope'])-base)/scale)))
                    except Exception as exc:obs['failed']=str(exc)
                    row['probes'][str(level)]=obs
                pairs=[[execute(plant,damping,act,seed(case,i,k)) for k in range(2)] for i,act in enumerate(ACTIONS)]
                masks=[[sum(1<<j for j,v in enumerate(r['rms_rad']) if v>np.radians(1.25)) for r in pair] for pair in pairs]
                row.update(rechecks=pairs,masks=masks,success=[bool(x&y) for x,y in masks])
            except Exception as exc:row['failed']=str(exc)
            rows.append(row);out.write(json.dumps(row,allow_nan=False)+'\n');out.flush()
            if len(rows)%16==0:print(f'{len(rows)}/{a.cases}',flush=True)
    summaries=[]
    # One global fixed comparator and stronger stratum-wise post-hoc references.
    for mask in [None,*range(8)]:
        part=rows if mask is None else [r for r in rows if r['fault_mask']==mask]
        available=raw=norm=fail=mixed_available=0
        counts=np.zeros((len(ACTIONS),len(ACTIONS)),dtype=int)
        missed_raw=[];missed_norm=[]
        for row in part:
            probe=row['probes'].get('1.0',{'failed':'missing'})
            if row['failed'] or probe['failed']:fail+=1;continue
            masks=row['masks'];success=row['success'];feasible=any(success)
            available+=feasible
            raw_ok=success[probe['raw_choice']];norm_ok=success[probe['normalized_choice']]
            raw+=raw_ok;norm+=norm_ok
            if feasible and not raw_ok:missed_raw.append(row['seed'])
            if feasible and not norm_ok:missed_norm.append(row['seed'])
            mixed_available+=any(x[0]&y[1] for x in masks for y in masks)
            for i in range(len(ACTIONS)):
                for j in range(len(ACTIONS)):counts[i,j]+=bool(masks[i][0]&masks[j][1])
        i,j=np.unravel_index(counts.argmax(),counts.shape)
        summaries.append({'group':'balanced_all' if mask is None else str(mask),
            'active_joints':None if mask is None else [j+5 for j in range(3) if mask&(1<<j)],
            'n':len(part),'failures':fail,'raw_success':int(raw),'normalized_success':int(norm),
            'best_fixed_pair_success':int(counts[i,j]),'best_fixed_pair':[ACTIONS[i].name,ACTIONS[j].name],
            'same_profile_bank_reference':int(available),'mixed_profile_bank_reference':int(mixed_available),
            'raw_missed_feasible':len(missed_raw),'normalized_missed_feasible':len(missed_norm),
            'raw_missed_seeds':missed_raw,'normalized_missed_seeds':missed_norm,'policy_cap_s':13.5})
    report={'summaries':summaries,'wall_s':time.perf_counter()-start,
            'note':'Eight balanced strata, not original deployment prior. Per-stratum fixed optima are privileged references, not one deployable fixed plan. Same shared probe and budget. Success requires ANY one joint twice over threshold, NOT finding every faulty joint. Failed cases retained.'}
    save(a.out/'summary.json',report)
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
