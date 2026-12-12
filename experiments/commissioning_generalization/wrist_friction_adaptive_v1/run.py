"""Fresh paired two-recheck comparison using sealed existing source banks."""
import argparse
import json
from pathlib import Path
import platform
import time
import numpy as np
import mujoco
import scipy
from wrist_phase1_v1.run import sha,save,seal,check
from wrist_phase1_v1.model import Model,fit,calibrate
from wrist_friction_screen_v1.data import make_plant,ACTIONS,PROBE_ACTION
from .data import import_source,calibration_histories,PhysicalCase
from .planning import Planner,execute
from .reporting import summarize,write_report


def failed(method,error):
    return dict(method=method,forced_mask=None,states=[-1]*3,resolved=False,status='failed',error=str(error),
        trace=[],changed_second=False,acquisition_s=4.5,planning_s=0.,diagnosis_s=0.)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-run',type=Path,required=True);p.add_argument('--asset-dir',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--smoke',action='store_true')
    a=p.parse_args();root=a.out.resolve();asset=a.asset_dir.resolve();source=a.source_run.resolve()
    code=Path(__file__).resolve().parent.parent
    rows,provenance=import_source(source)
    original=json.loads((source/'protocol.json').read_text())
    assets={str(f.relative_to(asset)):sha(f) for f in asset.rglob('*') if f.is_file() and '.git' not in f.parts}
    if assets!=original['asset_hashes']:raise ValueError('Use the same Panda asset files as the source run')
    if mujoco.__version__!=original['versions']['mujoco']:raise ValueError('Use the same MuJoCo version as the source run')
    folders=('wrist_friction_adaptive_v1','wrist_friction_screen_v1','wrist_probe_duration_v1','wrist_phase1_v1',
        'wrist_selector_learning_v1','wrist_three_joint_pilot','wrist_multifault_pilot','payload_change_v1','src/cgx')
    files=[f for name in folders for f in (code/name).rglob('*.py')]
    count=16 if a.smoke else 256;start=32112000 if a.smoke else 30112000;scenarios=8 if a.smoke else 32
    source_seeds={r['seed'] for split in rows.values() for r in split}
    if source_seeds & set(range(start,start+count)):raise ValueError('Test/source overlap')
    protocol=dict(version='friction-two-recheck-v1',smoke=a.smoke,test=dict(start=start,count=count),
        methods=['plan_once','adaptive'],target='Exact injected damping-fault set J5/J6/J7 including healthy',
        base_damping=[.75,1.35],high_damping=[3.25,5.5],friction_nm=[0.,1.],
        shared_initial_s=4.5,extra_rechecks=2,recheck_s=4.5,total_budget_s=13.5,
        actions=[vars(x) for x in ACTIONS],probe=vars(PROBE_ACTION),source_bank_hashes=provenance,
        model='Same source-case Gaussian model for both policies; re-fit only to existing training bank; temperature and threshold calibrated with predeclared two-recheck validation histories',
        primary_metric='Forced MAP exact fault-set accuracy; execution failures count incorrect',
        secondary_metrics=['confidence coverage/correct/wrong','paired wins/losses','second-action changes','planning CPU seconds'],
        planner=dict(scenarios=scenarios,candidates=625,objective='Expected maximum posterior class probability; negative entropy tie-break',
            initial='Both use identical Monte Carlo search over 25x25 ordered pairs with repeats permitted',
            adaptive='Same first action, then recompute best of 25 final actions using acquired first outcome',
            limitation='Approximate finite-source Monte Carlo optimization, not an exact optimal policy'),
        pairing='Same independent physical realization for a given test case/action/occurrence across policies; repeat occurrences have independent noise; nuisance fixed within case',
        physical_evaluation='On-demand physical acquisition, no exhaustive test bank needed; policy sees only acquired six statistics',
        confidence='Empirical validation calibration; may abstain on every case; not used by primary planning objective',
        asset_hashes=assets,source_hashes={str(f.relative_to(code)):sha(f) for f in files},
        versions=dict(python=platform.python_version(),numpy=np.__version__,mujoco=mujoco.__version__,scipy=scipy.__version__))
    root.mkdir(parents=True,exist_ok=True)
    if (root/'protocol.json').exists():
        if json.loads((root/'protocol.json').read_text())!=json.loads(json.dumps(protocol)):raise ValueError('Protocol/code/environment changed: use new output directory')
    else:
        if any(root.iterdir()):raise ValueError('New output directory must be empty')
        save(root/'protocol.json',protocol)
    if not (root/'model-seal.json').exists():
        if (root/'case-cache/test').exists():raise ValueError('Test cache exists before model freeze')
        save(root/'train-source.json',rows['train']);save(root/'validation-source.json',rows['validation'])
        model=fit(rows['train'],26);calibration=calibrate(model,calibration_histories(rows['validation']),a.smoke)
        model.save(root/'model.npz');save(root/'calibration.json',calibration)
        seal(root,'model-seal.json',['protocol.json','train-source.json','validation-source.json','model.npz','calibration.json'])
    check(root,'model-seal.json')
    if (root/'result-seal.json').exists():
        check(root,'result-seal.json');print('Completed run: '+str(root/'report.md'));return
    model=Model.load(root/'model.npz');planner=Planner(model,scenarios)
    plant=make_plant(asset);ph=sha(root/'protocol.json');mh=sha(root/'model-seal.json')
    evaldir=root/'evaluation-cache';evaldir.mkdir(exist_ok=True);pairs=[]
    for i in range(count):
        path=evaldir/f'{i:06d}.json';case=PhysicalCase(root,plant,i,start,ph)
        if path.exists():
            pair=json.loads(path.read_text())
            if pair['model_seal_hash']!=mh or pair['case_hash']!=case.digest():raise ValueError('Evaluation resume mismatch')
        else:
            pair=dict(seed=case.row['seed'],truth=case.row['fault_mask'],model_seal_hash=mh)
            try:
                probe=case.probe();belief=model.update(model.prior,probe)
                pair['probe_forced_mask']=int(np.argmax(model.probabilities(belief)))
                for method in ('plan_once','adaptive'):
                    pair[method]=execute(model,planner,probe,case.acquisition(),method)
                one=pair['plan_once'];adaptive=pair['adaptive']
                if one['committed']!=adaptive['committed']:raise AssertionError('Initial plans differ')
                if one['trace'] and adaptive['trace'] and one['trace'][0]!=adaptive['trace'][0]:raise AssertionError('First observations differ')
            except RuntimeError as exc:
                pair['probe_forced_mask']=None
                for method in ('plan_once','adaptive'):pair[method]=failed(method,exc)
            for method in ('plan_once','adaptive'):pair[method].update(seed=pair['seed'],truth=pair['truth'])
            pair['case_hash']=case.digest();save(path,pair)
        pairs.append(pair)
        if (i+1)%8==0:print(f'Paired evaluation: {i+1}/{count}',flush=True)
    check(root,'model-seal.json')
    summary=summarize(pairs);summary.update(smoke=a.smoke,protocol_hash=ph,model_seal_hash=mh)
    save(root/'results.json',pairs);save(root/'summary.json',summary);write_report(root,summary,a.smoke)
    seal(root,'result-seal.json',['model-seal.json','summary.json','results.json','report.md'])
    print('Completed '+str(root/'report.md'))

if __name__=='__main__':main()
