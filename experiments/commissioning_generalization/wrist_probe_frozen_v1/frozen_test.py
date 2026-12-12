"""Frozen single-probe evaluation on fresh physical cases. No fitting or tuning."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import platform
import importlib.metadata
import time


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',type=Path,required=True,help='commissioning_generalization directory')
    p.add_argument('--asset-dir',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True,help='New external output directory')
    a=p.parse_args()
    here=Path(__file__).resolve().parent
    protocol=json.loads((here/'frozen_protocol.json').read_text())
    if sha(__file__)!=protocol['script_sha256']:
        raise ValueError('Frozen evaluation script changed')
    model_path=here/'audit/model.json'
    if sha(model_path)!=protocol['model_sha256']:
        raise ValueError('Frozen thresholds changed')
    model=json.loads(model_path.read_text())
    for name,value in protocol['source_sha256'].items():
        if sha(a.project/name)!=value:
            raise ValueError('Inherited experiment code changed: '+name)
    assets={str(f.relative_to(a.asset_dir)):sha(f) for f in sorted(a.asset_dir.rglob('*')) if f.is_file()}
    if assets!=protocol['asset_sha256']:
        raise ValueError('Panda asset differs from frozen pinned asset')
    if a.out.exists():
        raise FileExistsError('Use a new directory; never overwrite frozen test results')
    sys.path[:0]=[str(a.project.resolve()),str((a.project/'src').resolve())]
    from wrist_diagnosis_v1.physical import Collector,draw_case,reset_seed
    import numpy as np
    a.out.mkdir(parents=True)
    (a.out/'raw').mkdir()
    manifest={'protocol':protocol,'protocol_sha256':sha(here/'frozen_protocol.json'),
              'model':model,'versions':{'python':platform.python_version(),**{k:importlib.metadata.version(k) for k in ('numpy','mujoco','networkx')}},
              'note':'Sealed before first physical test. Different environment versions are disclosed.'}
    (a.out/'sealed_run.json').write_text(json.dumps(manifest,indent=2))
    plant=Collector(a.asset_dir)
    results=[]
    started=time.perf_counter()
    with (a.out/'cases.jsonl').open('x') as out:
        for seed in range(protocol['seed_start'],protocol['seed_start']+protocol['cases']):
            label,damping=draw_case(seed)
            row={'seed':seed,'truth':label,'damping':damping.tolist(),'prediction':None,
                 'status':'failed','reserved_acquisition_s':4.5}
            try:
                base=plant.plant.run(damping,plant.baseline,reset_seed(seed,'baseline',0))
                probe=plant.plant.run(damping,plant.profiles['probe'],reset_seed(seed,'probe',0))
                np.savez_compressed(a.out/'raw'/f'{seed}.npz',baseline=base['trace'],probe=probe['trace'])
                row['physical_s']=base['physical_seconds']+probe['physical_seconds']
                if abs(row['physical_s']-4.5)>1e-8:
                    raise ValueError('Physical duration changed')
                if base['contact_ticks'] or probe['contact_ticks']:
                    row['status']='unsafe'
                else:
                    values=probe['slope']
                    # Classification sees the acquired slope only, never label/damping.
                    row['prediction']=int(values[0]>model['axes'][0]['threshold'])+2*int(values[1]>model['axes'][1]['threshold'])
                    row['slope']=values
                    row['status']='classified'
            except Exception as exc:
                row['error']=f'{type(exc).__name__}: {exc}'
            row['correct']=row['prediction']==label
            out.write(json.dumps(row,allow_nan=False)+'\n');out.flush()
            results.append(row)
            if len(results)%20==0:print(f'{len(results)}/{protocol["cases"]} cases',flush=True)
    matrix=[[0]*5 for _ in range(4)]
    for row in results:matrix[row['truth']][4 if row['prediction'] is None else row['prediction']]+=1
    n=len(results); correct=sum(r['correct'] for r in results)
    from wrist_diagnosis_v1.evaluation import wilson
    summary={'n':n,'correct':correct,'accuracy':correct/n,'accuracy_wilson95':wilson(correct,n),
             'errors':sum(r['prediction'] is not None and not r['correct'] for r in results),
             'failed_or_unsafe':sum(r['prediction'] is None for r in results),
             'confusion_rows_truth_columns_prediction_plus_failure':matrix,
             'acquisition_s_each':4.5,'total_reserved_acquisition_s':4.5*n,
             'wall_s':time.perf_counter()-started,'posterior_confidence_claim':False,
             'cases_sha256':sha(a.out/'cases.jsonl'),
             'scope':'Fresh physical cases under the unchanged wrist damping distribution; no calibrated per-case confidence.'}
    (a.out/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
