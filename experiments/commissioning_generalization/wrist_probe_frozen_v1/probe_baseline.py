"""Training-only threshold baseline; no calibrated confidence or adaptive planning.
Usage: python probe_baseline.py --train train-bank.json --validation validation-bank.json --out NEW_DIR
"""
import argparse
import hashlib
import json
from pathlib import Path


def load(path):
    return json.loads(Path(path).read_text())


def high(label, axis):
    return label in ((1, 3) if axis == 0 else (2, 3))


def fit(bank):
    if bank['split'] != 'train' or any(r['split'] != 'train' for r in bank['rows']):
        raise ValueError('Fitting requires training split only')
    if any(r['failed'] or not r['baseline_safe'] for r in bank['rows']):
        raise ValueError('Training failures require investigation')
    bounds = []
    for axis in (0, 1):
        groups = []
        for state in (False, True):
            v = [o['values'][axis] for r in bank['rows'] if high(r['label'],axis)==state
                 for o in r['observations']['probe'] if o['safe']]
            if not v:
                raise ValueError('Missing training class')
            groups.append([min(v),max(v)])
        if groups[0][1] >= groups[1][0]:
            raise ValueError('Training ranges overlap; this simple baseline is not applicable')
        bounds.append({'normal_range':groups[0],'high_range':groups[1],
                       'threshold':(groups[0][1]+groups[1][0])/2})
    return {'axes':bounds,'class_order':['normal','joint5_high','joint7_high','both_high'],
            'confidence':None,'note':'Deterministic separation baseline, not a 0.95 posterior stop rule.'}


def evaluate(model, bank):
    if bank['split'] != 'validation':
        raise ValueError('This development audit uses validation only')
    confusion = [[0]*5 for _ in range(4)]
    records=[]
    for row in bank['rows']:
        o=row['observations']['probe'][0] if row['observations']['probe'] else None
        pred=None
        if not row['failed'] and row['baseline_safe'] and o and o['safe']:
            pred=int(o['values'][0]>model['axes'][0]['threshold'])+2*int(o['values'][1]>model['axes'][1]['threshold'])
        confusion[row['label']][4 if pred is None else pred]+=1
        records.append({'seed':row['seed'],'truth':row['label'],'prediction':pred,
                        'correct':pred==row['label'],'first_probe':o})
    n=len(records); correct=sum(r['correct'] for r in records)
    return {'n':n,'correct':correct,'accuracy':correct/n,'confusion':confusion,
            'acquisition_s_per_completed_case':4.5,'confidence_claim':False,
            'evaluation_scope':'Previously inspected development validation; not a new held-out final test.',
            'records':records}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('train','validation','out'): p.add_argument('--'+arg,type=Path,required=True)
    a=p.parse_args();train=load(a.train); val=load(a.validation)
    if {r['seed'] for r in train['rows']} & {r['seed'] for r in val['rows']}:
        raise ValueError('Training/validation case overlap')
    model=fit(train)  # No validation data passed to fit.
    result=evaluate(model,val)
    a.out.mkdir(parents=True,exist_ok=False)
    for name,obj in [('model',model),('validation',result)]:
        (a.out/(name+'.json')).write_text(json.dumps(obj,ensure_ascii=False,indent=2))
    manifest={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in (a.train,a.validation,Path(__file__))}
    (a.out/'provenance.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='records'},ensure_ascii=False,indent=2))
    print('Training thresholds:',[x['threshold'] for x in model['axes']])

if __name__=='__main__':main()
