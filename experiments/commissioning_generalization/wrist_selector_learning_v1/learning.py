"""Train only on source cases. Freeze before any new test collection."""
import json
from pathlib import Path
import time
import numpy as np
import joblib
from sklearn.tree import DecisionTreeRegressor,export_text
from sklearn.ensemble import RandomForestRegressor,HistGradientBoostingRegressor
from wrist_find_all_v1.core import read_bank_row,targets
from .selection import Selector,Probe

METHODS=('fixed_train','raw','normalized','joint_rule','decision_tree','random_forest','gradient_boosting')

def label_vector(masks,pairs):
    target=targets(masks)
    return np.array([float(bool(target) and masks[i][0]&masks[j][1]==target) for i,j in pairs],dtype=np.float32)

def public_probe(row):
    return Probe(tuple(row['probes']['1.0']['observation']['slope']))

def model_set(smoke=False):
    return dict(decision_tree=DecisionTreeRegressor(max_depth=3 if smoke else 8,min_samples_leaf=4 if smoke else 32,random_state=42),
        random_forest=RandomForestRegressor(n_estimators=8 if smoke else 64,max_depth=4 if smoke else 12,
            min_samples_leaf=4 if smoke else 32,max_features=1.,bootstrap=True,n_jobs=1,random_state=42),
        gradient_boosting=HistGradientBoostingRegressor(max_iter=10 if smoke else 100,
            max_leaf_nodes=15,min_samples_leaf=4 if smoke else 64,learning_rate=.1,early_stopping=False,random_state=42))

def fit_models(train,validation,profiles,q,out,smoke=False):
    selector=Selector(profiles,q['baseline'],q['scale'])
    x=[];y=[]
    for row in train:
        d=read_bank_row(row)
        if d is None:raise ValueError('Physical failures in training bank: stop, do not silently drop cases')
        x.append(selector.features(public_probe(row)))
        y.append(label_vector(d['masks'],selector.pairs))
    x=np.concatenate(x);ys=np.array(y);y=ys.reshape(-1)
    if not np.any(y):raise ValueError('No positive complete-confirmation training examples')
    # Global fixed pair is fitted on TRAIN ONLY, never hindsight test labels.
    selector.fixed_pair=selector.pairs[int(np.argmax(ys.sum(axis=0)))]
    fit_times={}
    for name,model in model_set(smoke).items():
        print('Fitting '+name,flush=True);start=time.perf_counter()
        model.fit(x,y);fit_times[name]=time.perf_counter()-start
        selector.models[name]=model
    # Only the hand rule threshold is selected on validation; model settings are predeclared.
    tuning=[]
    for ratio in (.35,.5,.65,.8):
        selector.ratio=ratio;correct=covered=0
        for row in validation:
            if row.get('failed') or row['probes']['1.0'].get('failed'):continue
            pair=selector.choose('joint_rule',public_probe(row))
            d=read_bank_row(row)
            if d is None:continue
            target=targets(d['masks']);found=d['masks'][pair[0]][0]&d['masks'][pair[1]][1]
            correct+=bool(target) and target==found;covered+=found.bit_count()
        tuning.append(dict(ratio=ratio,complete=correct,covered=covered))
    selector.ratio=max(tuning,key=lambda s:(s['complete'],s['covered']))['ratio']
    out.mkdir(exist_ok=True)
    joblib.dump(selector,out/'selector.joblib')
    (out/'decision_tree.txt').write_text(export_text(selector.models['decision_tree'],max_depth=8))
    (out/'fit.json').write_text(json.dumps(dict(fit_seconds=fit_times,hand_rule_validation=tuning,
        selected_ratio=selector.ratio,fixed_pair=selector.fixed_pair,
        model_parameters={k:v.get_params() for k,v in selector.models.items()},
        n_training_cases=len(train),n_training_action_rows=len(y),
        note='625 correlated action rows per case; independent sample size is case count, not action rows.'),indent=2))
    return selector

def evaluate(selector,rows):
    records=[]
    for row in rows:
        # All online decisions are computed from the public probe BEFORE scoring bank outcomes.
        choices={};timings={}
        probe_failed=row['probes']['1.0'].get('failed')
        if not probe_failed:
            probe=public_probe(row)
            for method in METHODS:
                start=time.perf_counter();choices[method]=selector.choose(method,probe)
                timings[method]=time.perf_counter()-start
        data=read_bank_row(row)
        for method in METHODS:
            if data is None:
                records.append(dict(seed=row['seed'],fault_mask=row['fault_mask'],method=method,target=None,
                                    confirmed=0,complete=False,failed=True,pair=None,planning_s=timings.get(method),acquisition_s=None))
                continue
            pair=choices[method];target=targets(data['masks']);found=data['masks'][pair[0]][0]&data['masks'][pair[1]][1]
            records.append(dict(seed=row['seed'],fault_mask=row['fault_mask'],method=method,target=target,
                confirmed=found,complete=bool(target) and target==found,failed=False,pair=list(pair),
                planning_s=timings[method],acquisition_s=13.5))
    return records

def summarize(records):
    def stats(part):
        n=len(part);positive=[r for r in part if r['target'] not in (0,None)]
        full=sum(r['complete'] for r in part);den=sum(r['target'].bit_count() for r in positive)
        timed=[r for r in part if r['planning_s'] is not None]
        return dict(n=n,complete=full,complete_over_all=full/n if n else None,
            nonempty=len(positive),complete_given_nonempty=full/len(positive) if positive else None,
            empty=sum(r['target']==0 for r in part),failed=sum(r['failed'] for r in part),
            any_count=sum(bool(r['confirmed']) for r in part),
            joint_coverage=sum(r['confirmed'].bit_count() for r in positive)/den if den else None,
            mean_planning_s=sum(r['planning_s'] for r in timed)/len(timed) if timed else None,
            mean_acquisition_s=13.5 if any(not r['failed'] for r in part) else None,
            timing_available_cases=sum(not r['failed'] for r in part))
    out=[]
    raw={r['seed']:r for r in records if r['method']=='raw'}
    for method in METHODS:
        part=[r for r in records if r['method']==method];s=stats(part)
        s.update(method=method,wins_vs_raw=sum(r['complete'] and not raw[r['seed']]['complete'] for r in part),
                 losses_vs_raw=sum(not r['complete'] and raw[r['seed']]['complete'] for r in part),
                 by_fault_mask={str(m):stats([r for r in part if r['fault_mask']==m]) for m in range(8)},
                 by_target_size={str(k):stats([r for r in part if r['target'] is not None and r['target'].bit_count()==k]) for k in range(4)})
        out.append(s)
    return out
