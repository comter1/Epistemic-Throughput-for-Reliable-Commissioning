"""Screening metrics only. Retrospective best actions never feed an online policy."""
import numpy as np
from wrist_phase1_v1.model import BITS
from wrist_phase1_v1.data import Acquisition
from wrist_phase1_v1.reporting import score


def record(row,d,seconds,status=None):
    return dict(seed=row['seed'],truth=row['fault_mask'],states=d['states'],
                forced_mask=int(np.argmax(d['posterior'])) if 'posterior' in d else (sum(1<<j for j,v in enumerate(d['states']) if v==1) if d.get('resolved') else None),
                resolved=d.get('resolved',False),status=status or ('resolved' if d['resolved'] else 'unresolved'),
                acquisition_s=seconds,planning_s=0.,diagnosis_s=0.)

def failed(row,seconds):return record(row,dict(states=[-1]*3,resolved=False),seconds,'failed')
def correct(r):return r['states']==BITS[r['truth']].tolist()

def screen(model,rows,thresholds,duration):
    records=[];simple=[]
    for r in rows:
        try:
            obs=Acquisition(r).probe();w=model.update(model.prior,obs)
            records.append(record(r,model.diagnose(w),2.+duration))
            states=[int(obs.values[j]>thresholds[j]) for j in range(3)]
            simple.append(record(r,dict(states=states,resolved=True),2.+duration))
        except RuntimeError:
            records.append(failed(r,2.+duration));simple.append(failed(r,2.+duration))
    a=score(records);b=score(simple)
    saturated=max(a['accuracy'],b['accuracy'])>=.98
    return dict(duration_s=duration,moving_s=duration-.5,initial_cost_s=2.+duration,
        diagnoser=a,threshold_baseline=b,saturated=saturated,
        eligible_followup=not saturated and a['failures']==0,
        reason='physical_failure_requires_review' if a['failures'] else 'saturated' if saturated else 'not_saturated',
        by_fault_count={str(k):score([r for r in records if r['truth'].bit_count()==k]) for k in range(4)},
        records=records,threshold_records=simple)

def validation_histories(rows):
    # One independent case contributes one history, spanning probe-only and probe+one.
    rng=np.random.default_rng(4118);result=[]
    for row in rows:
        source=Acquisition(row)
        try:
            history=[source.probe()]
            if rng.random()<.5:history.append(source(int(rng.integers(1,26))))
        except RuntimeError:history=None
        result.append((history,row['fault_mask']))
    return result

def all_action_results(model,rows,duration):
    before=[];after=[[] for _ in range(25)]
    for row in rows:
        try:
            source=Acquisition(row);probe=source.probe();belief=model.update(model.prior,probe)
            before.append(record(row,model.diagnose(belief),2.+duration))
        except RuntimeError:
            before.append(failed(row,2.+duration))
            for records in after:records.append(failed(row,2.+duration))
            continue
        for action in range(1,26):
            try:
                # Separate counterfactual path: one chosen recheck, never 25 paid rechecks.
                obs=Acquisition(row)(action)
                w=model.update(belief,obs)
                after[action-1].append(record(row,model.diagnose(w),2.+duration+4.5))
            except RuntimeError:after[action-1].append(failed(row,2.+duration+4.5))
    return before,after

def choose_fixed_validation(model,rows,duration):
    _,after=all_action_results(model,rows,duration)
    return max(range(25),key=lambda j:sum(correct(r) for r in after[j]))

def followup_analysis(model,rows,duration,fixed_action,action_names):
    before,after=all_action_results(model,rows,duration)
    a=np.array([correct(r) for r in before]);outcomes=np.array([[correct(r) for r in recs] for recs in after],dtype=bool)
    chosen=outcomes[fixed_action];oracle=outcomes.any(axis=0)
    recovered=(~a)&oracle
    recovered_indices=np.flatnonzero(recovered)
    common=set(range(25))
    for i in recovered_indices:common.intersection_update(np.flatnonzero(outcomes[:,i]).tolist())
    best=int(np.argmax(outcomes.sum(axis=1)))
    diff=chosen.astype(int)-a.astype(int);rng=np.random.default_rng(99211)
    boot=diff[rng.integers(0,len(rows),(2000,len(rows)))].mean(axis=1)
    witnesses=[]
    for i in recovered_indices:
        witnesses.append(dict(seed=rows[int(i)]['seed'],successful_actions=[action_names[j] for j in np.flatnonzero(outcomes[:,i])]))
    return dict(duration_s=duration,probe=score(before),fixed_followup=score(after[fixed_action]),
        forced_probe_correct=sum(r['forced_mask']==r['truth'] for r in before),
        forced_fixed_followup_correct=sum(r['forced_mask']==r['truth'] for r in after[fixed_action]),
        forced_per_action_correct={action_names[j]:sum(r['forced_mask']==r['truth'] for r in records) for j,records in enumerate(after)},
        fixed_action_from_validation=action_names[fixed_action],wins=int(np.sum((~a)&chosen)),losses=int(np.sum(a&(~chosen))),
        delta_accuracy=float(diff.mean()),paired_bootstrap_95=np.quantile(boot,[.025,.975]).tolist(),
        hindsight_best_fixed_action=action_names[best],hindsight_best_fixed_correct=int(outcomes[best].sum()),
        hindsight_per_case_correct=int(oracle.sum()),recoverable_probe_errors=int(recovered.sum()),
        common_recovery_actions=[action_names[j] for j in sorted(common)] if len(recovered_indices) else [],
        common_recovery_actions_applicable=bool(len(recovered_indices)),
        per_case_advantage_over_best_fixed=int(oracle.sum()-outcomes[best].sum()),
        per_action={action_names[j]:score(records) for j,records in enumerate(after)},
        evidence_witnesses=witnesses,before_records=before,after_records=after,
        note='Same frozen final diagnoser before/after. Per-case and hindsight references use private outcomes only for scoring; they are not deployable policies or evidence of adaptivity superiority.')

def plot_screen(results,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7,4.5));x=[r['duration_s'] for r in results]
    for field,label in [('diagnoser','Calibrated diagnoser'),('threshold_baseline','Probe threshold baseline')]:
        y=np.array([r[field]['accuracy'] for r in results]);n=np.array([r[field]['n'] for r in results]);z=1.96
        center=(y+z*z/(2*n))/(1+z*z/n);half=z*np.sqrt(y*(1-y)/n+z*z/(4*n*n))/(1+z*z/n)
        ax.plot(x,y,'o-',label=label);ax.fill_between(x,center-half,center+half,alpha=.12)
    ax.axhline(.98,ls='--',color='gray',label='Screening threshold 98%')
    ax.set(xlabel='Probe duration including 0.5 s settling (s)',ylabel='Exact injected-fault-set accuracy',ylim=(0,1.03),xticks=x)
    ax.legend(fontsize=8);fig.tight_layout()
    for ext in ('png','pdf'):fig.savefig(out/('probe_duration_accuracy.'+ext),dpi=200)
    plt.close(fig)
