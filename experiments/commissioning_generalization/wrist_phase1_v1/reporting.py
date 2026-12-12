"""Exact injected-fault-set metrics, including healthy and unresolved cases."""
import numpy as np
from .model import BITS

def score(rows):
    n=len(rows);correct=sum(r['states']==BITS[r['truth']].tolist() for r in rows)
    resolved=sum(all(x>=0 for x in r['states']) for r in rows)
    joints=[]
    for j in range(3):
        tp=fp=fn=unknown=0
        for r in rows:
            truth=int(BITS[r['truth'],j]);pred=r['states'][j]
            tp+=pred==1 and truth==1;fp+=pred==1 and truth==0
            fn+=truth==1 and pred!=1;unknown+=pred<0
        joints.append(dict(joint=j+5,tp=tp,false_positives=fp,missed_including_unresolved=fn,unresolved=unknown,
                           precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None))
    return dict(n=n,correct=correct,accuracy=correct/n if n else None,complete_coverage=resolved/n if n else None,
                unresolved=n-resolved,failures=sum(r['status']=='failed' for r in rows),per_joint=joints,
                mean_acquisition_s=sum(r['acquisition_s'] for r in rows)/n if n else None,
                mean_planning_s=sum(r['planning_s'] for r in rows)/n if n else None,
                mean_diagnosis_s=sum(r['diagnosis_s'] for r in rows)/n if n else None,
                mean_end_to_end_s=sum(r['acquisition_s']+r['planning_s']+r['diagnosis_s'] for r in rows)/n if n else None)

def summarize(records):
    output=[];paired=[]
    for budget in (2,3,4,5,6):
        outcomes={}
        for method in ('plan_once','adaptive'):
            rows=sorted([r for r in records if r['budget']==budget and r['method']==method],key=lambda r:r['seed'])
            outcomes[method]=rows
            output.append(dict(method=method,budget=budget,**score(rows),
                by_fault_count={str(k):score([r for r in rows if r['truth'].bit_count()==k]) for k in range(4)}))
        a=outcomes['plan_once'];b=outcomes['adaptive']
        if [r['seed'] for r in a]!=[r['seed'] for r in b]:raise ValueError('Unpaired evaluation')
        difference=np.array([int(y['states']==BITS[y['truth']].tolist())-int(x['states']==BITS[x['truth']].tolist()) for x,y in zip(a,b)])
        rng=np.random.default_rng(91991)
        boot=difference[rng.integers(0,len(a),size=(2000,len(a)))].mean(axis=1)
        paired.append(dict(budget=budget,delta=float(difference.mean()),wins=int(np.sum(difference==1)),losses=int(np.sum(difference==-1)),
                           paired_bootstrap_95=np.quantile(boot,[.025,.975]).tolist(),
                           note='Case-paired resampling. A degenerate interval is not a guarantee of zero population difference.'))
    return dict(summaries=output,paired_differences=paired)

def plots(summary,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7,4.5))
    for method in ('plan_once','adaptive'):
        data=[r for r in summary['summaries'] if r['method']==method]
        x=[r['budget'] for r in data];y=np.array([r['accuracy'] for r in data]);n=np.array([r['n'] for r in data])
        z=1.96;center=(y+z*z/(2*n))/(1+z*z/n);half=z*np.sqrt(y*(1-y)/n+z*z/(4*n*n))/(1+z*z/n)
        ax.plot(x,y,'o-',label=method);ax.fill_between(x,center-half,center+half,alpha=.15)
    ax.set(xlabel='Extra rechecks',ylabel='Exact injected-fault-set accuracy',ylim=(0,1.03),xticks=[2,3,4,5,6]);ax.legend();fig.tight_layout()
    for ext in ('png','pdf'):fig.savefig(out/('accuracy_by_budget.'+ext),dpi=200)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4.5));data=summary['paired_differences']
    x=[r['budget'] for r in data];ax.plot(x,[r['delta'] for r in data],'o-')
    ax.fill_between(x,[r['paired_bootstrap_95'][0] for r in data],[r['paired_bootstrap_95'][1] for r in data],alpha=.2)
    ax.axhline(0,color='gray',linestyle='--');ax.set(xlabel='Extra rechecks',ylabel='Adaptive minus Plan-Once accuracy',xticks=x)
    fig.tight_layout()
    for ext in ('png','pdf'):fig.savefig(out/('paired_difference.'+ext),dpi=200)
    plt.close(fig)
