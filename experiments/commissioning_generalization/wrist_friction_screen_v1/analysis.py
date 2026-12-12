"""Reuse unchanged diagnosis metrics; the new nuisance is unknown dry friction."""
from wrist_probe_duration_v1 import analysis as base
from .data import RANGES
validation_histories=base.validation_histories

def screen(model,rows,thresholds,band,forest):
    result=base.screen(model,rows,thresholds,2.5)
    from wrist_phase1_v1.model import BITS
    from wrist_phase1_v1.data import Acquisition
    records=[]
    for row in rows:
        try:
            obs=Acquisition(row).probe()
            mask=int(forest.predict([obs.values])[0])
            records.append(base.record(row,dict(states=BITS[mask].tolist(),resolved=True),4.5))
        except RuntimeError:records.append(base.failed(row,4.5))
    result['forest_baseline']=base.score(records)
    result['forest_records']=records
    result['forced_probe_correct']=sum(r['forced_mask']==r['truth'] for r in result['records'])
    result['saturated']=max(result['diagnoser']['accuracy'],result['threshold_baseline']['accuracy'],
        result['forest_baseline']['accuracy'],result['forced_probe_correct']/len(rows))>=.98
    result['eligible_followup']=not result['saturated'] and result['diagnoser']['failures']==0
    result['reason']='physical_failure_requires_review' if result['diagnoser']['failures'] else 'saturated' if result['saturated'] else 'not_saturated'
    result.update(band=band,friction_max_nm=RANGES[band]);return result

def choose_fixed_validation(model,rows,band):return base.choose_fixed_validation(model,rows,2.5)

def followup_analysis(model,rows,band,fixed_action,action_names):
    result=base.followup_analysis(model,rows,2.5,fixed_action,action_names)
    result.update(band=band,friction_max_nm=RANGES[band]);return result

def plot_screen(results,out):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,4.5));x=np.arange(len(results))
    for field,label in [('diagnoser','Calibrated diagnoser'),('threshold_baseline','Probe threshold baseline'),('forest_baseline','Random forest probe baseline')]:
        y=np.array([r[field]['accuracy'] for r in results]);n=np.array([r[field]['n'] for r in results]);z=1.96
        center=(y+z*z/(2*n))/(1+z*z/n);half=z*np.sqrt(y*(1-y)/n+z*z/(4*n*n))/(1+z*z/n)
        ax.plot(x,y,'o-',label=label);ax.fill_between(x,center-half,center+half,alpha=.12)
    ax.axhline(.98,ls='--',color='gray',label='Screening threshold 98%')
    ax.set(xticks=x,xticklabels=[f"0-{r['friction_max_nm']:.2f}" for r in results],
           xlabel='Unknown joint dry-friction range (N m)',ylabel='Exact injected-fault-set accuracy',ylim=(0,1.03))
    ax.legend(fontsize=8);fig.tight_layout()
    for ext in ('png','pdf'):fig.savefig(out/('friction_screen_accuracy.'+ext),dpi=200)
    plt.close(fig)
