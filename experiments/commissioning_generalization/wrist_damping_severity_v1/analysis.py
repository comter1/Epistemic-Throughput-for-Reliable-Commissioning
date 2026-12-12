"""Reuse unchanged diagnosis metrics; the only new condition is damping severity."""
from wrist_probe_duration_v1 import analysis as base
from .data import RANGES
validation_histories=base.validation_histories

def screen(model,rows,thresholds,band):
    result=base.screen(model,rows,thresholds,2.5)
    result.update(band=band,abnormal_range=list(RANGES[band]));return result

def choose_fixed_validation(model,rows,band):return base.choose_fixed_validation(model,rows,2.5)

def followup_analysis(model,rows,band,fixed_action,action_names):
    result=base.followup_analysis(model,rows,2.5,fixed_action,action_names)
    result.update(band=band,abnormal_range=list(RANGES[band]));return result

def plot_screen(results,out):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,4.5));x=np.arange(len(results))
    for field,label in [('diagnoser','Calibrated diagnoser'),('threshold_baseline','Probe threshold baseline')]:
        y=np.array([r[field]['accuracy'] for r in results]);n=np.array([r[field]['n'] for r in results]);z=1.96
        center=(y+z*z/(2*n))/(1+z*z/n);half=z*np.sqrt(y*(1-y)/n+z*z/(4*n*n))/(1+z*z/n)
        ax.plot(x,y,'o-',label=label);ax.fill_between(x,center-half,center+half,alpha=.12)
    ax.axhline(.98,ls='--',color='gray',label='Screening threshold 98%')
    ax.set(xticks=x,xticklabels=[f"{r['abnormal_range'][0]:.2f}-{r['abnormal_range'][1]:.2f}" for r in results],
           xlabel='Injected abnormal damping range (separate conditions)',ylabel='Exact injected-fault-set accuracy',ylim=(0,1.03))
    ax.legend(fontsize=8);fig.tight_layout()
    for ext in ('png','pdf'):fig.savefig(out/('damping_severity_accuracy.'+ext),dpi=200)
    plt.close(fig)
