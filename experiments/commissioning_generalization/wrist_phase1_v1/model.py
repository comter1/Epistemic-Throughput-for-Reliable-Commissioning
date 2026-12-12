"""Frozen source-case mixture; physical truths never enter the online interface."""
from dataclasses import dataclass
import numpy as np

BITS=np.array([[(m>>j)&1 for j in range(3)] for m in range(8)])

@dataclass(frozen=True)
class Observation:
    action:int  # 0=shared probe; 1..25=rechecks
    values:tuple  # three position-error slopes, three position RMS values
    def __post_init__(self):
        if type(self.action) is not int or not 0<=self.action<=25 or len(self.values)!=6 or not np.isfinite(self.values).all():
            raise ValueError('Invalid public observation')

def normalize(logw):
    shifted=logw-np.max(logw,axis=-1,keepdims=True)
    w=np.exp(shifted);return w/w.sum(axis=-1,keepdims=True)

class Model:
    def __init__(self,means,var,labels,temperature=1.,threshold=.95):
        self.means=np.asarray(means);self.var=np.asarray(var);self.labels=np.asarray(labels,dtype=int)
        self.temperature=float(temperature);self.threshold=float(threshold)
        self.classes=np.eye(8)[self.labels]
        count=np.bincount(self.labels,minlength=8)
        if min(count)==0 or not np.isfinite(self.means).all() or not np.isfinite(self.var).all() or np.any(self.var<=0):
            raise ValueError('Invalid source model')
        self.prior=1./(8*count[self.labels]);self.actions=self.means.shape[1]

    def update(self,weights,observation):
        if not isinstance(observation,Observation):raise TypeError('Only acquired Observation permitted')
        return self.batch_update(np.asarray(weights)[None,:],observation.action,np.array(observation.values)[None,:])[0]

    def batch_update(self,w,action,values):
        diff=values[:,None,:]-self.means[None,:,action,:]
        loglik=-.5*np.sum(diff*diff/self.var[action],axis=-1)/self.temperature
        return normalize(np.log(np.maximum(w,1e-300))+loglik)

    def probabilities(self,w):return np.asarray(w)@self.classes

    def diagnose(self,w):
        prob=self.probabilities(w);marg=prob@BITS
        states=np.where(marg>=self.threshold,1,np.where(marg<=1-self.threshold,0,-1))
        return dict(states=states.tolist(),posterior=prob.tolist(),marginal=marg.tolist(),
                    resolved=bool(np.all(states>=0)))

    def utility(self,w):
        prob=self.probabilities(w);marg=prob@BITS
        states=np.where(marg>=self.threshold,1,np.where(marg<=1-self.threshold,0,-1))
        mask=np.sum(np.maximum(states,0)*(1<<np.arange(3)),axis=1).astype(int)
        utility=np.where(np.all(states>=0,axis=1),prob[np.arange(len(prob)),mask],0.)
        entropy=-np.sum(prob*np.log(np.maximum(prob,1e-300)),axis=1)
        return float(utility.mean()),float(-entropy.mean())

    def save(self,path):
        np.savez_compressed(path,means=self.means,var=self.var,labels=self.labels,
                            temperature=self.temperature,threshold=self.threshold)
    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as z:return cls(**{k:z[k] for k in z.files})

def fit(rows,n_actions):
    arrays=[];labels=[]
    for r in rows:
        actions=[r['probe']]+r.get('rechecks',[])[:n_actions-1]
        if r.get('baseline_error') or len(actions)!=n_actions or any(any(o['error'] for o in reps) for reps in actions):
            raise ValueError('Failed/incomplete training case: do not silently drop it')
        arrays.append([[o['values'] for o in reps] for reps in actions]);labels.append(r['fault_mask'])
    x=np.asarray(arrays,dtype=float);means=x.mean(axis=2)
    # Residual noise estimated from independent resets; shared diagonal covariance.
    noise=np.mean(np.var(x,axis=2,ddof=1),axis=0)
    floor=(.02*np.std(means,axis=0))**2
    var=np.maximum(np.maximum(noise,floor),1e-14)
    return Model(means,var,labels)

def history_posterior(model,history):
    w=model.prior.copy()
    for obs in history:w=model.update(w,obs)
    return w

def calibrate(model,validation_histories,smoke=False):
    # One history per independent validation case; no row-wise pseudo replication.
    left=[];right=[];counts=[0]*8
    for item in validation_histories:
        truth=item[1]
        (left if counts[truth]%2==0 else right).append(item)
        counts[truth]+=1
    if not left or not right:raise ValueError('Insufficient validation histories')
    scores=[]
    for t in (1.,2.,4.,8.,16.):
        model.temperature=t;loss=[]
        for history,truth in left:
            if history is not None:
                prob=model.probabilities(history_posterior(model,history));loss.append(-np.log(max(prob[truth],1e-12)))
        if not loss:raise ValueError('No valid temperature-calibration cases')
        scores.append((float(np.mean(loss)),t))
    model.temperature=min(scores)[1]
    records=[];chosen=1.01
    for threshold in (.8,.9,.95,.975,.99,.995):
        model.threshold=threshold;resolved=correct=0
        for history,truth in right:
            if history is None:continue
            d=model.diagnose(history_posterior(model,history))
            resolved+=d['resolved'];correct+=d['resolved'] and d['states']==BITS[truth].tolist()
        records.append(dict(threshold=threshold,resolved=resolved,correct=correct,n=len(right)))
        if chosen==1.01 and resolved>=(4 if smoke else 32) and correct/resolved>=.95:chosen=threshold
    model.threshold=chosen
    return dict(temperature=model.temperature,threshold=chosen,temperature_nll=scores,threshold_candidates=records,
                note='Validation empirical 95% criterion, not a population reliability guarantee. No passing threshold => all unresolved.')
