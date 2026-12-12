"""Source-model Monte Carlo planning; no evaluator or unacquired records."""
import time
import numpy as np
from wrist_phase1_v1.model import Observation

class Planner:
    def __init__(self,model,scenarios=32):
        self.model=model;self.scenarios=scenarios

    def likelihoods(self,belief,steps):
        m=self.model;n=self.scenarios
        rng=np.random.default_rng(73013+steps)
        latent=rng.choice(len(m.labels),size=n,p=belief)
        # Common random numbers across candidate actions, independent across stages.
        noise=rng.normal(size=(steps,n,6))
        means=m.means[:,1:,:].transpose(1,0,2)
        samples=m.means[latent,1:,:].transpose(1,0,2)
        out=[]
        for k in range(steps):
            values=samples+noise[k][None,:,:]*np.sqrt(m.var[1:,None,:]*m.temperature)
            diff=values[:,:,None,:]-means[:,None,:,:]
            out.append(-.5*np.sum(diff**2/m.var[1:,None,None,:],axis=-1)/m.temperature)
        return out

    def utility(self,logweights):
        w=np.exp(logweights-logweights.max(axis=-1,keepdims=True))
        w/=w.sum(axis=-1,keepdims=True)
        p=w@self.model.classes
        value=p.max(axis=-1).mean(axis=-1)
        negentropy=np.sum(p*np.log(np.maximum(p,1e-300)),axis=-1).mean(axis=-1)
        return value,negentropy

    def pair(self,belief):
        first,second=self.likelihoods(belief,2)
        logprior=np.log(np.maximum(belief,1e-300))[None,None,:]
        candidates=[]
        for a in range(self.model.actions-1):
            val,ent=self.utility(logprior+first[a][None,:,:]+second)
            candidates.extend((float(val[b]),float(ent[b]),a+1,b+1) for b in range(self.model.actions-1))
        v,e,a,b=min(candidates,key=lambda x:(-x[0],-x[1],x[2],x[3]))
        return [a,b],v

    def next(self,belief):
        likelihood=self.likelihoods(belief,1)[0]
        val,ent=self.utility(np.log(np.maximum(belief,1e-300))[None,None,:]+likelihood)
        a=min(range(len(val)),key=lambda i:(-val[i],-ent[i],i))
        return a+1,float(val[a])


def execute(model,planner,probe,acquire,method):
    if method not in ('plan_once','adaptive'):raise ValueError('Unknown policy')
    if not isinstance(probe,Observation) or probe.action!=0:raise ValueError('Expected acquired probe')
    t=time.perf_counter();belief=model.update(model.prior,probe)
    diagnosis_s=time.perf_counter()-t
    t=time.perf_counter();pair,value=planner.pair(belief);planning_s=time.perf_counter()-t
    trace=[];seconds=4.5;counts={};chosen_second=pair[1]
    result=dict(method=method,committed=pair,predicted_initial_value=value,probe=list(probe.values))
    try:
        for k in range(2):
            action=pair[k]
            if k==1 and method=='adaptive':
                t=time.perf_counter();action,next_value=planner.next(belief)
                planning_s+=time.perf_counter()-t
                result['predicted_replanned_value']=next_value
            if not 1<=action<model.actions:raise ValueError('Illegal test')
            if k==1:chosen_second=action
            counts[action]=counts.get(action,0)+1;seconds+=4.5
            obs=acquire(action)
            if not isinstance(obs,Observation) or obs.action!=action:raise ValueError('Acquisition/action mismatch')
            t=time.perf_counter();belief=model.update(belief,obs);diag=model.diagnose(belief)
            diagnosis_s+=time.perf_counter()-t
            trace.append(dict(action=action,occurrence=counts[action],observation=list(obs.values),posterior=diag['posterior']))
        result.update(diag,forced_mask=int(np.argmax(diag['posterior'])),status='completed')
    except RuntimeError as exc:
        result.update(states=[-1]*3,resolved=False,forced_mask=None,status='failed',error=str(exc))
    result.update(trace=trace,changed_second=chosen_second!=pair[1],acquisition_s=seconds,
                  planning_s=planning_s,diagnosis_s=diagnosis_s)
    return result
