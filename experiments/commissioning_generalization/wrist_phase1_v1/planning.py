"""Same approximate joint planner, different commitment/replanning schedule."""
import time
import numpy as np
from .model import Observation

class Planner:
    def __init__(self,model,width=4,scenarios=8):
        self.model=model;self.width=width;self.scenarios=scenarios
    def plan(self,belief,counts,steps):
        m=self.model;n=self.scenarios
        # Only fitted source model and observed belief used for hypothetical futures.
        rng=np.random.default_rng(2027+sum(counts))
        latent=rng.choice(len(m.labels),size=n,p=belief)
        noise=rng.normal(size=(steps,n,6))
        beams=[((),np.tile(belief,(n,1)),list(counts))]
        for depth in range(steps):
            candidates=[]
            for seq,w,used in beams:
                for action in range(1,m.actions):
                    if used[action]>=6:continue
                    values=m.means[latent,action,:]+noise[depth]*np.sqrt(m.var[action]*m.temperature)
                    updated=m.batch_update(w,action,values)
                    next_used=used.copy();next_used[action]+=1
                    candidates.append((m.utility(updated),seq+(action,),updated,next_used))
            if not candidates:raise RuntimeError('No feasible full sequence')
            candidates.sort(key=lambda c:(-c[0][0],-c[0][1],c[1]))
            beams=[(s,w,c) for _,s,w,c in candidates[:self.width]]
        return list(beams[0][0])

def execute(model,planner,probe,acquire,budget,mode):
    """acquire exposes only requested next independent observation, never bank truth."""
    if mode not in ('plan_once','adaptive'):raise ValueError(mode)
    start=time.perf_counter();belief=model.update(model.prior,probe)
    diagnosis_s=time.perf_counter()-start;planning_s=0.;trace=[];counts=[0]*model.actions
    committed=None;seconds=4.5
    try:
        for step in range(budget):
            if mode=='adaptive' or step==0:
                start=time.perf_counter();sequence=planner.plan(belief,counts,budget-step)
                planning_s+=time.perf_counter()-start
                if mode=='plan_once':committed=tuple(sequence)
            action=committed[step] if mode=='plan_once' else sequence[0]
            if action==0 or not 0<action<model.actions or counts[action]>=6:raise ValueError('Illegal action')
            counts[action]+=1;seconds+=4.5
            obs=acquire(action)
            if obs.action!=action:raise ValueError('Observation/action mismatch')
            start=time.perf_counter();belief=model.update(belief,obs)
            diag=model.diagnose(belief);diagnosis_s+=time.perf_counter()-start
            trace.append(dict(action=action,occurrence=counts[action],observation=list(obs.values),
                              posterior=diag['posterior'],states=diag['states']))
        return dict(**diag,status='resolved' if diag['resolved'] else 'unresolved',trace=trace,
                    committed=None if committed is None else list(committed),acquisition_s=seconds,
                    planning_s=planning_s,diagnosis_s=diagnosis_s)
    except RuntimeError as exc:
        return dict(states=[-1]*3,resolved=False,status='failed',error=str(exc),trace=trace,
                    committed=None if committed is None else list(committed),acquisition_s=seconds,
                    planning_s=planning_s,diagnosis_s=diagnosis_s)
