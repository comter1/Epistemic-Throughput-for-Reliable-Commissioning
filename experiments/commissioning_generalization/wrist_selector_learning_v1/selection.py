"""Public-observation-only action scorer. No bank, truth or reward access here."""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class Probe:
    slopes: tuple
    def __post_init__(self):
        if len(self.slopes)!=3 or not all(np.isfinite(v) for v in self.slopes):
            raise ValueError('Three finite acquired probe slopes required')

class Selector:
    def __init__(self,profiles,baseline,scale,models=None,fixed_pair=(0,0),ratio=.5):
        self.profiles=profiles
        self.baseline=np.asarray(baseline,dtype=float);self.scale=np.asarray(scale,dtype=float)
        if self.baseline.shape!=(3,) or self.scale.shape!=(3,) or not np.isfinite(self.baseline).all() or not np.isfinite(self.scale).all() or min(self.scale)<=0:
            raise ValueError('Invalid source normalization')
        self.models=models or {};self.fixed_pair=tuple(fixed_pair);self.ratio=ratio
        self.pairs=[(i,j) for i in range(len(profiles)) for j in range(len(profiles))]
        descriptors=[];supports=[]
        for p in profiles:
            amp=np.asarray(p['amplitude'])/.205
            alt=np.asarray(p['alternate'] if p.get('alternate') is not None else [0.,0.,0.])/.205
            descriptors.append([*amp,*alt,float(p.get('alternate') is not None),
                                p.get('switch_after',2.)/4. if p.get('alternate') is not None else 0.,p['hz']])
            supports.append(np.maximum(abs(amp),abs(alt)))
        self.descriptors=np.array([list(descriptors[i])+list(descriptors[j]) for i,j in self.pairs])
        self.supports=np.array([list(supports[i])+list(supports[j]) for i,j in self.pairs])

    def normalized(self,probe):
        if not isinstance(probe,Probe):raise TypeError('Selector accepts only a Probe, not a private case record')
        return (np.asarray(probe.slopes)-self.baseline)/self.scale

    def features(self,probe):
        z=self.normalized(probe)
        return np.column_stack((np.tile(z,(len(self.pairs),1)),self.descriptors,
                                self.supports*np.tile(z,2))).astype(np.float32)

    def choose(self,method,probe):
        z=self.normalized(probe)
        if method=='fixed_train':return self.fixed_pair
        if method in ('raw','normalized'):
            j=int(np.argmax(probe.slopes if method=='raw' else z));return (j,j)
        if method=='joint_rule':
            highest=float(z.max())
            selected=[j+5 for j,v in enumerate(z) if highest>0 and v>=self.ratio*highest]
            if not selected:selected=[int(np.argmax(z))+5]
            name='axes_'+''.join(str(j) for j in selected)
            i=next(i for i,p in enumerate(self.profiles) if p['name']==name)
            return (i,i)
        scores=np.asarray(self.models[method].predict(self.features(probe)))
        if scores.shape!=(len(self.pairs),) or not np.isfinite(scores).all():
            raise ValueError('Invalid learned scores')
        # If all actions have identical estimated success, retain original raw rule.
        if float(np.ptp(scores))<1e-12:
            j=int(np.argmax(probe.slopes));return (j,j)
        return self.pairs[int(np.argmax(scores))]
