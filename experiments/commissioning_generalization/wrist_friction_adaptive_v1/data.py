"""Private physical evaluator; policies receive only requested observations."""
import json
from pathlib import Path
import numpy as np
from wrist_phase1_v1.data import sample,atomic_json,B0,PROBE_ACTION,ACTIONS,seed,Acquisition
from wrist_phase1_v1.model import Observation
from wrist_friction_screen_v1.data import damping_for,friction_for,set_friction
from wrist_phase1_v1.run import check,sha


def import_source(source):
    # Read source training/validation only, never confirmation outcomes.
    check(source,'followup-seal.json')
    p=json.loads((source/'protocol.json').read_text())
    if (p['version']!='unknown-dry-friction-screen-v1' or p['smoke'] or
        p['bands']['f1']!=[0.,1.] or p['base_damping']!=[.75,1.35] or p['high_damping']!=[3.25,5.5] or
        p['probe']!=json.loads(json.dumps(vars(PROBE_ACTION))) or
        p['actions']!=json.loads(json.dumps([vars(x) for x in ACTIONS]))):
        raise ValueError('Source protocol does not match the agreed formal friction experiment')
    from wrist_friction_screen_v1.data import project
    rows={}
    for split in ('train','validation'):
        rows[split]=project(json.loads((source/(split+'-full.json')).read_text()),'f1')
        if len(rows[split])!=p['splits'][split]['count']:raise ValueError('Source count mismatch')
        for i,r in enumerate(rows[split]):
            if r['fault_mask']!=i%8 or r['seed']!=p['splits'][split]['start']+i:raise ValueError('Source case mismatch')
            if r['damping']!=damping_for(r['seed'],r['fault_mask'],'f1') or r['friction_nm']!=friction_for(r['seed'],'f1'):
                raise ValueError('Source physical parameters changed')
            if len(r['rechecks'])!=25:raise ValueError('Complete source recheck bank required')
    if {r['seed'] for r in rows['train']} & {r['seed'] for r in rows['validation']}:raise ValueError('Overlapping source splits')
    provenance={f:sha(source/f) for f in ('protocol.json','followup-seal.json','train-full.json','validation-full.json')}
    return rows,provenance


def calibration_histories(rows):
    # Predeclared two-action random histories, one per independent validation case.
    rng=np.random.default_rng(842791);out=[]
    for row in rows:
        source=Acquisition(row)
        try:
            history=[source.probe()]
            for _ in range(2):history.append(source(int(rng.integers(1,26))))
        except RuntimeError:history=None
        out.append((history,row['fault_mask']))
    return out


class PhysicalCase:
    def __init__(self,root,plant,index,start,protocol_hash):
        self.plant=plant;folder=root/'case-cache'/'test';folder.mkdir(parents=True,exist_ok=True)
        self.path=folder/f'{index:06d}.json';case=start+index;mask=index%8
        if self.path.exists():
            self.row=json.loads(self.path.read_text())
            if self.row['seed']!=case or self.row['fault_mask']!=mask or self.row['protocol_hash']!=protocol_hash:raise ValueError('Resume mismatch')
        else:
            self.row=dict(seed=case,fault_mask=mask,damping=damping_for(case,mask,'f1'),
                friction_nm=friction_for(case,'f1'),protocol_hash=protocol_hash,observations={})
            self.save()
        if self.row['damping']!=damping_for(case,mask,'f1') or self.row['friction_nm']!=friction_for(case,'f1'):raise ValueError('Physical parameters changed')
        # Refuse silently edited records on resume.
        if 'cache_hash' in self.row and self.row['cache_hash']!=self.digest():raise ValueError('Physical cache changed')

    def digest(self):
        import hashlib
        payload={k:v for k,v in self.row.items() if k!='cache_hash'}
        return hashlib.sha256(json.dumps(payload,sort_keys=True,allow_nan=False).encode()).hexdigest()

    def save(self):
        self.row['cache_hash']=self.digest();atomic_json(self.path,self.row)

    def measure(self,key,profile,noise_seed):
        if key not in self.row['observations']:
            set_friction(self.plant,self.row['friction_nm'])
            self.row['observations'][key]=sample(self.plant,self.row['damping'],profile,noise_seed)
            self.save()
        return self.row['observations'][key]

    def probe(self):
        case=self.row['seed']
        base=self.measure('baseline',B0,seed(case,'paired-baseline',0))
        if base['error']:raise RuntimeError(base['error'])
        obs=self.measure('probe',PROBE_ACTION,seed(case,'paired-probe',0))
        if obs['error']:raise RuntimeError(obs['error'])
        return Observation(0,tuple(obs['values']))

    def acquisition(self):
        return Rechecks(self)


class Rechecks:
    def __init__(self,case):self._case=case;self._counts={};self._total=0
    def __call__(self,action):
        if type(action) is not int or not 1<=action<=25 or self._total>=2:raise ValueError('Illegal or over-budget acquisition')
        k=self._counts.get(action,0);self._counts[action]=k+1;self._total+=1
        obs=self._case.measure(f'action-{action}-repeat-{k}',ACTIONS[action-1],seed(self._case.row['seed'],'paired-action-'+str(action),k))
        if obs['error']:raise RuntimeError(obs['error'])
        return Observation(action,tuple(obs['values']))
