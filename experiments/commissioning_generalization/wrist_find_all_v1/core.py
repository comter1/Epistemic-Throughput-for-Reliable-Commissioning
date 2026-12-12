"""Evidence coverage, not damping-state classification. Standard library only."""
import math
import time
from functools import reduce
from operator import or_

TOL = math.radians(1.25)

def union(values):
    return reduce(or_, values, 0)

def read_bank_row(row):
    """Evaluator-only adapter. No labels or bank handles cross into the selector."""
    if row.get('failed') or row.get('probes', {}).get('1.0', {}).get('failed'):
        return None
    if len(row.get('rechecks', [])) != 25:
        raise ValueError('Expected the original 25-profile bank')
    masks=[]
    for pair in row['rechecks']:
        if len(pair)!=2:raise ValueError('Expected two independently reset trials per profile')
        item=[]
        for trial in pair:
            if trial['contact_ticks'] or abs(trial['physical_seconds']-4.5)>1e-8:
                return None
            values=trial['rms_rad']
            if len(values)!=3 or not all(math.isfinite(x) and x>=0 for x in values):
                raise ValueError('Invalid physical observation')
            item.append(sum(1<<j for j,v in enumerate(values) if v>TOL))
        masks.append(item)
    if masks != row.get('masks'):
        raise ValueError('Stored masks disagree with recomputed 1.25 degree criterion')
    probe=row['probes']['1.0']['observation']
    if probe['contact_ticks'] or abs(probe['physical_seconds']-2.5)>1e-8:return None
    slope=probe['slope']
    if len(slope)!=3 or not all(math.isfinite(x) for x in slope):raise ValueError('Invalid probe')
    return dict(masks=masks,slope=slope)

def targets(masks):
    # Original fixed comparator permits different profiles for reset slots 0 and 1.
    return union(m[0] for m in masks) & union(m[1] for m in masks)

def select(method, slope, confirmed, used, baseline, scale):
    """Only public probe measurements and acquired confirmation history enter here."""
    remaining=[j for j in range(3) if j not in used]
    if method=='fixed_scan':return remaining[0] if remaining else None
    remaining=[j for j in remaining if not confirmed & (1<<j)]
    if not remaining:return None
    scores=slope if method=='raw' else [(slope[j]-baseline[j])/scale[j] for j in range(3)]
    return max(remaining,key=lambda j:(scores[j],-j))

def replay(acquire, slope, method, budget, baseline, scale, fixed_pair=None):
    """acquire(profile, reset_slot) yields only the requested observed threshold mask.
    Policies never receive the true target, damping, case ID or unqueried records.
    No cached physical record is reused as fresh evidence.
    """
    elapsed=4.5; confirmed=0; observed=[0,0]; used=set();trace=[];planning=0.
    status='budget_exhausted'
    while elapsed+9. <= budget+1e-8:
        start=time.perf_counter()
        if method=='fixed_pair_reference':
            pair=fixed_pair if not used else None
        else:
            action=select(method,slope,confirmed,used,baseline,scale)
            pair=None if action is None else (action,action)
        planning+=time.perf_counter()-start
        if pair is None:status='rule_exhausted';break
        for slot,action in enumerate(pair):
            elapsed+=4.5
            mask=acquire(action,slot)
            observed[slot]|=mask
        used.add(pair[0])
        # Any acquired slot-0 and independent slot-1 test can corroborate a joint,
        # including different profiles, as in the original mixed-pair comparator.
        confirmed=observed[0]&observed[1]
        trace.append(dict(pair=list(pair),confirmed=confirmed,seconds=elapsed))
        if confirmed==7:status='all_three_confirmed';break
    return dict(confirmed=confirmed,seconds=elapsed,planning_seconds=planning,status=status,trace=trace)

def best_fixed_pair(adapted, objective):
    """Evaluator-only hindsight reference. Exact over 625 precommitted pairs.
    It is not a deployable learned policy and never gets called inside replay.
    """
    best=None
    for a in range(25):
        for b in range(25):
            any_count=full_count=covered=0
            for row in adapted:
                if row is None:continue
                target=targets(row['masks']); found=row['masks'][a][0]&row['masks'][b][1]
                any_count+=bool(found)
                full_count+=bool(target) and found==target
                covered+=found.bit_count()
            score=(any_count,full_count,covered) if objective=='any' else (full_count,covered,any_count)
            if best is None or score>best[0]:best=(score,(a,b))
    return best[1]

def aggregate(rows):
    n=len(rows);positive=[r for r in rows if r['target'] not in (None,0)]
    complete=sum(r['confirmed']==r['target'] for r in positive)
    empty=sum(r['target']==0 for r in rows)
    total=sum(r['target'].bit_count() for r in positive)
    covered=sum((r['confirmed'] & r['target']).bit_count() for r in positive)
    return dict(n=n,nonempty_target_cases=len(positive),empty_target_cases=empty,
        failed_cases=sum(r['target'] is None for r in rows),complete_count=complete,
        complete_over_all=complete/n if n else None,
        complete_given_nonempty=complete/len(positive) if positive else None,
        any_count=sum(bool(r['confirmed']) for r in rows),
        confirmed_joint_count=covered,confirmable_joint_count=total,
        joint_coverage=covered/total if total else None,
        timing_available_cases=sum(r['seconds'] is not None for r in rows),
        mean_acquisition_s=(sum(r['seconds'] for r in rows if r['seconds'] is not None)/sum(r['seconds'] is not None for r in rows)) if any(r['seconds'] is not None for r in rows) else None,
        mean_planning_s=sum(r['planning_seconds'] for r in rows)/n if n else None)
