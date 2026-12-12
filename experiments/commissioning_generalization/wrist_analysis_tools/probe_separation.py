import json,zipfile,statistics,math,hashlib
from pathlib import Path
import argparse
parser=argparse.ArgumentParser(description='Read-only coarse-probe separation audit of a sealed Phase-1 ZIP')
parser.add_argument('--source',type=Path,required=True)
parser.add_argument('--out',type=Path,required=True)
args=parser.parse_args()
SOURCE=args.source
OUT=args.out
OUT.mkdir(parents=True,exist_ok=True)
with zipfile.ZipFile(SOURCE) as z:
    names=[n for n in z.namelist() if not n.startswith('__MACOSX/')]
    def raw(basename):
        matches=[n for n in names if n.endswith('/'+basename) or n==basename]
        if len(matches)!=1:raise ValueError((basename,matches))
        return z.read(matches[0])
    def read(basename):return json.loads(raw(basename))
    seal=read('probe-seal.json')
    checks={n:hashlib.sha256(raw(n)).hexdigest()==v for n,v in seal['files'].items()}
    assert all(checks.values()),checks
    protocol=read('protocol.json');thresholds=read('probe-thresholds.json')
    data={s:read(s+'-probe.json') for s in ('train','validation')}
    assert not ({r['seed'] for r in data['train']}&{r['seed'] for r in data['validation']})
    ph=hashlib.sha256(raw('protocol.json')).hexdigest()
    result={'input_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),'seal_verified':checks,'thresholds_unchanged':thresholds,'splits':{}}
    for split,rows in data.items():
        assert len(rows)==len({r['seed'] for r in rows})==128
        for r in rows:
            assert r['protocol_hash']==ph and r['baseline_error'] is None
            assert len(r['probe'])==6 and not any(o['error'] for o in r['probe'])
            for j,d in enumerate(r['damping']):
                assert (3.25<=d<=5.5) if r['fault_mask']&(1<<j) else (.75<=d<=1.35)
        stats={'n':len(rows),'fault_mask_counts':{str(k):sum(r['fault_mask']==k for r in rows) for k in range(8)},'joints':[]}
        stats['first_probe_exact_correct']=sum(sum(1<<j for j in range(3) if r['probe'][0]['values'][j]>thresholds[j])==r['fault_mask'] for r in rows)
        stats['all_six_repeats_exact_correct']=sum(sum(1<<j for j in range(3) if o['values'][j]>thresholds[j])==r['fault_mask'] for r in rows for o in r['probe'])
        for j in range(3):
            low=[r['probe'][0]['values'][j] for r in rows if not r['fault_mask']&(1<<j)]
            high=[r['probe'][0]['values'][j] for r in rows if r['fault_mask']&(1<<j)]
            low_all=[o['values'][j] for r in rows if not r['fault_mask']&(1<<j) for o in r['probe']]
            high_all=[o['values'][j] for r in rows if r['fault_mask']&(1<<j) for o in r['probe']]
            within=[statistics.stdev(o['values'][j] for o in r['probe']) for r in rows]
            pooled=math.sqrt(statistics.mean(s*s for s in within))
            gap=min(high)-max(low)
            group={str(k):{'min':min(r['probe'][0]['values'][j] for r in rows if r['fault_mask']==k),'max':max(r['probe'][0]['values'][j] for r in rows if r['fault_mask']==k),'mean':statistics.mean(r['probe'][0]['values'][j] for r in rows if r['fault_mask']==k)} for k in range(8)}
            near=min(min(thresholds[j]-v for v in low),min(v-thresholds[j] for v in high))
            stats['joints'].append(dict(joint=j+5,normal_range=[min(low),max(low)],abnormal_range=[min(high),max(high)],
                 mean_normal=statistics.mean(low),mean_abnormal=statistics.mean(high),first_probe_gap=gap,
                 threshold=thresholds[j],nearest_threshold_margin=near,within_case_pooled_std=pooled,
                 gap_over_repeat_std=gap/pooled,margin_over_repeat_std=near/pooled,
                 all_repeat_gap=min(high_all)-max(low_all),max_within_case_std=max(within),
                 max_normal_probe_rms_deg=math.degrees(max(r['probe'][0]['values'][j+3] for r in rows if not r['fault_mask']&(1<<j))),
                 abnormal_probe_rms_deg_range=[math.degrees(min(r['probe'][0]['values'][j+3] for r in rows if r['fault_mask']&(1<<j))),math.degrees(max(r['probe'][0]['values'][j+3] for r in rows if r['fault_mask']&(1<<j)))],
                 by_fault_mask=group))
        result['splits'][split]=stats
    result['note']='No retraining or threshold selection. Separation uses the first acquired probe. Six resets estimate within-case repeat variation, not 6x independent cases. All ratios descriptive, not a population noise tolerance guarantee.'
    (OUT/'separation.json').write_text(json.dumps(result,indent=2,ensure_ascii=False))
    for split,stats in result['splits'].items():
        print(split,'exact first',stats['first_probe_exact_correct'],'/',stats['n'],'six repeats',stats['all_six_repeats_exact_correct'],'/',stats['n']*6)
        for j in stats['joints']:
            print({k:v for k,v in j.items() if k!='by_fault_mask'})
    print('sealed inputs verified',all(checks.values()))
