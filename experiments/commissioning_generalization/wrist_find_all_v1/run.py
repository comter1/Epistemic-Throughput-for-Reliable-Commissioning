"""Score existing physical bank; never launches MuJoCo or changes source results."""
import argparse
import hashlib
import json
from pathlib import Path
from .core import read_bank_row,targets,union,replay,best_fixed_pair,aggregate

def save(path,data):path.write_text(json.dumps(data,indent=2,allow_nan=False))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bank',type=Path,required=True)
    parser.add_argument('--qualification',type=Path)
    parser.add_argument('--protocol',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--budgets',type=float,nargs='+',default=[13.5],
                        help='Default unchanged 13.5. Explicit optional extensions: 22.5 31.5.')
    a=parser.parse_args()
    if not a.budgets or any(b not in (13.5,22.5,31.5) for b in a.budgets):
        parser.error('Supported budgets: 13.5, 22.5, 31.5')
    a.qualification=a.qualification or a.bank.parent/'qualification.json'
    a.protocol=a.protocol or a.bank.parent/'protocol.json'
    original=json.loads(a.protocol.read_text())
    names=[x['name'] for x in original['actions']]
    if len(names)!=25 or names[:3]!=['axes_5','axes_6','axes_7']:
        raise ValueError('Not the expected three-joint multifault bank')
    if original.get('type')!='balanced multi-joint high-damping combinations':
        raise ValueError('Use the multifault bank, not the noise sweep or damping-classification bank')
    if original.get('cap_s')!=13.5 or original.get('tolerance_deg')!=1.25:
        raise ValueError('Original protocol mismatch')
    q=json.loads(a.qualification.read_text());base=q['baseline'];scale=q['scale']
    import math
    if len(base)!=3 or len(scale)!=3 or not all(math.isfinite(x) for x in base+scale) or min(scale)<=0:
        raise ValueError('Invalid original source normalization')
    rows=[json.loads(line) for line in a.bank.read_text().splitlines() if line.strip()]
    if not rows or len(rows)!=original['cases'] or len({r['seed'] for r in rows})!=len(rows):
        raise ValueError('Incomplete/duplicated case bank')
    a.out.mkdir(parents=True,exist_ok=False)
    manifest=dict(target='Find every joint confirmable by some original independent reset-slot pair',
        budgets=a.budgets,tolerance_deg=1.25,base_cost_s=4.5,pair_cost_s=9.,
        sources={str(p.resolve()):sha(p) for p in (a.bank,a.qualification,a.protocol)},
        code={f.name:sha(f) for f in Path(__file__).parent.glob('*.py')},
        fixed_reference='625-pair hindsight optimum for complete coverage at 13.5s, NOT deployable',
        extension='Optional larger budgets reuse each acquired record at most once; no new physical trials')
    save(a.out/'protocol.json',manifest)
    data=[read_bank_row(r) for r in rows]
    best_any=best_fixed_pair(data,'any');best_all=best_fixed_pair(data,'all')
    target_counts={str(m):sum(d is not None and targets(d['masks'])==m for d in data) for m in range(8)}
    legacy=dict(n=len(rows),failed=sum(d is None for d in data),
        raw_any=0,normalized_any=0,fixed_any=0,same_profile_available=0,mixed_profile_available=0)
    for d in data:
        if d is None:continue
        legacy['same_profile_available']+=bool(union(m[0]&m[1] for m in d['masks']))
        legacy['mixed_profile_available']+=bool(targets(d['masks']))
        for key,method in [('raw_any','raw'),('normalized_any','normalized')]:
            def acquire(i,k):return d['masks'][i][k]
            legacy[key]+=bool(replay(acquire,d['slope'],method,13.5,base,scale)['confirmed'])
        legacy['fixed_any']+=bool(d['masks'][best_any[0]][0]&d['masks'][best_any[1]][1])
    results=[];summaries=[]
    for budget in a.budgets:
        methods=['fixed_scan','raw','normalized']
        if budget==13.5:methods+=['fixed_pair_reference']
        for method in methods:
            part=[]
            for private,d in zip(rows,data):
                if d is None:
                    r=dict(confirmed=0,seconds=None,planning_seconds=0.,status='physical_failure',trace=[])
                    target=None
                else:
                    accessed=set()
                    def acquire(i,k):
                        if (i,k) in accessed:raise ValueError('Attempted to reuse a physical record')
                        accessed.add((i,k));return d['masks'][i][k]
                    r=replay(acquire,d['slope'],method,budget,base,scale,best_all)
                    target=targets(d['masks'])
                    if r['confirmed'] & ~target:raise AssertionError('Evidence outside retrospective target')
                # Truth/target attached only AFTER replay terminates.
                r.update(seed=private['seed'],fault_mask=private['fault_mask'],target=target,
                         budget_s=budget,method=method)
                part.append(r)
            results.extend(part)
            summaries.append(dict(method=method,budget_s=budget,**aggregate(part),
                by_fault_mask={str(m):aggregate([r for r in part if r['fault_mask']==m]) for m in range(8)},
                by_target_size={str(k):aggregate([r for r in part if r['target'] is not None and r['target'].bit_count()==k]) for k in range(4)}))
    save(a.out/'results.json',results)
    summary=dict(legacy_check=legacy,target_mask_counts=target_counts,
        fixed_any_pair=[names[i] for i in best_any],fixed_complete_pair=[names[i] for i in best_all],
        summaries=summaries,notes='Empty targets are reported separately and never counted as complete successes. Failures stay in all-case denominator; conditional nonempty rates exclude unknown/empty targets. No healthy diagnosis or damping classification. Same recorded cases, not independent replication.')
    save(a.out/'summary.json',summary)
    lines=['# 三关节重复超标证据：找全','',
        '沿用原物理结果库；这是新指标分析，不是独立复现实验。',
        '找全=取得所有在25轨迹两轮候选库中可确认关节的证据；不等于找全注入的阻尼异常。',
        '空目标案例单列，不计找全成功；失败保留在全样本分母。',
        'fixed_pair_reference使用全体结果事后选出的固定轨迹对，只是强参考，不是可部署算法。',
        f"原指标核对：raw={legacy['raw_any']}/{len(rows)}，normalized={legacy['normalized_any']}/{len(rows)}，最佳fixed={legacy['fixed_any']}/{len(rows)}。",'',
        '|方法|预算秒|找全数/全样本|非空目标找全率|关节证据覆盖率|实际采集秒|规划秒|',
        '|---|---:|---:|---:|---:|---:|---:|']
    def pct(x):return 'NA' if x is None else f'{x:.1%}'
    for s in summaries:
        acquisition='NA' if s['mean_acquisition_s'] is None else format(s['mean_acquisition_s'],'.2f')
        lines.append(f"|{s['method']}|{s['budget_s']}|{s['complete_count']}/{s['n']}|{pct(s['complete_given_nonempty'])}|{pct(s['joint_coverage'])}|{acquisition}|{s['mean_planning_s']:.6f}|")
    (a.out/'report.md').write_text('\n'.join(lines)+'\n')
    print(f'Saved {a.out}/report.md and summary.json')

if __name__=='__main__':main()
