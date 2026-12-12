"""Read-only retrospective 13.5 s ceiling audit; never a runtime selector."""
import argparse
import json
from pathlib import Path
from .core import read_bank_row, targets
from .run import save, sha

def ceiling(masks):
    target=targets(masks)
    witness=None;same_witness=None;count=0;best_covered=0;best_pair=None
    for a in range(len(masks)):
        for b in range(len(masks)):
            found=masks[a][0]&masks[b][1]
            covered=(found&target).bit_count()
            if best_pair is None or covered>best_covered:
                best_pair=[a,b];best_covered=covered
            if target and found==target:
                count+=1
                if witness is None:witness=[a,b]
                if a==b and same_witness is None:same_witness=[a,b]
    return dict(target=target,feasible=bool(count),same_profile_feasible=same_witness is not None,
                feasible_pairs=count,witness=witness,same_profile_witness=same_witness,
                best_covered=best_covered,best_coverage_pair=best_pair,
                minimum_missing=target.bit_count()-best_covered)

def group(rows,methods):
    positive=[r for r in rows if r['target'] not in (0,None)]
    feasible=[r for r in positive if r['feasible']]
    n=len(rows)
    return dict(n=n,nonempty=len(positive),empty=sum(r['target']==0 for r in rows),
        failed=sum(r['target'] is None for r in rows),
        feasible=len(feasible),infeasible=len(positive)-len(feasible),
        same_profile_feasible=sum(r['same_profile_feasible'] for r in positive),
        mixed_only=sum(r['feasible'] and not r['same_profile_feasible'] for r in positive),
        ceiling_over_all=len(feasible)/n if n else None,
        ceiling_given_nonempty=len(feasible)/len(positive) if positive else None,
        methods={m:dict(complete=sum(r['complete'][m] for r in positive),
            feasible_but_missed=sum(not r['complete'][m] for r in feasible),
            gap_percentage_points_all=100*sum(not r['complete'][m] for r in feasible)/n if n else None)
            for m in methods})

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bank',type=Path,required=True)
    p.add_argument('--find-all-dir',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    source=a.bank.parent/'protocol.json'
    old_manifest=a.find_all_dir/'protocol.json'
    old_results=a.find_all_dir/'results.json'
    protocol=json.loads(source.read_text());manifest=json.loads(old_manifest.read_text())
    if sha(a.bank) not in manifest['sources'].values():raise ValueError('Bank differs from prior find-all analysis')
    if sha(source) not in manifest['sources'].values():raise ValueError('Original protocol differs from prior analysis')
    names=[x['name'] for x in protocol['actions']]
    if len(names)!=25 or names[:3]!=['axes_5','axes_6','axes_7'] or protocol['tolerance_deg']!=1.25 or protocol['cap_s']!=13.5:
        raise ValueError('Wrong physical protocol')
    raw=[json.loads(line) for line in a.bank.read_text().splitlines() if line.strip()]
    if len(raw)!=protocol['cases'] or len({r['seed'] for r in raw})!=len(raw):raise ValueError('Incomplete or duplicate cases')
    previous=json.loads(old_results.read_text())
    methods=['fixed_scan','raw','normalized','fixed_pair_reference']
    index={}
    for r in previous:
        if r['budget_s']!=13.5 or r['method'] not in methods:continue
        key=(r['seed'],r['method'])
        if key in index:raise ValueError('Duplicate evaluation record')
        index[key]=r
    expected={(r['seed'],m) for r in raw for m in methods}
    if set(index)!=expected:raise ValueError('Missing/unexpected 13.5-second evaluation records')
    audit=[]
    for r in raw:
        d=read_bank_row(r)
        if d is None:
            entry=dict(seed=r['seed'],fault_mask=r['fault_mask'],target=None,complete={m:False for m in methods})
            for m in methods:
                if index[r['seed'],m]['target'] is not None:raise ValueError('Failure mismatch')
        else:
            entry=dict(seed=r['seed'],fault_mask=r['fault_mask'],**ceiling(d['masks']))
            entry['complete']={}
            for m in methods:
                result=index[r['seed'],m]
                if result['target']!=entry['target']:raise ValueError('Target mismatch')
                trace=result['trace']
                if len(trace)!=1 or result['seconds']!=13.5:raise ValueError('Unexpected acquisition path')
                pair=trace[0]['pair']
                if len(pair)!=2 or any(type(i) is not int or not 0<=i<25 for i in pair):raise ValueError('Bad pair')
                found=d['masks'][pair[0]][0]&d['masks'][pair[1]][1]
                if found!=result['confirmed']:raise ValueError('Confirmation differs from actual observations')
                done=bool(entry['target']) and found==entry['target']
                if done and not entry['feasible']:raise AssertionError('Ceiling below observed success')
                entry['complete'][m]=done
            for key in ('witness','same_profile_witness','best_coverage_pair'):
                entry[key+'_names']=None if entry[key] is None else [names[i] for i in entry[key]]
        audit.append(entry)
    summary=group(audit,methods)
    summary['by_target_size']={str(k):group([r for r in audit if r['target'] is not None and r['target'].bit_count()==k],methods) for k in range(4)}
    summary['by_fault_mask']={str(k):group([r for r in audit if r['fault_mask']==k],methods) for k in range(8)}
    summary['scope']='Retrospective per-case ceiling over the recorded 625 pairs at 13.5 s; not an implementable policy or a population/physics optimum. Targets and unacquired records are evaluator-only.'
    a.out.mkdir(parents=True,exist_ok=False)
    save(a.out/'summary.json',summary);save(a.out/'cases.json',audit)
    save(a.out/'protocol.json',dict(budget_s=13.5,tolerance_deg=1.25,
        sources={str(f.resolve()):sha(f) for f in (a.bank,source,old_manifest,old_results)},
        code={f.name:sha(f) for f in Path(__file__).parent.glob('*.py')}))
    lines=['# 13.5秒内找全：候选结果库上限检查','',
        '这是逐案例事后挑选轨迹对的结果库上限，不是可部署算法，也不是新物理实验。',
        f"全部{summary['n']}例；非空目标{summary['nonempty']}例；空目标{summary['empty']}例；失败{summary['failed']}例。",
        f"在记录的625个轨迹对中，{summary['feasible']}例存在能找全的一对；{summary['infeasible']}个非空目标案例没有。",
        f"其中重复同一轨迹可找全{summary['same_profile_feasible']}例，必须混合两条轨迹才可找全{summary['mixed_only']}例。",'',
        '|方法|已经找全|预算内能找全但未选中|全样本提升空间（百分点）|',
        '|---|---:|---:|---:|']
    for m in methods:
        s=summary['methods'][m]
        lines.append(f"|{m}|{s['complete']}|{s['feasible_but_missed']}|{s['gap_percentage_points_all']:.2f}|")
    lines+=['','## 按可确认关节数量分组','','|可确认关节数|案例数|预算内能找全|预算内不能找全|原规则漏掉的可行案例|','|---|---:|---:|---:|---:|']
    for k,s in summary['by_target_size'].items():
        lines.append(f"|{k}|{s['n']}|{s['feasible']}|{s['infeasible']}|{s['methods']['raw']['feasible_but_missed']}|")
    lines+=['','空目标不算找全成功。“预算内不能找全”仅限当前记录的动作与两轮观测，不能外推为任何算法或任何重新采集都不可能。',
        'cases.json给出每个可行案例的示例轨迹对、最佳可覆盖关节数及最少遗漏数；不能把这些事后答案用于当前测试案例的在线选择。']
    (a.out/'report.md').write_text('\n'.join(lines)+'\n')
    print(f'Saved {a.out}/report.md, summary.json, cases.json')

if __name__=='__main__':main()
