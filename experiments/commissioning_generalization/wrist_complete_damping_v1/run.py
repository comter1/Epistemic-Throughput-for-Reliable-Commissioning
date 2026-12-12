"""CPU experiment. No physical runs are launched by importing this module."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import numpy as np
from .core import fit, evaluate, summarize, fixed_order, BUDGETS

def save(path, data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False))

def collect(plant, out, count, start):
    from wrist_three_joint_pilot.run import B0, PROBE_ACTION, ACTIONS, execute, seed
    profiles=[PROBE_ACTION,*ACTIONS[:3]]
    rows=[]
    with out.open('x') as stream:
        for i in range(count):
            case=start+i; truth=i%8; rng=np.random.default_rng(case)
            damping=[float(rng.uniform(3.25,5.5) if truth&(1<<j) else rng.uniform(.75,1.35)) for j in range(3)]
            row=dict(case=case,truth=truth,damping=damping,observations={},errors={},failed=False)
            try:
                execute(plant,damping,B0,seed(case,'baseline',0))
            except Exception as exc:
                row['errors']={str(k):str(exc) for k in range(4)};row['failed']=True
            if not row['failed']:
                for k,profile in enumerate(profiles):
                    try:
                        result=execute(plant,damping,profile,seed(case,k,0))
                        # Sensor-derived position-error / reference-velocity regression.
                        # Probe exposes three slopes; a single-axis test exposes its own slope.
                        row['observations'][str(k)]=result['slope'] if k==0 else [result['slope'][k-1]]
                    except Exception as exc:
                        row['errors'][str(k)]=str(exc);row['failed']=True
            stream.write(json.dumps(row,allow_nan=False)+'\n');stream.flush();rows.append(row)
            if (i+1)%16==0:print(f'{out.stem}: {i+1}/{count}',flush=True)
    return rows

def threshold_audit(train, test):
    # Transparent raw-probe comparator, fitted on source training data only.
    good=[r for r in train if '0' in r['observations']]; thresholds=[]
    for j in range(3):
        xs=sorted(set(r['observations']['0'][j] for r in good))
        candidates=[xs[0]-1.,*[(a+b)/2 for a,b in zip(xs,xs[1:])],xs[-1]+1.]
        thresholds.append(min(candidates,key=lambda t:sum((r['observations']['0'][j]>t)!=bool(r['truth']&(1<<j)) for r in good)))
    correct=available=0
    for r in test:
        if '0' not in r['observations']:continue
        available+=1
        pred=sum(1<<j for j in range(3) if r['observations']['0'][j]>thresholds[j])
        correct+=pred==r['truth']
    return dict(thresholds=thresholds,n=len(test),available=available,correct=correct,
                complete_accuracy=correct/len(test),acquisition_s=4.5,
                note='Forced classification; no confidence or abstention. Compare forced_accuracy too.')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--asset-dir',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--train',type=int,default=256);p.add_argument('--validation',type=int,default=128)
    p.add_argument('--test',type=int,default=256);a=p.parse_args()
    if any(n%8 or n<32 or n>100000 for n in (a.train,a.validation,a.test)):
        p.error('Each split must be a multiple of eight, between 32 and 100000')
    import mujoco
    from payload_change_v1 import physics
    from wrist_three_joint_pilot.plant import Plant
    physics.ASSET=a.asset_dir.resolve();physics._compiled.cache_clear()
    a.out.mkdir(parents=True,exist_ok=False)
    root=Path(__file__).resolve().parent.parent
    sources=[*Path(__file__).parent.glob('*.py'),*(root/'wrist_three_joint_pilot').glob('*.py'),
             *(root/'payload_change_v1').glob('*.py'),*(root/'src/cgx').rglob('*.py')]
    protocol=dict(target='Complete high/normal damping mask of joints 5,6,7',
        split_sizes=[a.train,a.validation,a.test],seeds=[8312000,8512000,8712000],
        low_range=[.75,1.35],high_range=[3.25,5.5],balanced_masks=list(range(8)),
        threshold=.95,budgets_s=BUDGETS,noise='unchanged nominal noise',
        actions='Mandatory 2s baseline + 2.5s probe; each single-axis 4.5s test at most once',
        model='Eight-class Gaussian shared diagonal covariance; variance floor .05 in normalized space; equal priors',
        confidence='Uncalibrated model score, not a 95% reliability guarantee',
        fixed_selection='Validation: maximize correct declarations across budgets, then fewer wrong, then lower acquisition time',
        versions=dict(python=platform.python_version(),numpy=np.__version__,mujoco=mujoco.__version__),
        source_hashes={str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest() for f in sources},
        asset_hashes={str(f.relative_to(a.asset_dir)):hashlib.sha256(f.read_bytes()).hexdigest() for f in a.asset_dir.rglob('*') if f.is_file()})
    save(a.out/'protocol.json',protocol)
    plant=Plant()
    train=collect(plant,a.out/'train.jsonl',a.train,8312000)
    model=fit(train)
    val=collect(plant,a.out/'validation.jsonl',a.validation,8512000)
    order,scores=fixed_order(model,val,.95)
    # Freeze all fitted components before collecting independent test cases.
    frozen=dict(model=model,fixed_order=order,threshold=.95,
                probe_thresholds=threshold_audit(train,val)['thresholds'],validation_order_scores=scores)
    save(a.out/'frozen.json',frozen)
    frozen_hash=hashlib.sha256((a.out/'frozen.json').read_bytes()).hexdigest()
    test=collect(plant,a.out/'test.jsonl',a.test,8712000)
    results=evaluate(model,test,order,.95)
    save(a.out/'results.json',results)
    summary=dict(frozen_sha256=frozen_hash,probe_only=threshold_audit(train,test),
                 summaries=summarize(results),fixed_order=[j+4 for j in order],
                 notes='Failures/abstentions stay in denominator. Forced accuracy is separately reported. No claim of calibrated confidence, adaptivity advantage, or generalization.')
    save(a.out/'summary.json',summary)
    lines=['# 完整阻尼诊断（独立测试）','',
           '目标：三个关节阻尼状态全部判断正确。置信度为未校准模型分数。',
           f"粗测阈值基线：{summary['probe_only']['correct']}/{a.test}，采集4.5秒，无拒答。",'',
           '|方法|预算秒|完整正确率|覆盖率|错误输出率|强制分类正确率|采集秒|规划秒|',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for s in summary['summaries']:
        lines.append(f"|{s['method']}|{s['budget_s']}|{s['complete_accuracy']:.1%}|{s['coverage']:.1%}|{s['wrong_output_rate']:.1%}|{s['forced_accuracy']:.1%}|{s['mean_acquisition_s']:.2f}|{s['mean_planning_s']:.6f}|")
    (a.out/'report.md').write_text('\n'.join(lines)+'\n')
    print('Saved report.md, summary.json, results.json and frozen.json',flush=True)

if __name__=='__main__':main()
