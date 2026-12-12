"""Phase 1 with an explicit probe-saturation gate and immutable stage seals."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import time
import numpy as np
import mujoco
import networkx
from .model import Model,BITS,fit,calibrate
from .planning import Planner,execute
from .data import collect,make_plant,atomic_json,Acquisition,validation_histories,fit_probe_thresholds,ACTIONS,PROBE_ACTION
from .reporting import score,summarize,plots


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def save(path,data):atomic_json(path,data)
def seal(root,name,files):save(root/name,dict(files={f:sha(root/f) for f in files}))
def check(root,name):
    s=json.loads((root/name).read_text())
    for f,h in s['files'].items():
        if sha(root/f)!=h:raise ValueError('Frozen artifact changed: '+f)

def probe_score(model,rows,thresholds):
    records=[];simple=0
    for r in rows:
        start=time.perf_counter()
        try:
            probe=Acquisition(r).probe();w=model.update(model.prior,probe);d=model.diagnose(w)
            pred=sum(1<<j for j in range(3) if probe.values[j]>thresholds[j]);simple+=pred==r['fault_mask']
            record=dict(**d,status='resolved' if d['resolved'] else 'unresolved')
        except RuntimeError:record=dict(states=[-1]*3,resolved=False,status='failed')
        record.update(seed=r['seed'],truth=r['fault_mask'],acquisition_s=4.5,planning_s=0.,diagnosis_s=time.perf_counter()-start)
        records.append(record)
    return dict(shared_diagnoser=score(records),threshold_baseline=dict(correct=simple,n=len(rows),accuracy=simple/len(rows),
                note='Forced classification fitted on training probes; no calibrated abstention.'),records=records)

def write_gate(root,model,rows,thresholds):
    result=probe_score(model,rows,thresholds)
    result['saturated']=max(result['shared_diagnoser']['accuracy'],result['threshold_baseline']['accuracy'])>=.98
    result['screening_only']=True
    result['note']='Fresh screening split, separate from final Phase-1 test. No distribution or features changed to manufacture an adaptivity gap.'
    save(root/'probe-check.json',result)
    text=['# 粗测是否已经足够','',f"共用诊断器完整正确：{result['shared_diagnoser']['correct']}/{len(rows)}。",
          f"原始粗测阈值基线完整正确：{result['threshold_baseline']['correct']}/{len(rows)}。",
          f"饱和检查（预定98%）：{'触发' if result['saturated'] else '未触发'}。",
          '目标是实际注入的八种阻尼异常集合，包括全正常。未确定/失败保留分母。',
          '本步骤不执行正式2—6次复测扫描，也不声称自适应优于一次规划。',
          '若饱和，请先讨论是否值得继续；程序不自行增加噪声、改变异常程度或删掉粗测信息。']
    (root/'probe-report.md').write_text('\n'.join(text)+'\n')
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--asset-dir',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--stage',choices=['probe-check','phase1'],default='probe-check')
    p.add_argument('--smoke',action='store_true');p.add_argument('--allow-saturated',action='store_true')
    a=p.parse_args();root=a.out.resolve();asset=a.asset_dir.resolve();code=Path(__file__).resolve().parent.parent
    counts=[16,16,16,16] if a.smoke else [128,128,128,128]
    starts=[16112000,16312000,16512000,16712000] if a.smoke else [14112000,14312000,14512000,14712000]
    splits={name:dict(count=n,start=seed) for name,n,seed in zip(('train','validation','screen','test'),counts,starts)}
    folders=('wrist_phase1_v1','wrist_selector_learning_v1','wrist_three_joint_pilot','wrist_multifault_pilot','payload_change_v1','src/cgx')
    files=[f for name in folders for f in (code/name).rglob('*.py')]
    assets={str(f.relative_to(asset)):sha(f) for f in asset.rglob('*') if f.is_file() and '.git' not in f.parts}
    if 'panda.xml' not in assets:raise ValueError('Missing Panda assets')
    protocol=dict(version='phase1-injected-fault-v1',smoke=a.smoke,splits=splits,
        target='All three injected damping states, including healthy; unknown is not normal',
        methods=['plan_once','adaptive'],budgets=[2,3,4,5,6],shared_probe_s=4.5,recheck_s=4.5,
        base_damping=[.75,1.35],high_damping=[3.25,5.5],balanced_fault_masks=list(range(8)),
        noise='Original nominal position 1e-4 rad / velocity 1e-3 rad/s; unchanged controller and independent resets',
        actions=[vars(x) for x in ACTIONS],probe=vars(PROBE_ACTION),repeats_per_action=6,
        model='Source-case Gaussian mixture, diagonal reset covariance; 2% between-prototype std floor; no test fitting',
        planner=dict(beam_width=2 if a.smoke else 4,scenarios=4 if a.smoke else 8,
                     objective='Expected correct fully-resolved output; entropy tie-break; common approximate joint planner',
                     limitations='Finite-source model and beam pruning; not global optimality or guaranteed superiority'),
        calibration='Separate validation halves: NLL temperature, then empirical >=95% exact accuracy among resolved with >=32 cases (smoke4). No reliability guarantee.',
        probe_gate=.98,counts_include_failures=True,physical_reset_cost='Independent reset; engineering reposition/communication excluded, 0.5s settle included',
        source_hashes={str(f.relative_to(code)):sha(f) for f in files},asset_hashes=assets,
        versions=dict(python=platform.python_version(),numpy=np.__version__,mujoco=mujoco.__version__,networkx=networkx.__version__))
    root.mkdir(parents=True,exist_ok=True)
    if (root/'protocol.json').exists():
        if json.loads((root/'protocol.json').read_text())!=json.loads(json.dumps(protocol)):raise ValueError('Changed protocol/code/environment: use a new directory')
    else:
        if any(root.iterdir()):raise ValueError('New run directory must be empty')
        save(root/'protocol.json',protocol)
    ph=sha(root/'protocol.json');plant=None
    def get(split,full=False):
        nonlocal plant
        if plant is None:plant=make_plant(asset)
        s=splits[split];return collect(root,plant,split,s['count'],s['start'],ph,full)
    if not (root/'probe-seal.json').exists():
        train=get('train');validation=get('validation');model=fit(train,1)
        calibration=calibrate(model,validation_histories(validation,False),a.smoke)
        model.save(root/'probe-model.npz');save(root/'probe-calibration.json',calibration)
        save(root/'probe-thresholds.json',fit_probe_thresholds(train))
        seal(root,'probe-seal.json',['protocol.json','train-probe.json','validation-probe.json','probe-model.npz','probe-calibration.json','probe-thresholds.json'])
    check(root,'probe-seal.json')
    if not (root/'probe-check.json').exists():
        screen=get('screen');write_gate(root,Model.load(root/'probe-model.npz'),screen,json.loads((root/'probe-thresholds.json').read_text()))
    gate=json.loads((root/'probe-check.json').read_text())
    if a.stage=='probe-check':
        print('Probe check complete. Read '+str(root/'probe-report.md'));return
    if gate['saturated'] and not a.allow_saturated:
        raise SystemExit('Probe accuracy >=98%. Sweep NOT launched. Discuss result before explicitly allowing a saturated benchmark.')
    if not (root/'phase1-seal.json').exists():
        if (root/'case-cache/test').exists():raise ValueError('Test collected before freezing')
        train=get('train',True);validation=get('validation',True)
        model=fit(train,26);calibration=calibrate(model,validation_histories(validation,True),a.smoke)
        model.save(root/'model.npz');save(root/'calibration.json',calibration)
        seal(root,'phase1-seal.json',['protocol.json','train-full.json','validation-full.json','model.npz','calibration.json','probe-thresholds.json'])
    check(root,'phase1-seal.json');model=Model.load(root/'model.npz')
    if (root/'summary.json').exists():
        print('Completed run exists: '+str(root/'report.md'));return
    test=get('test',True)
    planner=Planner(model,protocol['planner']['beam_width'],protocol['planner']['scenarios'])
    records=[];verification=[];evaldir=root/'evaluation-cache';evaldir.mkdir(exist_ok=True)
    for budget in (2,3,4,5,6):
        for method in ('plan_once','adaptive'):
            for i,r in enumerate(test):
                path=evaldir/f'{method}-{budget}-{i:06d}.json'
                if path.exists():
                    result=json.loads(path.read_text())
                    if result['seal_hash']!=sha(root/'phase1-seal.json'):raise ValueError('Evaluation resume seal mismatch')
                else:
                    source=Acquisition(r)
                    try:result=execute(model,planner,source.probe(),source,budget,method)
                    except RuntimeError as exc:
                        result=dict(states=[-1]*3,resolved=False,status='failed',error=str(exc),trace=[],acquisition_s=4.5,planning_s=0.,diagnosis_s=0.)
                    result.update(seed=r['seed'],truth=r['fault_mask'],budget=budget,method=method,seal_hash=sha(root/'phase1-seal.json'))
                    save(path,result)
                records.append(result)
                # Separate verification baseline: positives need two independent exceedances;
                # non-positive joints remain unknown, never silently normal.
                hits=np.zeros(3,dtype=int)
                for step in result['trace']:hits+=np.array(step['observation'][3:])>np.radians(1.25)
                verification.append({**result,'states':[1 if n>=2 else -1 for n in hits]})
                if (i+1)%8==0:print(f'evaluate {method} B={budget}: {i+1}/{len(test)}',flush=True)
    check(root,'phase1-seal.json')
    summary=summarize(records)
    summary.update(smoke=a.smoke,target=protocol['target'],probe_only=probe_score(model,test,json.loads((root/'probe-thresholds.json').read_text())),
        verification_baseline={f'{m}-{b}':score([r for r in verification if r['method']==m and r['budget']==b]) for m in ('plan_once','adaptive') for b in (2,3,4,5,6)},
        note='Same-distribution new cases. Threshold is validation-calibrated, not guaranteed reliability. Source-model beam planner is approximate. No early stopping in Phase 1.')
    save(root/'results.json',records);save(root/'verification-results.json',verification)
    lines=['# Phase 1：实际阻尼异常集合完整定位','',
        '技术冒烟，仅验证流程。' if a.smoke else '独立测试；训练与验证后冻结；两种策略共用诊断器。',
        '正常案例属于有效目标；只有三个状态全部正确且无未确定才算成功。',
        '概率推断不等于两次性能超标；后者单列为辅助基线。','',
        '|方法|复测次数|完整正确数|覆盖率|采集秒|规划秒|诊断秒|','|---|---:|---:|---:|---:|---:|---:|']
    for s in summary['summaries']:
        lines.append(f"|{s['method']}|{s['budget']}|{s['correct']}/{s['n']}|{s['complete_coverage']:.1%}|{s['mean_acquisition_s']:.2f}|{s['mean_planning_s']:.4f}|{s['mean_diagnosis_s']:.4f}|")
    lines+=['',f"同批测试仅粗测：共用诊断器{summary['probe_only']['shared_diagnoser']['correct']}/{len(test)}；简单阈值基线{summary['probe_only']['threshold_baseline']['correct']}/{len(test)}。",
            '准确率图使用Wilson区间；差值图使用按案例配对bootstrap区间。图中无显著差异不能证明两种策略完全等价。']
    (root/'report.md').write_text('\n'.join(lines)+'\n')
    plots(summary,root);save(root/'summary.json',summary)
    print('Completed '+str(root/'report.md'))

if __name__=='__main__':main()
