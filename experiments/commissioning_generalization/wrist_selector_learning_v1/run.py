"""Fresh CPU-only experiment. Existing physical experiments remain untouched."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
import time
import joblib
import numpy as np
import sklearn
import scipy
import mujoco
import networkx
from .selection import Selector
from .learning import fit_models,evaluate,summarize,METHODS,model_set
from .physical import make_plant,qualify,collect,atomic_json,ACTIONS,PROBE_ACTION
from wrist_find_all_v1.core import read_bank_row,best_fixed_pair,targets
from wrist_find_all_v1.audit import ceiling


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def save(path,data):atomic_json(path,data)

def check_seal(root):
    seal=json.loads((root/'seal.json').read_text())
    for name,value in seal['files'].items():
        if sha(root/name)!=value:raise ValueError('Frozen file changed: '+name)
    return seal

def seal_files(root):
    names=['protocol.json','qualification.json','train.jsonl','validation.jsonl',
           'models/selector.joblib','models/fit.json','validation-results.json','validation-summary.json']
    return {name:sha(root/name) for name in names}

def oracle_summary(rows):
    data=[read_bank_row(r) for r in rows]
    feasible=sum(d is not None and ceiling(d['masks'])['feasible'] for d in data)
    pair=best_fixed_pair(data,'all')
    count=sum(d is not None and bool(targets(d['masks'])) and d['masks'][pair[0]][0]&d['masks'][pair[1]][1]==targets(d['masks']) for d in data)
    return dict(per_case_ceiling=feasible,hindsight_fixed_complete=count,hindsight_fixed_pair=pair,
                note='Evaluator-only test-bank references. Not learned policies or theoretical physics optima.')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--asset-dir',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--smoke',action='store_true',help='Separate small technical run; not a research result')
    a=parser.parse_args();a.out=a.out.resolve();a.asset_dir=a.asset_dir.resolve()
    counts=[32,16,32] if a.smoke else [512,128,256]
    starts=[11112000,11312000,11512000] if a.smoke else [9112000,9312000,9512000]
    code_root=Path(__file__).resolve().parent.parent
    folders=['wrist_selector_learning_v1','wrist_multifault_pilot','wrist_three_joint_pilot','wrist_find_all_v1','payload_change_v1','src/cgx']
    sources=[f for name in folders for f in (code_root/name).rglob('*.py')]
    assets={str(f.relative_to(a.asset_dir)):sha(f) for f in a.asset_dir.rglob('*') if f.is_file() and '.git' not in f.parts}
    if 'panda.xml' not in assets:raise ValueError('Missing Panda asset directory')
    protocol=dict(version='selector-learning-v1',smoke=a.smoke,splits={s:dict(count=n,start=seed) for s,n,seed in zip(('train','validation','test'),counts,starts)},
        target='Find all joints confirmable in original 25-profile/two-reset-slot bank',
        cap_s=13.5,tolerance_deg=1.25,base_damping=[.75,1.35],high_damping=[3.25,5.5],
        family='Balanced eight masks; nominal original noise; independent resets',
        probe=vars(PROBE_ACTION),actions=[vars(p) for p in ACTIONS],candidate_pairs=625,
        methods=METHODS,primary_method='random_forest',primary_comparison='random_forest vs raw; full success over all cases',
        reward='1 iff nonempty target and both recorded tests confirm every target joint; otherwise 0',
        feature='3 source-normalized probe slopes + public pair descriptors + slope/amplitude interactions; 27 dimensions',
        validation='Tune hand-rule ratio among .35/.5/.65/.8 only. All other hyperparameters predeclared; no test tuning.',
        stop='Two rechecks always executed; no inference-only confirmation or confidence early-stop',
        model_config={name:model.get_params() for name,model in model_set(a.smoke).items()},
        source_hashes={str(f.relative_to(code_root)):sha(f) for f in sources},asset_hashes=assets,
        versions={m.__name__:m.__version__ for m in (np,sklearn,scipy,mujoco,networkx)},python=platform.python_version())
    a.out.mkdir(parents=True,exist_ok=True);protocol_path=a.out/'protocol.json'
    if protocol_path.exists():
        if json.loads(protocol_path.read_text())!=json.loads(json.dumps(protocol)):
            raise ValueError('Code/environment/protocol changed; use a new run directory')
    else:
        if any(a.out.iterdir()):raise ValueError('New run directory must be empty')
        save(protocol_path,protocol)
    if (a.out/'test-summary.json').exists():
        check_seal(a.out)
        print('Completed run already exists; no files changed: '+str(a.out/'report.md'));return
    plant=make_plant(a.asset_dir)
    qpath=a.out/'qualification.json'
    if not qpath.exists():save(qpath,qualify(plant))
    q=json.loads(qpath.read_text())
    ph=sha(protocol_path)
    if (a.out/'seal.json').exists():
        check_seal(a.out)
        # Only load locally-created artifacts after their frozen hashes are verified.
        selector=joblib.load(a.out/'models/selector.joblib')
    else:
        if (a.out/'test.jsonl').exists() or (a.out/'case-cache/test').exists():
            raise ValueError('Test collection before sealing is forbidden')
        train=collect(plant,a.out,'train',counts[0],starts[0],ph)
        validation=collect(plant,a.out,'validation',counts[1],starts[1],ph)
        selector=fit_models(train,validation,[vars(p) for p in ACTIONS],q,a.out/'models',a.smoke)
        val_results=evaluate(selector,validation)
        save(a.out/'validation-results.json',val_results)
        save(a.out/'validation-summary.json',summarize(val_results))
        save(a.out/'seal.json',dict(files=seal_files(a.out),primary='random_forest',note='Written before collecting test cases'))
    check_seal(a.out)
    test=collect(plant,a.out,'test',counts[2],starts[2],ph)
    results=evaluate(selector,test)
    summary=dict(smoke=a.smoke,n=len(test),budget_s=13.5,primary='random_forest',
        summaries=summarize(results),references=oracle_summary(test),seal_sha256=sha(a.out/'seal.json'),
        test_bank_sha256=sha(a.out/'test.jsonl'),
        note='Same distribution, fresh cases; not cross-system generalization. Empty targets not credited. Failures retained. No calibrated probabilities claimed.')
    check_seal(a.out)
    save(a.out/'test-results.json',results)
    lines=['# 新选择器：三关节找全实验','',
        '技术冒烟测试，不用于研究结论。' if a.smoke else '独立测试案例；模型在测试采集前冻结。',
        '预算13.5秒；同一关节两次RMS > 1.25°；空目标不算成功，失败保留分母。',
        'fixed_train由训练集确定，不是测试集事后最佳fixed。随机森林为预定主要比较方法。','',
        '|方法|找全数/全部|非空目标找全率|相比旧规则新增成功|相比旧规则丢失成功|平均选择秒|',
        '|---|---:|---:|---:|---:|---:|']
    for s in summary['summaries']:
        rate='NA' if s['complete_given_nonempty'] is None else format(s['complete_given_nonempty'],'.1%')
        timing='NA' if s['mean_planning_s'] is None else format(s['mean_planning_s'],'.6f')
        lines.append(f"|{s['method']}|{s['complete']}/{s['n']}|{rate}|{s['wins_vs_raw']}|{s['losses_vs_raw']}|{timing}|")
    ref=summary['references']
    lines+=['',f"事后参考：最佳全体共用fixed找全{ref['hindsight_fixed_complete']}/{len(test)}；逐案例结果库上限{ref['per_case_ceiling']}/{len(test)}。",
        '所有正常执行路径采集时间均为13.5秒，本轮不声称节约采集预算；建库耗时与单策略采集时间分开。']
    (a.out/'report.md').write_text('\n'.join(lines)+'\n')
    # Summary is the completion marker, written last.
    save(a.out/'test-summary.json',summary)
    print('Completed: '+str(a.out/'report.md'),flush=True)

if __name__=='__main__':main()
