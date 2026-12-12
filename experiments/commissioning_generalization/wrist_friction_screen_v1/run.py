"""Four predeclared unknown dry-friction ranges; original damping and probe; optional followup screen."""
import argparse
import json
from pathlib import Path
import platform
import numpy as np
import mujoco
import networkx
import joblib
import sklearn
from .baseline import fit_forest
from .data import BANDS,RANGES,key,PROBE_ACTION,collect,project,make_plant,ACTIONS
from .analysis import screen,plot_screen,validation_histories,choose_fixed_validation,followup_analysis
from wrist_phase1_v1.model import fit,calibrate,Model
from wrist_phase1_v1.data import fit_probe_thresholds,validation_histories as probe_histories
from wrist_phase1_v1.run import sha,save,seal,check


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--asset-dir',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--stage',choices=['screen','followup'],default='screen');p.add_argument('--smoke',action='store_true')
    a=p.parse_args();root=a.out.resolve();asset=a.asset_dir.resolve();code=Path(__file__).resolve().parent.parent
    count=16 if a.smoke else 128
    starts=[28112000,28312000,28512000,28712000] if a.smoke else [26112000,26312000,26512000,26712000]
    splits={name:dict(count=count,start=start) for name,start in zip(('train','validation','screen','confirmation'),starts)}
    folders=('wrist_friction_screen_v1','wrist_probe_duration_v1','wrist_phase1_v1','wrist_selector_learning_v1','wrist_three_joint_pilot','wrist_multifault_pilot','payload_change_v1','src/cgx')
    sources=[f for name in folders for f in (code/name).rglob('*.py')]
    assets={str(f.relative_to(asset)):sha(f) for f in asset.rglob('*') if f.is_file() and '.git' not in f.parts}
    if 'panda.xml' not in assets:raise ValueError('Missing Panda assets')
    protocol=dict(version='unknown-dry-friction-screen-v1',smoke=a.smoke,splits=splits,
        target='Exact injected high-damping set of J5/J6/J7, including healthy; unknown is not normal',
        bands={b:[0.,RANGES[b]] for b in BANDS},probe=vars(PROBE_ACTION),
        baseline_s=2.,settle_s=.5,recheck_s=4.5,actions=[vars(x) for x in ACTIONS],
        base_damping=[.75,1.35],high_damping=[3.25,5.5],friction_units='N m',friction_model='MuJoCo load-independent joint dry frictionloss; sensitivity ranges, not measured Panda friction',noise='Original nominal noise and controller unchanged',
        repetitions=6,pairing='Same masks and damping across bands; independent label-blind nuisance stream with matched friction quantiles; same friction within each case for baseline/probe/all rechecks; independent sensor noise per band/repetition; no physical observation reuse across bands.',
        model='Unchanged Phase-1 source-case Gaussian model and held-out calibration, fitted separately per friction band, plus training-only 300-tree RF on six observed features; Gaussian forced classification also audited',
        saturation_threshold=.98,eligibility='All calibrated/forced-Gaussian/threshold/RF probe scores below 98% and no physical probe failures',
        followup='Optional probe+one 4.5s recheck across 25 candidates; fixed choice selected on validation, tested on fresh confirmation cases',
        scope='Scenario screening, not Plan-Once/Adaptive comparison; original complete probe motion preserved; independent reset engineering costs not included',
        source_hashes={str(f.relative_to(code)):sha(f) for f in sources},asset_hashes=assets,
        versions=dict(python=platform.python_version(),numpy=np.__version__,mujoco=mujoco.__version__,networkx=networkx.__version__,sklearn=sklearn.__version__,joblib=joblib.__version__))
    root.mkdir(parents=True,exist_ok=True)
    if (root/'protocol.json').exists():
        if json.loads((root/'protocol.json').read_text())!=json.loads(json.dumps(protocol)):raise ValueError('Changed protocol/code/environment: use new run directory')
    else:
        if any(root.iterdir()):raise ValueError('New run directory must be empty')
        save(root/'protocol.json',protocol)
    ph=sha(root/'protocol.json');plant=None
    def get(split,full=False):
        nonlocal plant
        if plant is None:plant=make_plant(asset)
        s=splits[split];return collect(root,plant,split,s['count'],s['start'],ph,full)
    modeldir=root/'probe-models';modeldir.mkdir(exist_ok=True)
    if not (root/'screen-model-seal.json').exists():
        if (root/'case-cache/screen').exists():raise ValueError('Screen data before freezing source models')
        train=get('train');val=get('validation');files=['protocol.json','train-probes.json','validation-probes.json']
        for band in BANDS:
            name=key(band);tr=project(train,band);va=project(val,band)
            model=fit(tr,1);cal=calibrate(model,probe_histories(va,False),a.smoke)
            model.save(modeldir/(name+'.npz'))
            joblib.dump(fit_forest(tr),modeldir/(name+'.joblib'))
            save(modeldir/(name+'.json'),dict(calibration=cal,thresholds=fit_probe_thresholds(tr)))
            files.extend(['probe-models/'+name+'.npz','probe-models/'+name+'.json','probe-models/'+name+'.joblib'])
        seal(root,'screen-model-seal.json',files)
    check(root,'screen-model-seal.json')
    if not (root/'screen-result-seal.json').exists():
        rows=get('screen');results=[]
        for band in BANDS:
            name=key(band);model=Model.load(modeldir/(name+'.npz'))
            thresholds=json.loads((modeldir/(name+'.json')).read_text())['thresholds']
            results.append(screen(model,project(rows,band),thresholds,band,joblib.load(modeldir/(name+'.joblib'))))
        summary=dict(smoke=a.smoke,results=results,eligible_bands=[r['band'] for r in results if r['eligible_followup']],
            note='Independent screening cases, not final adaptive-policy evaluation. Six replicas per case do not multiply independent sample count.')
        lines=['# 四档未知干摩擦筛选','', '技术冒烟结果，不用于研究结论。' if a.smoke else '独立筛查集，诊断器及阈值在筛查前冻结。',
            '真值：实际注入高阻尼的关节集合，包含正常。阻尼范围保持原设置；只增加未知干摩擦。粗测固定2.5秒。','',
            '|档位|摩擦范围 N·m|初始总成本秒|概率诊断正确|强制分类正确|简单阈值正确|随机森林正确|未确定|失败|可进一步检查|',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for r in results:
            d=r['diagnoser'];b=r['threshold_baseline']
            lines.append(f"|{r['band']}|{0}—{r['friction_max_nm']}|{r['initial_cost_s']}|{d['correct']}/{d['n']}|{r['forced_probe_correct']}/{d['n']}|{b['correct']}/{b['n']}|{r['forest_baseline']['correct']}/{d['n']}|{d['unresolved']}|{d['failures']}|{'是' if r['eligible_followup'] else '否：'+r['reason']}|")
        lines+=['','任一粗测基线（含概率模型强制分类）达到98%即判为近饱和；物理失败不能作为信息不足的证据。随机森林只接收已采集的六个统计指标，六次重复不算六个独立案例。',
                '还没有运行Plan-Once与Adaptive比较。后续只检查复测能否补充信息；不能把事后最佳动作当成可部署策略。']
        (root/'screen-report.md').write_text('\n'.join(lines)+'\n');plot_screen(results,root)
        save(root/'screen-summary.json',summary)
        seal(root,'screen-result-seal.json',['screen-summary.json','screen-probes.json','screen-model-seal.json'])
    check(root,'screen-result-seal.json')
    summary=json.loads((root/'screen-summary.json').read_text())
    if a.stage=='screen':print('Screen complete: '+str(root/'screen-report.md'));return
    eligible=summary['eligible_bands']
    if not eligible:
        print('All conditions saturated or physically invalid. No followup bank generated; do not silently change friction ranges.');return
    followdir=root/'followup-models';followdir.mkdir(exist_ok=True)
    if not (root/'followup-seal.json').exists():
        if (root/'case-cache/confirmation').exists():raise ValueError('Confirmation cases collected before freezing')
        train=get('train',eligible);val=get('validation',eligible)
        files=['protocol.json','screen-summary.json','train-full.json','validation-full.json']
        for band in eligible:
            name=key(band);tr=project(train,band);va=project(val,band)
            model=fit(tr,26);cal=calibrate(model,validation_histories(va),a.smoke)
            fixed=choose_fixed_validation(model,va,band)
            model.save(followdir/(name+'.npz'));save(followdir/(name+'.json'),dict(calibration=cal,fixed_action=fixed))
            files.extend(['followup-models/'+name+'.npz','followup-models/'+name+'.json'])
        seal(root,'followup-seal.json',files)
    check(root,'followup-seal.json')
    if (root/'followup-summary.json').exists():print('Followup already complete');return
    rows=get('confirmation',eligible);results=[]
    for band in eligible:
        name=key(band);model=Model.load(followdir/(name+'.npz'))
        fixed=json.loads((followdir/(name+'.json')).read_text())['fixed_action']
        results.append(followup_analysis(model,project(rows,band),band,fixed,[x.name for x in ACTIONS]))
    check(root,'followup-seal.json')
    lines=['# 未知干摩擦：复测能否补充信息','',
           '独立确认集，模型和固定动作在确认集采集前冻结；同一最终诊断器比较复测前后。',
           '候选动作事后上限不是在线算法，不证明自适应一定获益。','',
           '|摩擦档位|仅粗测正确|验证集选定动作后正确|新增正确|丢失正确|事后最佳固定动作|事后逐案例上限|',
           '|---|---:|---:|---:|---:|---:|---:|']
    for r in results:
        lines.append(f"|{r['band']}|{r['probe']['correct']}|{r['fixed_followup']['correct']}|{r['wins']}|{r['losses']}|{r['hindsight_best_fixed_correct']}|{r['hindsight_per_case_correct']}|")
    for r in results:
        lines.append('')
        lines.append(f"摩擦档位{r['band']}：存在某项复测可恢复的粗测错误{r['recoverable_probe_errors']}例；逐案例事后选择比最佳共用动作多正确{r['per_case_advantage_over_best_fixed']}例。")
        if r['common_recovery_actions_applicable']:
            lines.append('可恢复全部上述错误的共同动作：'+(', '.join(r['common_recovery_actions']) or '没有；但这只是有限样本中的互补性线索。'))
    (root/'followup-report.md').write_text('\n'.join(lines)+'\n')
    save(root/'followup-summary.json',dict(smoke=a.smoke,results=results,input_hashes={name:sha(root/name) for name in ('confirmation-full.json','followup-seal.json','protocol.json')},
        note='Exploratory scenario screen with an independent confirmation split. No actual learned adaptive acquisition policy evaluated here.'))
    print('Followup screen complete: '+str(root/'followup-report.md'))

if __name__=='__main__':main()
