"""CLI: init -> collect train -> fit -> collect/evaluate validation -> seal -> test."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
import time
from .core import Model, fit, units, COST, BASELINE
from .evaluation import METHODS, evaluate_row, summarize

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ASSET_COMMIT = '370c43965323c0944b433b202aac5058b5f907a9'
SEEDS = {'train': 2812000, 'validation': 2912000, 'test': 3012000}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, data):
    path = Path(path)
    # Never overwrite a completed artifact or leave a partial success file.
    if path.exists():
        raise FileExistsError(path)
    temporary = path.with_suffix(path.suffix+'.pending')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))
    path.hardlink_to(temporary)
    temporary.unlink()


def load(path):
    return json.loads(Path(path).read_text())


def software():
    files = [*HERE.glob('*.py'), * (ROOT/'wrist_module_recheck_v1').glob('*.py'),
             *(ROOT/'payload_change_v1').glob('*.py'), *(ROOT/'src/cgx').rglob('*.py')]
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(files)}


def versions():
    return {'python': platform.python_version(), **{p: importlib.metadata.version(p) for p in ('numpy','mujoco','networkx')}}


def asset_manifest(asset):
    asset = Path(asset)
    if not (asset/'panda.xml').is_file():
        raise FileNotFoundError('Pass --asset-dir containing panda.xml and assets/')
    return {str(p.relative_to(asset)): digest(p) for p in sorted(asset.rglob('*')) if p.is_file()}


def init(args):
    if args.run_root.exists() and any(args.run_root.iterdir()):
        raise ValueError('init needs a new/empty output directory')
    if not .5 < args.threshold <= 1:
        raise ValueError('Threshold must be in (0.5, 1]')
    for b in args.budgets:
        units(b)
    if min(args.train_cases, args.validation_cases, args.test_cases) < 1:
        raise ValueError('Every split must be nonempty')
    if max(args.train_cases,args.validation_cases,args.test_cases) >= 100000:
        raise ValueError('Split would overlap the next seed range')
    if args.repeats < max((units(b)-BASELINE)//min(COST.values()) for b in args.budgets):
        raise ValueError('Need enough bank repeats for every feasible action sequence')
    asset = args.asset_dir.resolve()
    if not args.allow_unverified_asset:
        import subprocess
        head = subprocess.check_output(['git', '-C', str(asset), 'rev-parse', 'HEAD'], text=True).strip()
        dirty = subprocess.check_output(['git', '-C', str(asset), 'status', '--porcelain', '--', '.'], text=True).strip()
        if head != ASSET_COMMIT or dirty:
            raise ValueError('Asset must match pinned clean commit; explicit override records unverified status')
    args.run_root.mkdir(parents=True, exist_ok=True)
    config = {'protocol': 'wrist-full-damping-diagnosis-v1', 'technical_smoke': args.smoke,
              'asset_dir': str(asset), 'asset_commit_expected': ASSET_COMMIT,
              'asset_verified': not args.allow_unverified_asset,
              'asset_sha256': asset_manifest(asset), 'source_sha256': software(), 'versions': versions(),
              'splits': {s: {'start': SEEDS[s], 'count': n} for s,n in zip(SEEDS, (args.train_cases,args.validation_cases,args.test_cases))},
              'repeats': args.repeats, 'budgets_s': args.budgets, 'threshold': args.threshold,
              'methods': args.methods, 'smoothing': .25,
              'planner': {'seconds_penalty': args.seconds_penalty, 'max_nodes': args.max_nodes, 'timeout': args.timeout},
              'confidence_claim': 'nominal posterior threshold; not a calibrated error guarantee',
              'objective': 'expected correct confident full-state declaration minus seconds_penalty * acquisition_seconds',
              'class_prior': [.12,.42,.42,.04], 'base_damping': [.75,1.35], 'high_damping': [3.25,5.5]}
    write(args.run_root/'protocol.json', config)


def checked(root):
    c = load(root/'protocol.json')
    if c['source_sha256'] != software() or c['versions'] != versions():
        raise ValueError('Source or environment changed; use a new run root')
    if c['asset_sha256'] != asset_manifest(c['asset_dir']):
        raise ValueError('Asset files changed')
    return c


def read_bank(root, split, config):
    artifact = load(root/f'{split}-bank.json')
    if artifact['protocol_sha256'] != digest(root/'protocol.json') or artifact['split'] != split:
        raise ValueError('Bank provenance mismatch')
    rows = artifact['rows']
    spec = config['splits'][split]
    if [r['seed'] for r in rows] != list(range(spec['start'],spec['start']+spec['count'])):
        raise ValueError('Incomplete/mismatched split')
    return rows


def verify_model(root):
    model = load(root/'model.json')
    if model['train_sha256'] != digest(root/'train-bank.json') or model['protocol_sha256'] != digest(root/'protocol.json'):
        raise ValueError('Model provenance mismatch')
    return Model.from_dict(model['model'])


def verify_seal(root):
    seal = load(root/'seal.json')
    for name, value in seal['files'].items():
        if digest(root/name) != value:
            raise ValueError('Frozen artifact changed: '+name)


def collect(root, split, c):
    if split == 'test':
        verify_seal(root)
    from .physical import Collector
    target = root/f'{split}-bank.json'
    if target.exists():
        raise FileExistsError(target)
    collector = Collector(c['asset_dir'])
    spec = c['splits'][split]
    rows = []
    # Append-only checkpoint: completed cases survive interruptions.
    progress = root/f'{split}-progress.jsonl'
    if progress.exists():
        for line in progress.read_text().splitlines():
            rows.append(json.loads(line))
        if [r['seed'] for r in rows] != list(range(spec['start'],spec['start']+len(rows))):
            raise ValueError('Progress sequence mismatch')
    for seed in range(spec['start']+len(rows), spec['start']+spec['count']):
        row = collector.case(seed, split, c['repeats'], root/'raw'/split/str(seed))
        with progress.open('a') as f:
            f.write(json.dumps(row, allow_nan=False)+'\n')
            f.flush()
        rows.append(row)
        print(f'{split}: {len(rows)}/{spec["count"]}; failed={bool(row["failed"])}', flush=True)
    write(target, {'protocol_sha256': digest(root/'protocol.json'), 'split': split, 'rows': rows,
                   'physical_bank_seconds': sum(r['physical_bank_seconds'] for r in rows),
                   'raw_sha256': {str(p.relative_to(root)): digest(p) for p in sorted((root/'raw'/split).rglob('*.npz'))}})


def evaluate(root, split, c):
    if split not in ('validation','test'):
        raise ValueError('Evaluate validation or test only')
    if split == 'test':
        verify_seal(root)
    model = verify_model(root)
    bank = read_bank(root, split, c)
    cases, summaries = [], []
    for budget in c['budgets_s']:
        for method in c['methods']:
            started = time.perf_counter()
            part = [evaluate_row(model,r,method,budget,c['threshold'],c['planner']) for r in bank]
            cases.extend(part)
            summary = {'method': method, 'budget_s': budget, **summarize(part)}
            summaries.append(summary)
            print(f'{split} {method} B={budget}: correct={summary["correct_full_state_rate"]:.3f}, coverage={summary["coverage"]:.3f}, wall={time.perf_counter()-started:.1f}s',flush=True)
    write(root/f'{split}-results.json', {'protocol_sha256': digest(root/'protocol.json'),
            'model_sha256': digest(root/'model.json'), 'bank_sha256': digest(root/f'{split}-bank.json'),
            'technical_smoke': c['technical_smoke'], 'cases': cases, 'summaries': summaries})
    with (root/f'{split}-summary.csv').open('x', newline='') as f:
        fields = ['method','budget_s','n','coverage','correct_full_state_rate','wrong_declaration_rate','abstention_rate','accuracy_given_declaration','mean_acquisition_s','mean_planning_s','mean_serial_s']
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader(); writer.writerows(summaries)
    lines = ['# 腕部完整阻尼诊断结果', '',
             '**技术冒烟测试：不能作为研究结论。**' if c['technical_smoke'] else '独立物理案例评估；阈值不构成可靠性保证。', '',
             f'停止阈值：{c["threshold"]}。所有状态包括正常及双异常，未确定和失败保留在分母。', '',
             '| 方法 | 预算秒 | 完整正确率 | 输出覆盖率 | 错误输出率 | 平均采集秒 | 平均规划秒 |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for s in summaries:
        lines.append(f'| {s["method"]} | {s["budget_s"]} | {s["correct_full_state_rate"]:.1%} | {s["coverage"]:.1%} | {s["wrong_declaration_rate"]:.1%} | {s["mean_acquisition_s"]:.2f} | {s["mean_planning_s"]:.4f} |')
    lines += ['', '完整混淆矩阵、置信度可靠性分箱、条件正确率 Wilson 区间、逐步后验和搜索失败见 results.json。',
              'fixed 为预先固定采集顺序、允许共用置信度早停的对照。exact 仅指拟合的有限概率模型；搜索超限记为未确定，不冒称最优。',
              'rule 保留旧探测/选轴/重复采集顺序，但换用新诊断终点，因此不是旧论文结果的复现。']
    (root/f'{split}-report.md').write_text('\n'.join(lines)+'\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['init','collect','fit','evaluate','seal','reference'])
    p.add_argument('--run-root', type=Path, required=True)
    p.add_argument('--asset-dir', type=Path)
    p.add_argument('--split', choices=list(SEEDS), default='train')
    p.add_argument('--train-cases', type=int, default=128)
    p.add_argument('--validation-cases', type=int, default=128)
    p.add_argument('--test-cases', type=int, default=320)
    p.add_argument('--repeats', type=int, default=8)
    p.add_argument('--budgets', type=float, nargs='+', default=[13.5,20.])
    p.add_argument('--threshold', type=float, default=.95)
    p.add_argument('--seconds-penalty', type=float, default=.001)
    p.add_argument('--max-nodes', type=int, default=200000)
    p.add_argument('--timeout', type=float, default=10.)
    p.add_argument('--methods', nargs='+', choices=METHODS, default=['rule','fixed','greedy_ig','greedy_confirmation','depth2'])
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--allow-unverified-asset', action='store_true')
    args = p.parse_args()
    root = args.run_root.resolve()
    # Raw trajectories/checkpoints belong outside the source checkout.
    if root == ROOT or ROOT in root.parents:
        p.error('Use an external run root, not a directory inside the source checkout')
    args.run_root = root
    if args.stage == 'init':
        if args.asset_dir is None:
            p.error('init requires --asset-dir')
        init(args)
        return
    c = checked(root)
    if args.stage == 'collect':
        collect(root,args.split,c)
    elif args.stage == 'fit':
        if (root/'seal.json').exists() or (root/'test-bank.json').exists():
            raise ValueError('Cannot fit after seal/test')
        model = fit(read_bank(root,'train',c),c['smoothing'])
        write(root/'model.json', {'protocol_sha256':digest(root/'protocol.json'),
              'train_sha256':digest(root/'train-bank.json'), 'model':model.to_dict()})
    elif args.stage == 'evaluate':
        evaluate(root,args.split,c)
    elif args.stage == 'reference':
        from .planning import Planner, PlanningLimit
        model = verify_model(root)
        results = []
        for budget in c['budgets_s']:
            item = {'budget_s': budget, 'scope': 'fitted finite model only'}
            for method in ('fixed', 'exact'):
                planner = Planner(model, c['threshold'], **c['planner'])
                start = time.perf_counter()
                try:
                    value, choice = planner.fixed(model.prior, units(budget)-BASELINE) if method == 'fixed' else planner.adaptive(model.prior, units(budget)-BASELINE)
                    item[method] = {'status':'complete', 'value':value, 'choice':choice}
                except PlanningLimit as exc:
                    item[method] = {'status':'search_limit', 'value':None, 'reason':str(exc)}
                item[method]['planning_s'] = time.perf_counter()-start
                item[method]['nodes'] = planner.nodes
            item['adaptivity_gap'] = item['exact']['value']-item['fixed']['value'] if all(item[m]['value'] is not None for m in ('fixed','exact')) else None
            results.append(item)
        write(root/'finite-reference.json', {'model_sha256':digest(root/'model.json'),'results':results})
    else:
        verify_model(root)
        validation = load(root/'validation-results.json')
        if validation['protocol_sha256'] != digest(root/'protocol.json') or validation['model_sha256'] != digest(root/'model.json') or validation['bank_sha256'] != digest(root/'validation-bank.json'):
            raise ValueError('Validation provenance mismatch')
        if (root/'test-progress.jsonl').exists():
            raise ValueError('Test already started before sealing')
        names = ('protocol.json','model.json','train-bank.json','validation-bank.json','validation-results.json')
        write(root/'seal.json', {'files':{n:digest(root/n) for n in names},
                               'confidence_is_calibrated':False,
                               'note':'Validation records reliability; no automatic accuracy guarantee or threshold tuning.'})


if __name__ == '__main__':
    main()
