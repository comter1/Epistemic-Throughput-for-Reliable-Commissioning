"""Generate and compare paired physical runs after a known wrist module replacement."""

import argparse
import csv
import fcntl
import json
import math
import os
import platform
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np
import scipy
from scipy.stats import beta

from cgx.env import system
from payload_change_v1 import physics
from payload_change_v1.storage import file_hash, write_json

from .wrist import B0, BASELINE, CAP, LOW_PROBE, PROBE, PROFILES, VERIFY, Plant


HERE = Path(__file__).resolve().parent
SPLITS = {'discovery': (812000, 32), 'holdout': (912000, 320), 'replication': (1012000, 192)}
TOLERANCE_DEG = 1.25
TARGET_PP = 20.
PHYSICAL_BASIS = {'old_damping': [1., 1.], 'post_change_base_range': [.75, 1.35],
                  'post_change_high_range': [3.25, 5.5], 'high_neither_probability': .12,
                  'high_both_probability': .04, 'high_each_probability': .42,
                  'damping_units': 'Nm per rad/s'}
NAMES = tuple(p.name for p in PROFILES)
PLANT = None
AXIAL = (NAMES.index('fast_000'), NAMES.index('fast_090'))


def seal(run_root, asset_dir):
    assets = [asset_dir / 'panda.xml', *sorted((asset_dir / 'assets').glob('*.obj'))]
    protocol = {
        'public_change': 'same replacement wrist module for every case',
        'model': 'Panda in MuJoCo using the existing nominal computed-torque controller',
        'basis': PHYSICAL_BASIS, 'target_success_lift_pp': TARGET_PP,
        'contract': ('repeat the selected recheck on an independent reset and exceed the full '
                     '4-second RMS tracking tolerance on the same wrist axis on both runs'),
        'tolerance_degrees': TOLERANCE_DEG, 'primary_simulated_time_cap_s': CAP,
        'b0_s': BASELINE, 'probe_s': PROBE, 'one_verify_s': VERIFY,
        'splits': SPLITS, 'same_probe_paid_in_primary_pair': True,
        'fixed_profiles': NAMES,
        'policy': 'choose the full-speed axial profile with larger low-speed velocity/error slope',
        'masked_control': 'same costs and acceptance rule, select the best fixed profile from discovery',
        'lower_bound': ('minimum over fixed profiles of a paired lift lower bound formed by '
                        'subtracting Clopper-Pearson 97.5% upper loss probability from '
                        'Clopper-Pearson 97.5% lower win probability'),
        'versions': {'python': platform.python_version(), 'mujoco': mujoco.__version__,
                     'numpy': np.__version__, 'scipy': scipy.__version__},
        'source_sha256': {
            'wrist.py': file_hash(HERE / 'wrist.py'),
            'screen.py': file_hash(HERE / 'screen.py'),
            'payload_change_v1/physics.py': file_hash(physics.__file__),
            'cgx/env/system.py': file_hash(system.__file__),
        },
        'asset_sha256': {str(path.relative_to(asset_dir)): file_hash(path) for path in assets},
    }
    path = run_root / 'frozen-protocol.json'
    with (run_root / 'frozen-protocol.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            if json.loads(path.read_text()) != json.loads(json.dumps(protocol)):
                raise RuntimeError('The frozen design differs from the current source, assets or environment')
        else:
            if any((run_root / f'{split}.jsonl').exists() for split in ('holdout', 'replication')):
                raise RuntimeError('Freeze the design before any held-out simulations are run')
            write_json(path, protocol)


def init_plant(asset_dir):
    global PLANT
    # Each CLI process constructs one plant using the same asset as its nominal controller.
    physics.ASSET = asset_dir
    PLANT = Plant()


def observations(result):
    return {key: result[key] for key in ('rms_rad', 'active_rms_rad', 'contact_ticks',
                                         'saturation_ticks', 'physical_seconds')}


def load_case(seed):
    rng = np.random.default_rng(seed)
    each = PHYSICAL_BASIS['high_each_probability']
    family = int(rng.choice(4, p=[PHYSICAL_BASIS['high_neither_probability'], each, each,
                                 PHYSICAL_BASIS['high_both_probability']]))
    damping = rng.uniform(*PHYSICAL_BASIS['post_change_base_range'], size=2)
    high_axes = () if family == 0 else ((0, 1) if family == 3 else (family - 1,))
    for axis in high_axes:
        damping[axis] = rng.uniform(*PHYSICAL_BASIS['post_change_high_range'])
    seeds = [int(x) for x in rng.integers(1, 2**31 - 1, size=6)]
    assert len(set(seeds)) == len(seeds)
    initial = PLANT.run(damping, B0, seeds[0])
    old_initial = PLANT.run(PHYSICAL_BASIS['old_damping'], B0, seeds[0])
    shift = float(np.max(np.abs(initial['trace'] - old_initial['trace'])))
    scale = np.tile([1e4] * 7 + [1e3] * 7 + [1e2] * 7 + [1e4] * 7, (len(initial['trace']), 1))
    identical = bool(np.array_equal(np.rint(initial['trace'] * scale), np.rint(old_initial['trace'] * scale)))
    probe = PLANT.run(damping, LOW_PROBE, seeds[1])
    runs = [[observations(PLANT.run(damping, profile, reset_seed)) for reset_seed in seeds[2:4]]
            for profile in PROFILES]
    return {'seed': seed, 'family': family, 'damping': damping.tolist(), 'reset_seeds': seeds,
            'b0_record_equal': identical, 'max_b0_state_difference': shift,
            'b0_seconds': initial['physical_seconds'], 'probe_seconds': probe['physical_seconds'],
            'probe_lag': probe['slope'], 'probe_rms_rad': probe['rms_rad'],
            'probe_contact': probe['contact_ticks'], 'rechecks': runs}


def generate(run_root, asset_dir, split, workers):
    if split != 'discovery':
        seal(run_root, asset_dir)
    start, n = SPLITS[split]
    path = run_root / f'{split}.jsonl'
    if path.exists():
        raise FileExistsError(path)
    with TemporaryDirectory(prefix=f'.{split}-', dir=run_root) as temporary:
        pending = Path(temporary) / path.name
        with ProcessPoolExecutor(max_workers=workers, initializer=init_plant,
                                 initargs=(asset_dir,)) as pool, pending.open('x') as output:
            for index, row in enumerate(pool.map(load_case, range(start, start + n)), 1):
                output.write(json.dumps(row, separators=(',', ':'), allow_nan=False) + '\n')
                if index % 20 == 0 or index == n:
                    print(f'{split} {index}/{n} paired cases', flush=True)
        # Publish only a complete split and preserve any existing result.
        path.hardlink_to(pending)


def read(run_root, split):
    with (run_root / f'{split}.jsonl').open() as stream:
        rows = [json.loads(line) for line in stream]
    first, count = SPLITS[split]
    assert [row['seed'] for row in rows] == list(range(first, first + count))
    return rows


def violation_masks(cases, tolerance, metric='rms_rad'):
    errors = np.array([[[run[metric] for run in runs] for runs in row['rechecks']] for row in cases])
    return (errors > np.radians(tolerance)) @ np.array([1, 2])


def outcomes(cases, tolerance=TOLERANCE_DEG, metric='rms_rad'):
    masks = violation_masks(cases, tolerance, metric)
    verified = ((masks[:, :, 0] & masks[:, :, 1]) != 0).astype(int)
    choice = np.asarray([AXIAL[int(np.argmax(row['probe_lag']))] for row in cases])
    routed = verified[np.arange(len(cases)), choice]
    return verified, routed, choice, masks


def lower_lift(fixed, adaptive):
    n = len(adaptive)
    wins = (adaptive[:, None] > fixed).sum(axis=0)
    losses = (adaptive[:, None] < fixed).sum(axis=0)
    lower_win = np.zeros(len(wins))
    upper_loss = np.ones(len(losses))
    good = wins > 0
    lower_win[good] = beta.ppf(.025, wins[good], n - wins[good] + 1)
    good = losses < n
    upper_loss[good] = beta.ppf(.975, losses[good] + 1, n - losses[good])
    # The minimum covers the one registered fixed profile with the best true
    # rate. The identity of that population optimum need not be estimated.
    return float(np.min(lower_win - upper_loss))


def compare(run_root, asset_dir, split):
    if split != 'discovery':
        seal(run_root, asset_dir)
    cases = read(run_root, split)
    discovery = cases if split == 'discovery' else read(run_root, 'discovery')
    assert all(row['b0_record_equal'] for row in cases)
    assert all(not row['probe_contact'] for row in cases)
    assert all(not run['contact_ticks'] for row in cases for runs in row['rechecks'] for run in runs)
    fixed, adaptive, choices, masks = outcomes(cases)
    static = int(np.argmax(fixed.sum(axis=0)))
    discovered = int(np.argmax(outcomes(discovery)[0].sum(axis=0)))
    # Even allowing different precommitted profiles, require agreement on the wrist axis.
    mixed = (masks[:, :, 0, None] & masks[:, None, :, 1]) != 0
    # Any static plan can try another direction after a miss when a third
    # complete run fits. If its first run triggers, the second is a confirmation.
    long_fixed = max(int(np.sum(fixed[:, a] | ((masks[:, a, 0] == 0) & fixed[:, b])))
                     for a in range(len(PROFILES)) for b in range(len(PROFILES)))
    gain = (adaptive.mean() - fixed[:, static].mean())
    lower = lower_lift(fixed, adaptive)
    controls = []
    for tolerance, metric in ((1.0, 'rms_rad'), (1.25, 'rms_rad'), (1.5, 'rms_rad'),
                              (1.25, 'active_rms_rad')):
        f, a, _, _ = outcomes(cases, tolerance, metric)
        i = int(np.argmax(f.sum(axis=0)))
        controls.append({'tolerance_degrees': tolerance, 'metric': metric, 'adaptive': int(a.sum()),
                         'best_fixed': int(f[:, i].sum()), 'best_fixed_direction': NAMES[i]})
    summary = {'split': split, 'cases': len(cases), 'by_damping_family': dict(Counter(c['family'] for c in cases)),
               'adaptive_successes': int(adaptive.sum()), 'best_fixed_successes': int(fixed[:, static].sum()),
               'best_fixed': NAMES[static], 'discovery_fixed': NAMES[discovered],
               'masked_successes': int(fixed[:, discovered].sum()),
               'paired_adaptive_wins': int((adaptive > fixed[:, static]).sum()),
               'paired_fixed_wins': int((fixed[:, static] > adaptive).sum()),
               'gain_pp': 100 * gain, 'one_sided_95_lower_pp': 100 * lower,
               'hoeffding_95_lower_pp': 100 * (gain - math.sqrt(2 * math.log(20) / len(cases))),
               'maximum_delta_b0_trace': max(r['max_b0_state_difference'] for r in cases),
               'best_precommitted_pair_successes': int(mixed.sum(axis=0).max()),
               'best_fixed_with_third_recheck': long_fixed, 'sensitivity': controls,
               'best_fixed_results_all_profiles': dict(zip(NAMES, map(int, fixed.sum(axis=0)), strict=True))}
    for row in cases:
        shared_seconds = row['b0_seconds'] + row['probe_seconds']
        for rechecks in row['rechecks']:
            charged = shared_seconds + sum(run['physical_seconds'] for run in rechecks)
            assert abs(charged - CAP) < 1e-8
    path = run_root / f'{split}-paired.csv'
    with path.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['seed', 'adaptive_direction', 'adaptive_confirmed', 'best_fixed_direction',
                         'best_fixed_confirmed', 'masked_direction', 'masked_confirmed', 'charged_seconds'])
        for i, row in enumerate(cases):
            writer.writerow([row['seed'], NAMES[choices[i]], adaptive[i], NAMES[static], fixed[i, static],
                             NAMES[discovered], fixed[i, discovered], CAP])
    write_json(run_root / f'{split}-summary.json', summary)
    concise = {key: value for key, value in summary.items() if key != 'best_fixed_results_all_profiles'}
    print(json.dumps(concise, indent=2), flush=True)


def before_change(run_root, asset_dir):
    init_plant(asset_dir)
    worst = max(max(PLANT.run(PHYSICAL_BASIS['old_damping'], profile, seed)['rms_rad'])
                for profile in PROFILES for seed in (21429, 198101))
    assert np.degrees(worst) < .15
    write_json(run_root / 'before-change.json', {'profiles': len(PROFILES), 'resets_per_profile': 2,
                                                'maximum_rms_degrees': float(np.degrees(worst))})
    print(f'Nominal pre-change maximum wrist RMS {np.degrees(worst):.4f} degrees')


def rerun_fixed_case(case):
    sequence = np.random.SeedSequence([case['seed'], 61203, 811])
    seeds = [int(seed) for seed in np.random.default_rng(sequence).integers(1, 2**31 - 1, size=3)]
    assert len(set(seeds)) == len(seeds) and not set(seeds).intersection(case['reset_seeds'])

    def violations(profile, index):
        run = PLANT.run(case['damping'], profile, seeds[index])
        assert not run['contact_ticks'] and abs(run['physical_seconds'] - VERIFY) < 1e-8
        return np.asarray(run['rms_rad']) > np.radians(TOLERANCE_DEG)

    second_profile, first_profile = (PROFILES[index] for index in AXIAL)
    first = violations(first_profile, 0)
    if first.any():
        return int((first & violations(first_profile, 1)).any()), 2
    second = violations(second_profile, 1)
    if second.any():
        return int((second & violations(second_profile, 2)).any()), 3
    return 0, 2


def long_budget(run_root, asset_dir, workers):
    seal(run_root, asset_dir)
    cases = read(run_root, 'holdout')
    with ProcessPoolExecutor(max_workers=workers, initializer=init_plant, initargs=(asset_dir,)) as pool:
        results = list(pool.map(rerun_fixed_case, cases, chunksize=4))
    confirmed, rechecks = map(sum, zip(*results, strict=True))
    summary = {'cases': len(cases), 'confirmed': confirmed, 'fresh_rechecks': rechecks,
               'script': 'fixed fast_090 then fast_000, same-profile confirmation on a first violation',
               'cap_s': BASELINE + 3 * VERIFY,
               'new_restart_seed_rule': 'numpy SeedSequence([case_seed,61203,811]), three fresh starts per case'}
    write_json(run_root / 'long-budget-control.json', summary)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('before', 'seal', 'generate', 'compare', 'long-budget'))
    parser.add_argument('--run-root', type=Path, required=True, help='output directory outside the Git checkout')
    parser.add_argument('--asset-dir', type=Path, help='path to the franka_emika_panda asset directory')
    parser.add_argument('--split', choices=SPLITS, default='discovery')
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    run_root = args.run_root.resolve()
    if run_root.is_relative_to(HERE.parents[2]):
        parser.error('--run-root must be outside the Git checkout')
    asset_dir = args.asset_dir
    if asset_dir is None:
        data_root = os.getenv('CGX_DATA_ROOT')
        asset_dir = (Path(data_root) / 'assets/mujoco_menagerie/franka_emika_panda'
                     if data_root else physics.ASSET)
    asset_dir = asset_dir.resolve()
    if not (asset_dir / 'panda.xml').is_file():
        parser.error(f'Panda asset not found at {asset_dir}. Set CGX_DATA_ROOT or pass --asset-dir.')
    run_root.mkdir(parents=True, exist_ok=True)
    if args.stage == 'before':
        before_change(run_root, asset_dir)
    elif args.stage == 'seal':
        seal(run_root, asset_dir)
    elif args.stage == 'generate':
        generate(run_root, asset_dir, args.split, args.workers)
    elif args.stage == 'compare':
        compare(run_root, asset_dir, args.split)
    else:
        long_budget(run_root, asset_dir, args.workers)


if __name__ == '__main__':
    main()
