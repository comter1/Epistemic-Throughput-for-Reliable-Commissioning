"""Reproduce the feedback gateway recheck experiment."""

import argparse
import csv
import fcntl
import json
import os
import platform
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import networkx
import numpy as np
import scipy
from scipy.stats import beta

from cgx.config import DEFAULT_CONFIG, data_root
from cgx.observation.wire import EVENT
from payload_change_v1.storage import canonical, file_hash, write_json

from .scenario import (
    BENIGN_DELAYS, CAPTURE_HZ, FAULT_LIMIT_MS, GRAPH, MIN_MATCHES, PAIRS, PREVIEW_BIN_MRAD,
    PREVIEW_HZ, REGRESSED_DELAYS, SECONDS_PER_RUN, STAGES, STAGE_TAPS, TAPS, TAP_LIMIT,
    byte_charge, choose_recheck, draw_case, measure_case, open_case, proof, traces,
)


HERE = Path(__file__).resolve().parent
CGX_SOURCE = HERE.parent / 'src/cgx'
SPLITS = {'holdout': (1_620_000, 320), 'replication': (1_633_000, 192),
          'healthy': (1_640_000, 64)}
QUALIFICATION_SEEDS = tuple(range(730_000, 730_008))
TARGET_PP = 20
EXTERNAL_RECORDS = 10 * SECONDS_PER_RUN
REPLAY_RECORDS = CAPTURE_HZ * SECONDS_PER_RUN * TAP_LIMIT
TOTAL_BYTE_CAP = EVENT.size * (3 * EXTERNAL_RECORDS + 2 * REPLAY_RECORDS)
FIXED_TWO_REPLAYS = tuple(product(range(len(PAIRS)), repeat=2))


def register(run_root, asset_dir):
    meshes = sorted(path for path in (asset_dir / 'assets').iterdir() if path.is_file())
    assets = [asset_dir / 'scene.xml', asset_dir / 'panda.xml', *meshes]
    dependencies = ('env/system.py', 'env/modules.py', 'graphs/generator.py',
                    'observation/clocks.py', 'observation/wire.py')
    protocol = {
        'public_change': 'firmware update to a five-stage feedback gateway',
        'engine': 'unmodified CGX Panda controller and executed cache operators',
        'graph': GRAPH,
        'stage_delays_ticks': {'benign': BENIGN_DELAYS, 'one_uniform_site': REGRESSED_DELAYS},
        'splits': SPLITS, 'qualification_seeds': QUALIFICATION_SEEDS,
        'time_cap_seconds': 3 * SECONDS_PER_RUN,
        'native_recorder_inputs': TAP_LIMIT,
        'total_record_byte_cap': TOTAL_BYTE_CAP,
        'preview': {'hz': PREVIEW_HZ, 'rms_quantization_mrad': PREVIEW_BIN_MRAD},
        'recheck': {'hz': CAPTURE_HZ, 'fixed_tap_pairs': PAIRS},
        'verification': {'matched_packets_at_least': MIN_MATCHES,
                         'local_median_age_strictly_greater_ms': FAULT_LIMIT_MS},
        'minimum_lift_lower_bound_pp': TARGET_PP,
        'versions': {'python': platform.python_version(), 'mujoco': mujoco.__version__,
                     'numpy': np.__version__, 'scipy': scipy.__version__,
                     'networkx': networkx.__version__},
        'source_sha256': {
            **{name: file_hash(HERE / name) for name in ('__init__.py', 'scenario.py', 'experiment.py')},
            **{f'cgx/{name}': file_hash(CGX_SOURCE / name) for name in dependencies},
            'cgx_protocol.json': file_hash(DEFAULT_CONFIG),
        },
        'asset_sha256': {str(path.relative_to(asset_dir)): file_hash(path) for path in assets},
    }
    path = run_root / 'frozen-protocol.json'
    with (run_root / 'frozen-protocol.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            if canonical(json.loads(path.read_text())) != canonical(protocol):
                raise RuntimeError('The source, assets or environment differ from the frozen protocol')
        else:
            if any((run_root / f'{split}.jsonl').exists() for split in SPLITS):
                raise RuntimeError('Freeze the protocol before generating evaluation cases')
            write_json(path, protocol)


def qualify(run_root, asset_dir):
    """Test observable equivalence across locations and replay against tapped runs."""
    for seed in QUALIFICATION_SEEDS:
        case = draw_case(seed)
        initial = open_case(case, asset_dir).run(execution_index=0)
        for shift in range(1, len(STAGES)):
            shifted = case.delays[shift:] + case.delays[:shift]
            counterfactual = replace(case, delays=shifted, stage=(case.stage - shift) % len(STAGES))
            alternate = open_case(counterfactual, asset_dir).run(execution_index=0)
            if alternate.wire != initial.wire:
                raise AssertionError('The public checkout distinguishes equal-total delay sites')
        old = open_case(draw_case(seed, healthy=True), asset_dir).run(execution_index=0)
        if old.wire == initial.wire:
            raise AssertionError('Adding the regression did not change the physical checkout')

    case = draw_case(QUALIFICATION_SEEDS[0])
    system = open_case(case, asset_dir)
    full = system.run(TAPS, CAPTURE_HZ, execution_index=2)
    for pair in PAIRS:
        actual = system.run(pair, CAPTURE_HZ, execution_index=2)
        if traces(full.observation, pair) != traces(actual.observation, pair):
            raise AssertionError('Projecting the bank did not reproduce a purchased observation')
        if proof(full.observation, pair) != proof(actual.observation, pair):
            raise AssertionError('Direct and banked verification disagree')
        if byte_charge(full.observation, pair) != len(actual.wire):
            raise AssertionError('Projected byte charge differs from the serialized capture')
    if not proof(full.observation, STAGE_TAPS[case.stage])[case.stage]['verified']:
        raise AssertionError('The planted gateway regression was not verified in the executed trace')
    summary = {'equal_checkout_sites_per_case': len(STAGES),
               'checkout_cases': len(QUALIFICATION_SEEDS),
               'nominal_checkout_differences': len(QUALIFICATION_SEEDS),
               'direct_capture_pairs_checked': len(PAIRS)}
    write_json(run_root / 'qualification.json', summary)
    print(json.dumps(summary, indent=2), flush=True)


def generate(run_root, asset_dir, split, workers):
    register(run_root, asset_dir)
    first, count = SPLITS[split]
    path = run_root / f'{split}.jsonl'
    if path.exists():
        raise FileExistsError(path)
    job = partial(measure_case, asset_dir=asset_dir, healthy=(split == 'healthy'))
    with TemporaryDirectory(prefix=f'.{split}-', dir=run_root) as temporary:
        pending = Path(temporary) / path.name
        with ProcessPoolExecutor(max_workers=workers) as pool, pending.open('x') as output:
            for index, row in enumerate(pool.map(job, range(first, first + count)), 1):
                output.write(json.dumps(row, separators=(',', ':'), allow_nan=False) + '\n')
                if index % 20 == 0 or index == count:
                    print(f'{split} {index}/{count} cases', flush=True)
        path.hardlink_to(pending)


def load_rows(run_root, split):
    with (run_root / f'{split}.jsonl').open() as stream:
        rows = [json.loads(line) for line in stream]
    first, count = SPLITS[split]
    if [row['seed'] for row in rows] != list(range(first, first + count)):
        raise ValueError(f'Case seeds do not match the registered {split} split')
    return rows


def confirmed(row, capture):
    """Score only verifier findings supported by the purchased adjacent tap pair."""
    site = row['regressed_stage']
    accepted = row['rechecks'][capture][site]['verified'] and row['safe'][0] and row['safe'][capture + 2]
    return [accepted and pair == STAGE_TAPS[site] for pair in PAIRS]


def paired_lower_bound(adaptive, fixed):
    """Conservative one-sided 95% bound versus the best true fixed plan."""
    n = len(adaptive)
    win = (adaptive[:, None] & ~fixed).sum(axis=0)
    loss = (~adaptive[:, None] & fixed).sum(axis=0)
    low, high = np.zeros(len(win)), np.ones(len(loss))
    have_wins = win > 0
    not_all_losses = loss < n
    low[have_wins] = beta.ppf(.025, win[have_wins], n - win[have_wins] + 1)
    high[not_all_losses] = beta.ppf(.975, loss[not_all_losses] + 1, n - loss[not_all_losses])
    return 100 * float((low - high).min())


def report(run_root, asset_dir, split):
    register(run_root, asset_dir)
    rows = load_rows(run_root, split)
    n = len(rows)
    false_proofs = sum(any(finding['verified'] and stage != row['regressed_stage']
                           for capture in row['rechecks'] for stage, finding in enumerate(capture))
                       for row in rows)
    preview_proofs = sum(any(finding['verified'] for finding in row['preview_10hz_proof'])
                         for row in rows)
    summary = {'split': split, 'cases': n, 'false_proof_cases': false_proofs,
               'cases_with_any_preview_proof': preview_proofs,
               'cases_with_any_safety_violation': sum(not all(row['safe']) for row in rows),
               'cases_passing_all_executed_motion_tasks': sum(all(row['task_pass']) for row in rows)}
    if split != 'healthy':
        summary.update(compare_positive_cases(run_root, split, rows))
    write_json(run_root / f'{split}-summary.json', summary)
    print(json.dumps(summary, indent=2), flush=True)


def compare_positive_cases(run_root, split, rows):
    n = len(rows)
    before = np.asarray([confirmed(row, 0) for row in rows])
    after = np.asarray([confirmed(row, 1) for row in rows])
    with_preview = after & np.asarray([row['safe'][1] for row in rows])[:, None]
    after_first = after & np.asarray([row['safe'][2] for row in rows])[:, None]
    two_captures = (before[:, :, None] | after_first[:, None, :]).reshape(n, -1)
    choices = [PAIRS.index(choose_recheck(row['preview'])) for row in rows]
    adaptive = with_preview[np.arange(n), choices]
    fixed_one_index = int(np.argmax(with_preview.sum(axis=0)))
    fixed_two_index = int(np.argmax(two_captures.sum(axis=0)))
    fixed = np.concatenate((two_captures, with_preview), axis=1)
    strongest = fixed[:, int(np.argmax(fixed.sum(axis=0)))]
    pair_a, pair_b = FIXED_TWO_REPLAYS[fixed_two_index]
    lower = paired_lower_bound(adaptive, fixed)
    per_case_path = run_root / f'{split}-pairs.csv'
    with per_case_path.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['seed', 'fault_stage', 'adaptive_stage', 'adaptive_confirmed',
                         'best_preview_fixed_confirmed', 'best_two_capture_fixed_confirmed',
                         'adaptive_bytes', 'two_capture_fixed_reserved_bytes'])
        for index, (row, chosen) in enumerate(zip(rows, choices, strict=True)):
            first_capture, final_capture = row['pair_bytes']
            worst_fixed_bytes = row['initial_bytes'] + max(first_capture) + max(final_capture)
            worst_preview_bytes = row['initial_bytes'] + row['preview_bytes'] + max(final_capture)
            if max(worst_fixed_bytes, worst_preview_bytes) > TOTAL_BYTE_CAP:
                raise AssertionError('A legal plan exceeds the registered byte cap')
            adaptive_bytes = row['initial_bytes'] + row['preview_bytes'] + final_capture[chosen]
            fixed_bytes = row['initial_bytes'] + first_capture[pair_a] + final_capture[pair_b]
            writer.writerow([row['seed'], STAGES[row['regressed_stage']],
                             STAGES[STAGE_TAPS.index(PAIRS[chosen])], int(adaptive[index]),
                             int(with_preview[index, fixed_one_index]), int(two_captures[index, fixed_two_index]),
                             adaptive_bytes, fixed_bytes])
    return {'adaptive_confirmed': int(adaptive.sum()),
            'best_fixed_confirmed': int(strongest.sum()),
            'best_fixed_two_captures': int(two_captures[:, fixed_two_index].sum()),
            'best_fixed_two_pairs': [PAIRS[pair_a], PAIRS[pair_b]],
            'best_fixed_with_preview': int(with_preview[:, fixed_one_index].sum()),
            'best_fixed_with_preview_pair': PAIRS[fixed_one_index],
            'lift_pp': 100 * (int(adaptive.sum()) - int(strongest.sum())) / n,
            'paired_adaptive_wins': int((adaptive & ~strongest).sum()),
            'paired_fixed_wins': int((strongest & ~adaptive).sum()),
            'one_sided_95_lower_pp': lower, 'clears_target': lower > TARGET_PP,
            'wide_recorder_reference': int(after.any(axis=1).sum()),
            'time_cap_seconds': 3 * SECONDS_PER_RUN, 'total_record_byte_cap': TOTAL_BYTE_CAP}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('seal', 'qualify', 'generate', 'report'))
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--asset-dir', type=Path)
    parser.add_argument('--split', choices=SPLITS, default='holdout')
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    run_root = data_root(args.run_root)
    asset_dir = args.asset_dir
    if asset_dir is None:
        root = os.getenv('CGX_DATA_ROOT')
        if not root:
            parser.error('Set CGX_DATA_ROOT or pass --asset-dir')
        asset_dir = Path(root) / 'assets/mujoco_menagerie/franka_emika_panda'
    asset_dir = asset_dir.expanduser().resolve()
    if not (asset_dir / 'scene.xml').is_file():
        parser.error(f'Panda asset not found at {asset_dir}')
    if args.stage == 'seal':
        register(run_root, asset_dir)
    elif args.stage == 'qualify':
        register(run_root, asset_dir)
        qualify(run_root, asset_dir)
    elif args.stage == 'generate':
        generate(run_root, asset_dir, args.split, args.workers)
    else:
        report(run_root, asset_dir, args.split)


if __name__ == '__main__':
    main()
