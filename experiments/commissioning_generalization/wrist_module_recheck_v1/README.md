# Adaptive rechecks after a known wrist module replacement

This MuJoCo experiment tests whether a short probe can guide the next evidence
acquisition step after a publicly announced wrist module replacement. At the
same 13.5 s cap, probe-guided rechecks confirmed a tracking violation in
276 of 320 held-out cases. The strongest fixed profile confirmed 149.

## What changes and what the policies observe

The Panda uses its nominal computed-torque controller before and after the
replacement. The evaluator varies viscous damping in joints 5 and 7 after
the replacement. The cases have excess damping on only joint 5 or only
joint 7 with 42% probability each, on neither with 12%, and on both with 4%.
Both policies receive the same replacement notice. The stationary checkout
trace was identical before and after replacement in every evaluated case.
The low-speed probe excites both joints, so velocity-correlated tracking error
can identify which joint is more promising to recheck.

| Evidence acquisition | Simulated time |
| --- | ---: |
| Stationary checkout | 2.0 s |
| Shared low-speed probe | 2.5 s |
| Selected recheck on two independent resets | 9.0 s |
| Total | 13.5 s |

The adaptive rule selects a full-speed joint 5 or joint 7 profile using
the larger velocity/error slope measured during the probe. A fixed plan
commits before observing the probe. Both policies pay for the probe, choose
from the same catalog of 54 actions, and run their selected recheck twice.
The catalog includes single-axis, diagonal, and sequential two-axis
profiles. Confirmation requires the same wrist joint to exceed 1.25° RMS
tracking error over the full four-second measurement window on both resets.
Each recheck includes an additional 0.5 s of settling.

## Paired results

| Split | Adaptive | Best fixed on split | Lift | One-sided 95% lower bound |
| --- | ---: | ---: | ---: | ---: |
| Holdout | 276/320 (86.25%) | 149/320 (46.56%) | +39.69 pp | +33.14 pp |
| Replication | 166/192 (86.46%) | 97/192 (50.52%) | +35.94 pp | +27.25 pp |

The fixed comparator is the highest-scoring profile across the entire catalog
on each evaluation split. Allowing a fixed plan to precommit to two
different profiles produces the same best counts on both splits. Selecting
one profile on the 32 development cases and locking it gives 129/320 and
88/192, respectively. The reported lower bound uses paired wins and losses
with Clopper–Pearson bounds and takes the minimum across fixed profiles.
The evaluation bank runs each candidate in MuJoCo. Each policy's 13.5 s
charge covers the shared evidence and the two rechecks it actually selects.

The advantage depends on the measurement window and time cap. Scoring only
samples where the joint is actively commanded to move lets the best fixed
profile confirm 273/320 holdout cases, compared with 276/320 for the adaptive
rule. At a 15.5 s cap, a fixed script can spend its time on up to three
rechecks by skipping the low-speed probe. That script confirmed 276/320 on
fresh resets. The evaluation uses simulated replacements with controlled
damping, so the results characterize this acquisition protocol in MuJoCo.

## Reproduce

Run from `experiments/commissioning_generalization` with `CGX_PYTHON` and
`CGX_DATA_ROOT` set. The reference runs used Python 3.12.3, MuJoCo 4.0.1,
NumPy 2.5.4, and SciPy 1.18.1. [CGX setup](../README.md)

The experiment reads the Panda asset from
`$CGX_DATA_ROOT/assets/mujoco_menagerie/franka_emika_panda`.
Pass `--asset-dir` to use the same asset from another location.
[Pinned Panda asset](https://github.com/google-deepmind/mujoco_menagerie/tree/370c43965323c0944b433b202aac5058b5f907a9/franka_emika_panda)

```bash
export PYTHONPATH=.:src
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
wrist_run_root=$(mktemp -d "$CGX_DATA_ROOT/wrist-recheck.XXXXXX")

wrist_recheck() {
    "$CGX_PYTHON" -m wrist_module_recheck_v1.screen "$@" --run-root "$wrist_run_root"
}

wrist_recheck before
wrist_recheck generate --split discovery --workers 8
wrist_recheck compare --split discovery
wrist_recheck seal

for split in holdout replication
do
    wrist_recheck generate --split "$split" --workers 8
    wrist_recheck compare --split "$split"
done

wrist_recheck long-budget --workers 8
```

The run directory contains the sealed protocol with software and asset
hashes, the per-case evidence bank, paired CSV files, and JSON summaries.
The holdout and replication stages verify the seal before generating
or comparing their results.
