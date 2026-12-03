# Adaptive latency rechecks after a feedback gateway upgrade

This experiment asks whether a gateway's low-rate telemetry can guide the next
high-rate recheck after a known firmware upgrade. The outcome is a verified
location for excess feedback age, supported by matching packets across the
affected stage during a fresh robot execution.

## What changed

The public upgrade is the same in every case. The simulated gateway has five
serial feedback buffers feeding the existing CGX Panda controller. An affected
case receives 50–90 ms of delay in one uniformly selected buffer. The background
delay at each other buffer is 0–20 ms. The delay changes the actual feedback
packets delivered to the closed-loop MuJoCo plant.

Both plans start with the same 10 s external checkout. With the total delay
held fixed, each of the five placements produces the same external checkout
trace. The qualification run checks this on eight cases. A separate 10 Hz
telemetry replay reports the RMS joint-position difference across each buffer,
rounded in 2 mrad steps. The adaptive plan uses the largest reported difference
to choose two taps for its high-rate recheck.

## Budget and verification

| Plan | Initial checkout | Additional acquisitions | Total cap |
| --- | ---: | --- | ---: |
| Adaptive | 10 s | One telemetry replay, then one high-rate capture | 30 s |
| Fixed with telemetry | 10 s | Same telemetry replay and one precommitted capture | 30 s |
| Fixed with two captures | 10 s | Two precommitted high-rate captures | 30 s |

Each additional replay lasts 10 s. The native-rate recorder has two inputs
that stay connected to the selected taps for that replay. Each policy has
the same 550,400-byte cap, including the external checkout, and can schedule
any two taps at 100 Hz. The fixed plans can use every recorded observation
for verification. The results enumerate all 15 tap pairs and all 225
precommitted two-capture schedules, including nonadjacent pairs and repeated
choices. The best on each evaluation split is used as the fixed comparator.

To confirm one stage, an in-envelope capture must contain at least 100
distinct packet identities recorded on both sides of that same stage.
Their median timestamp difference must exceed 40 ms on the shared gateway
clock. An interval spanning multiple stages gives aggregate timing evidence.
Confirmation of a specific stage uses that stage's two boundaries. The
verifier drops repeated identities in a trace and matches by equality.

For efficient evaluation, each bank records all six taps in both fresh
capture slots. A plan is credited only for evidence available from its
chosen pair in each slot. Qualification also runs all 15 tap pairs directly
and checks that the records, byte charges, and verifier outcomes equal the
corresponding projections from the full bank.

## Results

The protocol freezes disjoint holdout, replication, and healthy-control seed
ranges. The target is a one-sided 95% lower bound above 20 percentage points on
both affected splits. The lower bound uses paired wins and losses and takes
the minimum across fixed plans.

| Split | Adaptive | Best fixed with telemetry | Best fixed with two captures | Lift vs. best fixed | One-sided 95% lower bound |
| --- | ---: | ---: | ---: | ---: | ---: |
| Holdout | 320/320 | 78/320 | 146/320 | +54.38 pp | +47.60 pp |
| Replication | 192/192 | 43/192 | 85/192 | +55.73 pp | +46.50 pp |

The 10 Hz telemetry supported routing and produced zero direct confirmations.
The 64 healthy-control cases, with every stage at 0–20 ms, produced zero
false confirmations. All executed cases stayed within the modeled safety
limits. Motion task success is recorded separately from latency verification.
With a six-input recorder, a fixed capture confirmed 320/320 holdout cases
and 192/192 replication cases. The experiment characterizes the acquisition
benefit for a simulated firmware regression with a two-input recorder.

## Reproduce

Run from `experiments/commissioning_generalization` with `CGX_PYTHON` and
`CGX_DATA_ROOT` set. [CGX setup](../README.md)

The experiment reads the Panda asset from
`$CGX_DATA_ROOT/assets/mujoco_menagerie/franka_emika_panda`.
Pass `--asset-dir` to use the same asset from another location.
[Pinned Panda asset](https://github.com/google-deepmind/mujoco_menagerie/tree/370c43965323c0944b433b202aac5058b5f907a9/franka_emika_panda)

```bash
export PYTHONPATH=.:src
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
gateway_run_root=$(mktemp -d "$CGX_DATA_ROOT/gateway-recheck.XXXXXX")

gateway_recheck() {
    "$CGX_PYTHON" -m feedback_gateway_recheck_v1.experiment "$@" --run-root "$gateway_run_root"
}

gateway_recheck seal
gateway_recheck qualify
for split in holdout replication healthy
do
    gateway_recheck generate --split "$split" --workers 8
    gateway_recheck report --split "$split"
done
```

The run directory contains the sealed protocol and asset hashes, qualification
results, per-case banks, paired CSV files, and JSON summaries.
