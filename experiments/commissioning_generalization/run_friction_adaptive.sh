#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH=".:src${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/wrist-adaptive-mpl}"
PYTHON_BIN="${PYTHON_BIN:-/work/Wrist/phase1-venv/bin/python}"
ASSET_DIR="${ASSET_DIR:-/work/Wrist/mujoco_menagerie/franka_emika_panda}"
SOURCE_RUN="${SOURCE_RUN:-/work/Wrist/runs/friction-screen-01}"
OUT_DIR="${OUT_DIR:-/work/Wrist/runs/friction-adaptive-01}"
"$PYTHON_BIN" -m unittest wrist_friction_adaptive_v1.test_experiment -v
"$PYTHON_BIN" -m wrist_friction_adaptive_v1.run --source-run "$SOURCE_RUN" --asset-dir "$ASSET_DIR" --out "$OUT_DIR" "$@"
