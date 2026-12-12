#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH=".:src${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PYTHON_BIN="${PYTHON_BIN:-/work/Wrist/venv/bin/python}"
ASSET_DIR="${ASSET_DIR:-/work/Wrist/mujoco_menagerie/franka_emika_panda}"
OUT_DIR="${OUT_DIR:-/work/Wrist/runs/complete-damping-01}"
"$PYTHON_BIN" -m unittest wrist_complete_damping_v1.test_core -v
"$PYTHON_BIN" -m wrist_complete_damping_v1.run --asset-dir "$ASSET_DIR" --out "$OUT_DIR"
