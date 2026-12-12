#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH=".:src${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHON_BIN="${PYTHON_BIN:-/work/Wrist/selector-venv/bin/python}"
ASSET_DIR="${ASSET_DIR:-/work/Wrist/mujoco_menagerie/franka_emika_panda}"
OUT_DIR="${OUT_DIR:-/work/Wrist/runs/selector-learning-01}"
"$PYTHON_BIN" -m unittest wrist_selector_learning_v1.test_learning -v
"$PYTHON_BIN" -m wrist_selector_learning_v1.run --asset-dir "$ASSET_DIR" --out "$OUT_DIR" "$@"
