#!/usr/bin/env bash
set -euo pipefail
# Usage from any directory:
# bash run_experiment.sh /path/to/venv/bin/python /absolute/asset /absolute/new/run [init options]
if [[ $# -lt 3 ]]; then
  echo 'Usage: run_experiment.sh PYTHON ASSET_DIR NEW_RUN_ROOT [init options]' >&2
  exit 2
fi
wrist_python=$1
wrist_asset=$2
wrist_run=$3
shift 3
case "$wrist_asset:$wrist_run" in
  /*:/*) ;;
  *) echo 'Asset and run root must be absolute paths.' >&2; exit 2 ;;
esac
cd "$(dirname "$0")/.."
export PYTHONPATH=.:src
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$wrist_python" -m wrist_diagnosis_v1.runner init --run-root "$wrist_run" --asset-dir "$wrist_asset" "$@"
"$wrist_python" -m wrist_diagnosis_v1.runner collect --run-root "$wrist_run" --split train
"$wrist_python" -m wrist_diagnosis_v1.runner fit --run-root "$wrist_run"
"$wrist_python" -m wrist_diagnosis_v1.runner collect --run-root "$wrist_run" --split validation
"$wrist_python" -m wrist_diagnosis_v1.runner evaluate --run-root "$wrist_run" --split validation
"$wrist_python" -m wrist_diagnosis_v1.runner reference --run-root "$wrist_run"
"$wrist_python" -m wrist_diagnosis_v1.runner seal --run-root "$wrist_run"
"$wrist_python" -m wrist_diagnosis_v1.runner collect --run-root "$wrist_run" --split test
"$wrist_python" -m wrist_diagnosis_v1.runner evaluate --run-root "$wrist_run" --split test
