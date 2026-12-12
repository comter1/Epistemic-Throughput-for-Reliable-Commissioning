#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
BANK="${1:-/work/Wrist/runs/three-joint-multifault-01/cases.jsonl}"
if [ "$#" -gt 0 ]; then shift; fi
PYTHON_BIN="${PYTHON_BIN:-python3}"
OUT_DIR="${OUT_DIR:-/work/Wrist/runs/multifault-find-all-01}"
"$PYTHON_BIN" -m unittest wrist_find_all_v1.test_core -v
"$PYTHON_BIN" -m wrist_find_all_v1.run --bank "$BANK" --out "$OUT_DIR" "$@"
