#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
BANK="${1:-/work/Wrist/runs/three-joint-multifault-01/cases.jsonl}"
FIND_ALL_DIR="${2:-/work/Wrist/runs/multifault-find-all-01}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
OUT_DIR="${OUT_DIR:-/work/Wrist/runs/multifault-find-all-ceiling-01}"
"$PYTHON_BIN" -m unittest wrist_find_all_v1.test_core wrist_find_all_v1.test_audit -v
"$PYTHON_BIN" -m wrist_find_all_v1.audit --bank "$BANK" --find-all-dir "$FIND_ALL_DIR" --out "$OUT_DIR"
