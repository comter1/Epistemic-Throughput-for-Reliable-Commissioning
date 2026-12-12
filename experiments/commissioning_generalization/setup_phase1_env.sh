#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PHASE1_VENV="${PHASE1_VENV:-/work/Wrist/phase1-venv}"
if [ ! -x "$PHASE1_VENV/bin/python" ]; then python3 -m venv "$PHASE1_VENV"; fi
"$PHASE1_VENV/bin/python" -m pip install -r wrist_phase1_v1/requirements.txt
"$PHASE1_VENV/bin/python" -m pip check
