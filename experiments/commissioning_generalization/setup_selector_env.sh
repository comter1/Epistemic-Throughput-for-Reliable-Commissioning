#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
SELECTOR_VENV="${SELECTOR_VENV:-/work/Wrist/selector-venv}"
if [ ! -x "$SELECTOR_VENV/bin/python" ]; then python3 -m venv "$SELECTOR_VENV"; fi
"$SELECTOR_VENV/bin/python" -m pip install -r wrist_selector_learning_v1/requirements.txt
"$SELECTOR_VENV/bin/python" -m pip check
