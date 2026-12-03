#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python nominate.py
python controls.py
python real.py
python diagnostic.py
python legacy_control.py
python control_replays.py
python publish.py
