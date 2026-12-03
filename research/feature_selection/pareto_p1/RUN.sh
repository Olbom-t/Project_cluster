#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python controls_p1.py
python archive_p1.py
python replay_check.py
python publish_p1.py
