#!/bin/sh
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-/tmp/cm1-jit}"
python experiment.py native
python controls.py
python experiment.py outer
python publish_cm.py
python check_cm.py
python report.py
