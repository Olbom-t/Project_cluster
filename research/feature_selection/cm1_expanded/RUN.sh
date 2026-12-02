#!/bin/sh
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-/tmp/cm11-jit}"
python study_cm.py native
python benchmarks.py
python study_cm.py outer
python equivalence.py
python publish_ext.py
python check_ext.py
