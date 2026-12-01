#!/bin/sh
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-/tmp/lf1-jit}"
python experiment.py native
python pair_effects.py
python audit.py
python experiment.py outer
python publish_lf.py
python report_lf.py
