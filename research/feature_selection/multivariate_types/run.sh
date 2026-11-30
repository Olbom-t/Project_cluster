#!/bin/sh
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-/tmp/mv1-jit}"
python run_mv.py
python run_mv.py alt
python ablate.py
python previous.py
python mechanism.py
python publish.py
