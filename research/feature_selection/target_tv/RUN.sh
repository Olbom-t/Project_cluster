#!/bin/sh
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-/tmp/tv1-jit}"
python run_tv.py native
python run_tv.py outer
python alternatives.py
python reach.py
python ball_quality.py
python full_axes.py
python publish.py
python report.py
python check_dp.py
python verify_tv.py
