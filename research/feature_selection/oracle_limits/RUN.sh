#!/bin/sh
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-/tmp/ol1-jit}"
python oracle.py 0
sha256sum -c DESIGN.sha256
sha256sum -c LOCK.sha256
python oracle.py 1
python automatic.py
python followup.py
python real.py
python stability_real.py
python publish.py
python verify.py
