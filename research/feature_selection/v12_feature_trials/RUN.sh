#!/bin/sh
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
# Keep JIT artifacts outside the frozen sources. Install ../v12/requirements.txt first.
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-${TMPDIR:-/tmp}/fs12-numba}"
python experiments.py B0 R L mean variance
python confirm.py
python effects.py
python stability_effects.py
python prediction.py
python exact_check.py
python benchmark.py
python check_repeats.py
python publish.py
python verify.py
