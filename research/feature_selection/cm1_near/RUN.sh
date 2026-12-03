#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for i in 3 5 7 14 17; do
    python near_search.py "$i"
    python complete.py "$i"
    python replay.py "$i"
done
python check_results.py
python report.py
