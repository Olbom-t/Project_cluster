#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python dimension_fit.py
python publish_dimensions.py 2 3 5 6 7 10 14 16 17 19
python nomination_check.py
python publish_dimensions.py
