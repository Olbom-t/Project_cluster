#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sha256sum --quiet -c FREEZE.sha256
python intake.py
python run.py
python rediscovery.py
python native_evidence.py 22
python reselection_check.py
python publish.py
