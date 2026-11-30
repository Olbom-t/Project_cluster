#!/bin/sh
set -eu
cd "$(dirname "$0")"
. ./env.sh
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-/tmp/td1-jit}"
sha256sum -c SPLIT.sha256
sha256sum -c CORE.sha256
python td1_runs.py real
python td1_runs.py outer
python td1_runs.py synth
python diagnostics.py
python publish_td.py
python report_td.py
python verify_td.py
