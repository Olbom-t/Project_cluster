#!/bin/sh
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python study13.py
python prefix13.py
python controls.py
python forecast.py
python distance_control.py
python screen.py
python sev_replay.py
python peers.py
python matched.py
python same_seed.py
python relative.py
python external_controls.py
python truth_scale.py
python summarize.py
python verify.py
