#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python sweep.py
python confirm_layer.py
python sample_native.py
python assignment_audit.py
python fixed_labels.py
python pair_losses.py
python contrast.py
python noise_control.py
python verify.py
python publish.py
python write_report.py
