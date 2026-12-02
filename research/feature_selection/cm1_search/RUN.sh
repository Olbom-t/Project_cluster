#!/usr/bin/env bash
# Run in the research environment of the pinned Project_cluster baseline.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
builddir=$(mktemp -d)
trap 'rm -rf "$builddir"' EXIT
g++ -std=c++17 -O3 census.cpp -o "$builddir/census"
g++ -std=c++17 -O3 layers.cpp -o "$builddir/layers"
python screening.py prepare
python binary.py
python screening.py fit
python export_core.py
for i in 3 5 7 14 17; do
    path="results/$i"
    "$builddir/census" "$path/pairs.txt" "$path/order.txt" > "$path/census.csv" 2> "$path/stats.txt"
    "$builddir/layers" "$path"
    cat "$path/pairs.txt" "$path/additional.txt" > "$path/all_pairs.txt"
    "$builddir/census" "$path/all_pairs.txt" "$path/order.txt" > "$path/all_census.csv" 2> "$path/all_stats.txt"
    "$builddir/layers" "$path" refine
    python panels.py "$i"
    for phase in historic final; do
        "$builddir/census" "$path/${phase}_pairs.txt" "$path/order.txt" > "$path/${phase}_census.csv" 2> "$path/${phase}_stats.txt"
    done
done
python screening.py global
python tables.py
