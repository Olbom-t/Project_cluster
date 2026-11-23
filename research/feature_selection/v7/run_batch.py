"""Execute the frozen rule in dataset order; retain completed phases on resume."""

import argparse
from pathlib import Path
import json
import baseline
import experiment
from resolution import ROOT


def run(tables, key):
    out = ROOT / "results" / key
    if not (out / "lock.json").exists():
        experiment.prepare(tables, key)
    if not (out / "v5.json").exists():
        baseline.run(tables, key)
    if not (out / "points.csv").exists():
        experiment.run(tables, key, "fixed")
    if not (out / "nested.done").exists():
        experiment.run(tables, key, "nested")
        (out / "nested.done").write_text("completed\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tables")
    parser.add_argument("keys", nargs="+")
    args = parser.parse_args()
    for key in args.keys:
        run(args.tables, key)
