"""Checkpointed research entry point. Run stages in the order documented in RUN.md."""

import argparse
from study import *
from diagnostics12 import grid_diag, fresh_controls
from features12 import run, rostov
from replay12 import replay
from comparisons import main as compare, domain_effect


def main(stage):
    if stage == "diagnosis":
        from audit import diagnose

        diagnose()
        return
    if stage in ("dev", "fresh"):
        for sc in range(1, 9):
            for i in range(3 if stage == "dev" else 9):
                synth(stage, sc, i)
    if stage == "structure":
        for i in range(1, 13):
            historic(i)
        compare()
        domain_effect()
    if stage == "stability":
        for i in range(1, 13):
            grid_diag(i)
            for m in old.v.MODELS:
                for j in range(32 if i == 11 else 16):
                    outer(i, m, j)
    if stage == "synthetic-controls":
        from truth12 import main as truth_diagnostics

        truth_diagnostics()
        for sc in range(1, 9):
            for i in range(9):
                fresh_controls(sc, i)
    if stage == "features":
        for i in range(1, 13):
            run(i)
        rostov()
        for sc in range(1, 9):
            for j in (60, 61, 62):
                run(0, synthetic=(sc, j))
    if stage == "feature-replays":
        for j in range(32):
            for i in range(1, 13):
                if j >= 2 and i != 11:
                    continue
                for m in old.v.MODELS:
                    code = f"{i:02}_{m}_{j:02}"
                    if not (OUT / "B_choices" / f"{code}.csv").exists():
                        replay(i, m, j)
                        print("B", code, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "stage",
        choices=[
            "diagnosis",
            "dev",
            "fresh",
            "structure",
            "stability",
            "synthetic-controls",
            "features",
            "feature-replays",
        ],
    )
    main(ap.parse_args().stage)
