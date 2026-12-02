"""Recount all native certificates in reverse coordinate order, without refitting."""

from pathlib import Path
import tempfile
import subprocess
import pandas as pd

HERE = Path(__file__).resolve().parent
IDS = (3, 5, 7, 14, 17)
with tempfile.TemporaryDirectory() as tmp:
    exe = Path(tmp) / "census"
    subprocess.run(
        ["g++", "-std=c++17", "-O3", str(HERE / "census.cpp"), "-o", str(exe)],
        check=True,
    )
    for i in IDS:
        directory = HERE / "results" / str(i)
        order = Path(tmp) / "reverse.txt"
        order.write_text(
            " ".join(reversed((directory / "order.txt").read_text().split()))
        )
        value = subprocess.run(
            [exe, directory / "final_pairs.txt", order], capture_output=True, check=True
        )
        assert value.stdout == (directory / "final_census.csv").read_bytes()
        ledger = pd.read_csv(HERE / "results" / "dimensions.csv").query("id==@i")
        assert (
            ledger.total == ledger.pair_ruled + ledger.point_ruled + ledger.open
        ).all()
        assert ledger.total.sum() == 1382958528
        print(i, "OK", flush=True)
