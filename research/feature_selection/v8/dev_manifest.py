"""Development CLI replay using only an already audited historical table."""

from pathlib import Path
import csv, json, sys
from method import ROOT


def prepare(tables, key):
    meta = json.loads((ROOT.parent / "v4" / "results" / key / "input.json").read_text())
    path = (tables / meta["file"]).resolve()
    with path.open(encoding="utf-8-sig") as f:
        h = next(csv.reader(f))
    return {
        "file": str(path),
        "sha256": meta["sha256"],
        "encoding": "utf-8-sig",
        "delimiter": ",",
        "id": "uik",
        "valid": "valid",
        "votes": [x for x in h if x.startswith("votes |")],
    }


if __name__ == "__main__":
    Path(sys.argv[3]).write_text(
        json.dumps(
            {"theta": None, "files": [prepare(Path(sys.argv[1]), sys.argv[2])]},
            ensure_ascii=False,
        )
    )
