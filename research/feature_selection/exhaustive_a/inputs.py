from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
AREA = HERE.parent
sys.path.insert(0, str(AREA / "type_definition"))
from td1_runs import src, real_dir, old, pd, np, DEV

IDS = (2, 3, 5, 6, 7, 10, 14, 16, 17, 19)
assert tuple(DEV) == IDS
