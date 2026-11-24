import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v8"))
from synthetic import generate as previous


def sample(sc, rep):
    if sc <= 8:
        c, y = previous(sc, 1000 + rep)
        targets = [(2, 3)] if sc == 2 else [(3, 4)] if sc in (3, 6, 7, 8) else []
        return c, y, targets
    rng = np.random.default_rng(748001 + 100 * sc + rep)
    n = 180
    y = np.arange(n) % (3 if sc in (9, 10, 13) else 4)
    rng.shuffle(y)
    if sc in (9, 10, 13):
        p = 0.15 + 0.55 * np.eye(3)[y]
    else:
        a = y // 2
        b = y % 2 if sc == 11 else (y % 2) ^ (y // 2)
        contrast = 0.16 if sc == 11 else 0.045
        p = np.column_stack(
            [
                0.16 + 0.18 * a,
                0.34 - 0.18 * a,
                0.25 + contrast * (b - 0.5),
                0.25 - contrast * (b - 0.5),
            ]
        )
    c = np.stack(
        [rng.multinomial(t, row) for t, row in zip(rng.integers(80, 801, n), p)]
    )
    if sc == 9:
        l = c[:, -1]
        return (
            np.column_stack(
                [c[:, :2], l // 3, (l + 1) // 3, l - (l // 3) - ((l + 1) // 3)]
            ),
            y,
            [(2, 3, 4)],
        )
    if sc in (10, 13):
        a, b, h = c.T
        if sc == 13:
            return np.column_stack([a, a, b, b, h, h]), y, [(0, 1), (2, 3), (4, 5)]
        return (
            np.column_stack([a // 2, a - a // 2, b // 2, b - b // 2, h]),
            y,
            [(0, 1), (2, 3)],
        )
    return c, y, []
