from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "local_graph"))
from graph import (
    old,
    np,
    pd,
    load,
    feat,
    study,
    setting,
    key,
    evaluate,
    extra,
    risks,
    screen,
    scales,
    jac,
    fast,
    pack,
    metrics,
    passes,
    write,
)
from scipy.spatial.distance import pdist
from scipy.cluster.hierarchy import linkage, cut_tree
from itertools import combinations
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor, as_completed
import time

SC = [f"Блок N{n} S{s} V{v}" for n in (60, 800) for s in (4, 12) for v in (0, 12)] + [
    "Точные дубликаты",
    "Почти пропорциональный блок",
    "Редкий подтип",
    "Перекрёстные оси",
    "Два избыточных блока",
    "Вложенные типы",
    "Градиент",
    "Эмпирический фон П",
    "Эмпирический фон Д",
]


def generate(sc, j, phase):
    rng = np.random.default_rng(np.random.SeedSequence([804932, sc, j, phase]))
    n = 100
    N = rng.integers(250, 800, n)
    z = np.repeat([0, 1], [55, 45])
    rng.shuffle(z)
    u = 2 * z - 1

    def matrix(a):
        return np.tile(np.array(a, dtype=float), (n, 1))

    def wiggle(sd):
        return rng.uniform(-sd, sd, n)

    info = (1, 2, 12)
    if sc < 8:
        size = (60, 800)[sc // 4]
        sep = (0.04, 0.12)[sc // 2 % 2]
        amp = (0, 0.12)[sc % 2]
        N = rng.integers(size // 2, 3 * size // 2, n)
        p = matrix([0.34, 0.31, 0.18, 0.17])
        shift = u * sep / 2 + wiggle(0.026)
        v = wiggle(amp)
        p[:, 0] += shift
        p[:, 1] -= shift
        p[:, 2] += v
        p[:, 3] -= v
    elif sc in (8, 9):
        p = matrix([0.48, 0.32, 0.10, 0.06, 0.04])
        v = u * 0.09 + wiggle(0.03)
        p[:, 0] += v
        p[:, 1] -= v
        b = wiggle(0.04)
        p[:, 2] -= b
        p[:, 3:] += b[:, None] * [0.6, 0.4]
        if sc == 9:
            e = wiggle(0.004)
            p[:, 3] += e
            p[:, 4] -= e
        else:
            p[:, 3] = p[:, 4] = (p[:, 3] + p[:, 4]) / 2
            orig = np.array(
                [
                    rng.multinomial(int(m), [a, b, h, d + e])
                    for m, (a, b, h, d, e) in zip(N, p)
                ]
            )
            c = np.c_[2 * orig[:, :3], orig[:, 3], orig[:, 3]]
            return c, p, z, (1, 2, 4, 24)
        info = (1, 2, 4, 24)
    elif sc in (10, 11, 13):
        small = (
            np.tile([0, 1], n // 2)
            if sc == 11
            else np.repeat([0, 1], [92, 8] if sc == 10 else [70, 30])
        )
        rng.shuffle(small)
        z = 2 * z + small
        p = matrix([0.38, 0.32, 0.17, 0.13])
        v = u * 0.10 + wiggle(0.035)
        w = (2 * small - 1) * (0.075 if sc == 11 else 0.022) + wiggle(0.017)
        p[:, 0] += v
        p[:, 1] -= v
        p[:, 2] += w
        p[:, 3] -= w
        info = (1, 4)  # both independent contrasts, half the original TV scale
    elif sc == 12:
        p = matrix([0.32, 0.26, 0.14, 0.11, 0.10, 0.07])
        v = u * 0.06 + wiggle(0.03)
        p[:, 0] += v
        p[:, 1] -= v
        for k, amp in [(2, 0.09), (4, 0.06)]:
            e = wiggle(amp)
            p[:, k] += e
            p[:, k + 1] -= e
        info = (1, 2, 12, 48)
    elif sc == 14:
        z = None
        p = matrix([0.4, 0.3, 0.16, 0.14])
        v = wiggle(0.14)
        w = wiggle(0.07)
        p[:, 0] += v
        p[:, 1] -= v
        p[:, 2] += w
        p[:, 3] -= w
    else:
        _, data, _, _, _ = load(2 if sc == 15 else 1)
        ii = rng.integers(len(data), size=n)
        cc = data[ii]
        N = cc.sum(1)
        p = (cc + 0.5) / (N[:, None] + cc.shape[1] * 0.5)
        lead = np.argsort(
            -((data / data.sum(1, keepdims=True)).mean(0)), kind="stable"
        )[:2]
        a, b = lead
        p[:, a] *= np.exp(u * 0.45)
        p[:, b] *= np.exp(-u * 0.45)
        p /= p.sum(1, keepdims=True)
        info = tuple(
            sorted(
                [
                    1 << int(a),
                    1 << int(b),
                    (1 << p.shape[1]) - 1 - (1 << int(a)) - (1 << int(b)),
                ]
            )
        )
    return np.stack([rng.multinomial(int(m), q) for m, q in zip(N, p)]), p, z, info


@lru_cache(None)
def all_masks(d):
    states = {()}
    for j in range(d):
        e = 1 << j
        prev = states.copy()
        for s in prev:
            states.add(tuple(sorted((*s, e))))
            for b in s:
                states.add(tuple(sorted((set(s) - {b}) | {b | e})))
    return {s for s in states if s and 0 < old.coords(s, d) < d - 1}


def ext(s, order):
    return old.name(old.remap(s, order))


def runjobs(fun, args):
    with ProcessPoolExecutor(2) as pool:
        for f in as_completed([pool.submit(fun, *a) for a in args]):
            print(f.result(), flush=True)
