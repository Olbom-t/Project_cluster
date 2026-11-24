import itertools
import pandas as pd
from pilot import tables
from search import ROOT, v, atom, parts, coords, name
from oracle9 import probe


def family(s, d):
    if sum(s) == sum(atom(d)):
        return [
            tuple(sorted(sum(s[j] for j in range(len(s)) if b >> j & 1) for b in u))
            for u in parts(atom(len(s)))
            if len(u) > 1
        ]
    return [
        tuple(z) for k in range(1, len(s) + 1) for z in itertools.combinations(s, k)
    ]


def main():
    rows = []
    for key in ["09", "12"]:
        _, c, _, _ = v.read_data(tables, key)
        d = c.shape[1]
        path = ROOT / "results" / key
        ini = (
            pd.read_csv(path / "decisions.csv", dtype={"s": str})
            .query('mode=="adaptive" and direction=="cluster" and strict==False')
            .iloc[0]
        )
        m = pd.read_csv(path / "metrics.csv", dtype={"s": str})
        ref = m[m.s == name(atom(d))].iloc[0]
        s = tuple(map(int, ini.s.split(".")))
        states = family(s, d)
        for z in states:
            out = probe(
                c,
                None,
                z,
                (ini.alg, int(ini.k)),
                (ref.alg, int(ref.k)),
                0.05 / len(states),
                71000000,
                32,
            )
            rows.append(
                dict(
                    key=key,
                    initial=name(s),
                    dim=coords(z, d),
                    states=len(states),
                    **out,
                )
            )
    pd.DataFrame(rows).to_csv(ROOT / "results" / "closure.csv", index=False)


if __name__ == "__main__":
    main()
