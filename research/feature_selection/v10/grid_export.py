from experiments import *


def export(key):
    _, c, _ = data(key)
    tr = Trial(c)
    base = select_grid(tr.stage(tr.bits))
    rows = [
        dict(
            **compact(r),
            spec=name(s),
            dim=coords(s, tr.d),
            proxy_short=s in tr.short,
            from_9=s in historical(tr.d),
            violations=tr.proxyviol(r, base),
        )
        for s in sorted(tr.candidates)
        for r in tr.stage(s)
    ]
    save(rows, OUT / "grid", key)


if __name__ == "__main__":
    import sys

    for k in sys.argv[1:]:
        export(k)
