"""Recheck the most non-additive historical pair on three disjoint precinct folds."""

import sys
import json
from sklearn.model_selection import KFold
from model import (
    KEYS,
    MODELS,
    adjusted_rand_score,
    draw,
    fits,
    old,
    path,
    pd,
    project,
    read,
    save,
    shares,
)


def run(tables, key):
    out = path(key)
    archive = old.ROOT / "results" / key
    previous = pd.read_csv(archive / "interactions.csv")
    elected = previous.iloc[previous.interaction.abs().argmax()]
    spec = elected.spec
    singles = ["drop_" + str(j + 1) for j in old.removed(spec)]
    k = int(json.loads((archive / "locked.json").read_text())["k"])
    data = pd.read_csv(out / "feature_draws.csv")
    _, c, p, _ = read(tables, key)
    rows = []
    for fold, (_, te) in enumerate(KFold(3, shuffle=True, random_state=78441).split(c)):
        x = project(p[te], spec)
        ref = {a: y for a, _, y, _ in fits(old.dist(x), [k])}
        for model in MODELS:
            for rep in range(6):
                q = shares(
                    draw(
                        c[te],
                        110000 + 100 * fold + rep + 10000 * (model == "multi"),
                        model,
                    )
                )
                for a, _, z, _ in fits(old.dist(project(q, spec)), [k]):
                    one = (
                        data[
                            (data.fold == fold)
                            & (data.model == model)
                            & (data.rep == rep)
                            & (data.algorithm == a)
                        ]
                        .set_index("spec")
                        .ari
                    )
                    ari = adjusted_rand_score(ref[a], z)
                    rows.append(
                        dict(
                            fold=fold,
                            model=model,
                            algorithm=a,
                            rep=rep,
                            spec=spec,
                            old_interaction=elected.interaction,
                            delta_pair=ari - one.full,
                            interaction=ari
                            - one[singles[0]]
                            - one[singles[1]]
                            + one.full,
                        )
                    )
    save(out / "interactions.csv", rows)


if __name__ == "__main__":

    for key in KEYS:
        run(sys.argv[1], key)
