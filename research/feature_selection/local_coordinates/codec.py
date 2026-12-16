"""Use the published G dictionaries without any training. Input order: G block totals."""

from pathlib import Path
import numpy as np, json
from model import encode, decode

file = Path(__file__).parent / "results" / "G_models.json"


def dictionary(i, group):
    raw = next(
        x for x in json.loads(file.read_text()) if (x["id"], x["group"]) == (i, group)
    )
    for k in ["V", "W", "mu", "eig"]:
        raw[k] = np.asarray(raw[k], float)
    raw["decoder"] = {int(k): np.asarray(v) for k, v in raw["decoder"].items()}
    return raw


def compress(i, group, totals, d=3):
    """Fixed group, block totals (or shares), return at most d scalar scores."""
    if d not in range(4):
        raise ValueError("d=0..3")
    model = dictionary(i, group)
    return encode(np.atleast_2d(totals), model)[:, :d]


def restore(i, group, scores):
    model = dictionary(i, group)
    z = np.atleast_2d(np.asarray(scores, float))
    if z.shape[1] > len(model["eig"]) or not np.isfinite(z).all():
        raise ValueError("Invalid scores")
    return decode(z, model, z.shape[1])


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Декодирование профиля по архивной группе и локальным координатам G"
    )
    parser.add_argument("id", type=int)
    parser.add_argument("group", type=int)
    parser.add_argument("scores", type=float, nargs="*")
    args = parser.parse_args()
    print(" ".join(f"{v:.8f}" for v in restore(args.id, args.group, args.scores)[0]))
