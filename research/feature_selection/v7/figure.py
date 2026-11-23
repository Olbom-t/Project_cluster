"""Show the change in mean ARI on the same eight outer perturbations."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def draw():
    df = pd.read_csv(ROOT / "SUMMARY.csv").sort_values("id")
    y = np.arange(len(df))
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.8), sharey=True)
    names = df.region + ", " + df.election
    for ax, scenario, heading in zip(
        axes,
        ("hyper", "multi"),
        ("Гипергеометрическая модель", "Мультиномиальная модель"),
    ):
        base = df["same_draw_fixed_" + scenario]
        retuned = df["outer_" + scenario]
        ax.hlines(
            y,
            np.minimum(base, retuned),
            np.maximum(base, retuned),
            color="#8b9fa5",
            linewidth=2,
        )
        ax.scatter(base, y, s=48, facecolors="white", edgecolors="#513e52", zorder=3)
        ax.scatter(retuned, y, s=24, color="#08626b", marker="D", zorder=4)
        ax.set_title(heading, fontsize=11, loc="left")
        ax.set_xlim(-0.01, 1.01)
        ax.set_xticks(np.linspace(0, 1, 6))
        ax.set_xlabel("Средний ARI")
        ax.grid(axis="x", color="#e1e7e7")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(y, names)
    axes[0].invert_yaxis()
    fig.suptitle(
        "Воспроизводимость при повторном выборе алгоритма и k",
        x=0.03,
        ha="left",
        fontsize=15,
    )
    handles = [
        Line2D(
            [],
            [],
            marker="o",
            color="#513e52",
            markerfacecolor="white",
            linestyle="none",
            label="Параметры фиксированы",
        ),
        Line2D(
            [],
            [],
            marker="D",
            color="#08626b",
            linestyle="none",
            label="Параметры выбраны заново",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0.23, 0.01),
        ncol=2,
        frameon=False,
    )
    fig.subplots_adjust(left=0.27, right=0.97, top=0.84, bottom=0.17, wspace=0.15)
    fig.savefig(ROOT / "retuning.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    draw()
