"""Draw paired feature-ablation estimates on a common ARI scale."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from present import REGIONS, ROOT


def main():
    fig, axes = plt.subplots(1, 3, figsize=(15, 6.4), sharex=True, layout="constrained")
    for ax, (key, region) in zip(axes, REGIONS.items()):
        data = pd.read_csv(ROOT / "results" / key / "features.csv")
        ys = np.arange(len(data))
        ax.axvspan(-0.02, 0.02, color="#eeeeea")
        ax.axvline(0, color="#4d5556", lw=0.8)
        for phase, offset, color, label in [
            ("hold", -0.14, "#16737a", "Отложенные УИК"),
            ("all", 0.14, "#b15a37", "Все УИК"),
        ]:
            values = data[phase + "_hyper_delta"].to_numpy()
            lower = data[phase + "_hyper_lo"].to_numpy()
            upper = data[phase + "_hyper_hi"].to_numpy()
            ax.errorbar(
                values,
                ys + offset,
                xerr=[values - lower, upper - values],
                fmt="o",
                color=color,
                ms=3.5,
                lw=1,
                label=label,
            )
        ax.set_title(region, loc="left", fontsize=13)
        ax.set_yticks(ys, data.short)
        ax.set_ylim(13.7, -0.75)
        ax.grid(axis="x", alpha=0.18)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0, labelsize=9)
        ax.set_xlabel("ΔARI после удаления")
    axes[-1].legend(loc="center", frameon=False)
    fig.suptitle(
        "Влияние исключения одного признака на гипергеометрическую устойчивость",
        fontsize=16,
    )
    fig.savefig(ROOT / "ablation.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    main()
