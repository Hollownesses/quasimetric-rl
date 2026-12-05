"""Paired changes in action gap and successor errors for the two route lengths."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def comparison(root, pairs, graphs):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.65))
    fig.subplots_adjust(left=.07, right=.98, bottom=.18, top=.78, wspace=.35)
    columns = (("gap", "Start action gap"), ("signed_short", "Short successor error"),
               ("signed_long", "Long successor error"))
    # Keep per-seed tracks visible under the heavier five-seed means.
    for ax, (key, title) in zip(axes, columns):
        target = next(iter(graphs.values()))["true_gap"] if key == "gap" else 0.
        ax.axhline(target, color="#5d6874", ls="--", lw=1.)
        for i, (length, color) in enumerate(zip(graphs, ("#00786e", "#b25422"))):
            x = np.array([0., 1.]) + (i - .5) * .065
            values = np.array([[r[key + "_old"], r[key + "_new"]] for r in pairs if r["length"] == length])
            ax.plot(x, values.T, color=color, alpha=.32, lw=.9, marker=".", ms=5)
            ax.plot(x, values.mean(axis=0), color=color, lw=2.1, marker=("o", "s")[i], ms=5,
                    label=f"{length} steps")
        ax.set(title=title, ylabel="Steps", xlim=(-.20, 1.20), xticks=[0, 1],
               xticklabels=["Original B", "Weighted B"])
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=.15)
        ax.margins(y=.12)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False)
    fig.savefig(root / "comparison.png", dpi=175, bbox_inches="tight", pad_inches=.12)
    plt.close(fig)
