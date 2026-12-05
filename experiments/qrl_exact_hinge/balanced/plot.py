"""Paired endpoint gaps and changes in absolute error, in original cost units."""
import numpy as np

from experiments.qrl_exact_hinge.balanced.train import LABELS, SEEDS


def plot(root, pairs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    names = ("QRL, budget 0.05", "QRL, budget 0.0001", "Original scheme B")
    colors = ("#626e80", "#087875")
    x = np.arange(len(SEEDS))
    lookup = {(r["method"], r["seed"]): r for r in pairs}
    fig, axes = plt.subplots(2, 3, figsize=(11.8, 5.65), sharex=True, sharey="none")
    fig.subplots_adjust(left=.081, right=.985, top=.82, bottom=.12, hspace=.16, wspace=.25)
    lower = min(-.1, min(min(r["gap_cheap"], r["gap_balanced"]) for r in pairs)) - .16
    upper = max(2., max(max(r["gap_cheap"], r["gap_balanced"]) for r in pairs)) + .21
    for col, (method, name) in enumerate(zip(LABELS, names)):
        ax, bar = axes[:, col]
        rows = [lookup[method, seed] for seed in SEEDS]
        for i, r in zip(x, rows):
            ax.plot([i - .13, i + .13], [r["gap_cheap"], r["gap_balanced"]], lw=1.1, color="#8d96a1")
        for arm, offset, c, marker in zip(("cheap", "balanced"), (-.13, .13), colors, ("o", "D")):
            ax.scatter(x + offset, [r["gap_" + arm] for r in rows], c=c, marker=marker, s=27, zorder=3)
        ax.axhline(2., color="#4f5760", ls="--", lw=.9)
        ax.axhline(0., color="#969da6", lw=.7)
        ax.set(ylim=(lower, upper), title=name)
        gain = np.array([r["gap_error_reduction"] for r in rows])
        bar.bar(x, gain, width=.54, color=[colors[1] if g >= 0. else "#be6b43" for g in gain])
        bar.axhline(0., color="#69727c", lw=.8)
        bar.yaxis.set_major_locator(MaxNLocator(5))
        for panel in (ax, bar):
            panel.set_xticks(x, SEEDS)
            panel.grid(axis="y", alpha=.16)
            panel.set_axisbelow(True)
            panel.spines[["top", "right"]].set_visible(False)
        if col == 0:
            ax.set_ylabel("Start action gap")
            bar.set_ylabel("Absolute error reduction")
    fig.supxlabel("Paired initialization seed", y=.035, fontsize=10.5)
    legend = [Line2D([], [], color=c, marker=m, lw=0, label=a) for c, m, a in
              zip(colors, ("o", "D"), ("cheap", "balanced"))]
    legend.append(Line2D([], [], color="#4f5760", ls="--", label="True gap +2"))
    fig.legend(handles=legend, loc="upper center", ncol=3, frameon=False)
    fig.text(.53, .91, "Bottom panels use separate scales. Positive values mean balanced is closer to +2.",
             ha="center", fontsize=9.8)
    fig.savefig(root / "paired_gaps.png", dpi=175)
    plt.close(fig)
