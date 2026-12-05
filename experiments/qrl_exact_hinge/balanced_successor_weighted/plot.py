"""Paired gap estimates and the effect of adding successor weights to balanced."""
import numpy as np

from experiments.qrl_exact_hinge.balanced.train import LABELS, SEEDS


def plot(root, endpoints, pairs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator, ScalarFormatter

    names = ("QRL, budget 0.05", "QRL, budget 0.0001", "Original scheme B")
    arm_styles = {
        "cheap": ("Cheap", "#687282", "o"),
        "balanced": ("Balanced", "#087875", "s"),
        "cheap_successor": ("Cheap + successor weights", "#5551a5", "^"),
        "combined": ("Balanced + successor weights", "#b34c2b", "D"),
    }
    rows = {(r["method"], r["seed"], r["arm"]): r for r in endpoints}
    gains = {(r["method"], r["seed"], r["control"]): r["gap_error_reduction"] for r in pairs}
    x = np.arange(len(SEEDS))
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.15), sharex=True)
    fig.subplots_adjust(left=.085, right=.982, top=.813, bottom=.11, hspace=.20, wspace=.30)
    lower = min(r["gap"] for r in endpoints) - .20
    upper = max(2., max(r["gap"] for r in endpoints)) + .20
    for col, (method, name) in enumerate(zip(LABELS, names)):
        ax, bar = axes[:, col]
        arms = [arm for arm in arm_styles if (method, SEEDS[0], arm) in rows]
        offsets = np.linspace(-.24, .24, len(arms))
        for i, seed in zip(x, SEEDS):
            ax.plot(i + offsets, [rows[method, seed, arm]["gap"] for arm in arms], lw=1., color="#a1a9b1", zorder=1)
        for arm, offset in zip(arms, offsets):
            _, color, marker = arm_styles[arm]
            ax.scatter(x + offset, [rows[method, s, arm]["gap"] for s in SEEDS], c=color, marker=marker, s=31, zorder=3)
        ax.axhline(2., color="#4f5760", ls="--", lw=.9)
        ax.axhline(0., color="#969da6", lw=.7)
        ax.set(ylim=(lower, upper), title=name)

        delta = [gains[method, s, "balanced"] for s in SEEDS]
        bar.bar(x, delta, width=.51, color=arm_styles["combined"][1])
        if method == "exact_hinge":
            bar.scatter(x, [gains[method, s, "cheap_successor"] for s in SEEDS],
                        color=arm_styles["cheap_successor"][1], marker="^", s=37, zorder=3)
        bar.axhline(0., color="#69727c", lw=.8)
        bar.yaxis.set_major_locator(MaxNLocator(5))
        bar.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
        for panel in (ax, bar):
            panel.set_xticks(x, SEEDS)
            panel.grid(axis="y", alpha=.17)
            panel.set_axisbelow(True)
            panel.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("Start action gap")
    axes[1, 0].set_ylabel("Absolute error reduction")
    fig.supxlabel("Paired initialization seed", y=.038)
    handles = [Line2D([], [], color=c, marker=m, lw=0, label=a) for a, c, m in arm_styles.values()]
    handles.append(Line2D([], [], color="#4f5760", ls="--", lw=.9, label="True gap +2"))
    fig.legend(handles=handles, ncol=3, loc="upper center", frameon=False)
    fig.text(.5, .869, "Bars compare the combination to balanced. Triangles in the B lower panel compare it to successor weights alone.",
             ha="center", fontsize=9.5)
    fig.savefig(root / "comparison.png", dpi=175)
    plt.close(fig)
