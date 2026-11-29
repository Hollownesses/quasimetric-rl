"""Fixed endpoints and the range of the eleven final snapshots for each seed."""
import numpy as np


def comparison(root, endpoints, tails):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import ScalarFormatter

    seeds = [r["seed"] for r in tails]
    ends = {(r["seed"], r["arm"]): r for r in endpoints}
    series = (("d_short", "Short successor distance (truth 126)"),
              ("d_long", "Long successor distance (truth 128)"),
              ("gap", "Start action gap (truth +2)"),
              ("mu_mae", "MAE under the original query distribution"),
              ("other_long_mae", "Unweighted MAE on 55 other long queries"),
              ("other_long_max", "Maximum error on 55 other long queries"))
    arms = (("mu", "old", -.13, "#5a6677", "o"), ("nu", "new", .13, "#b15025", "D"))
    fig, axes = plt.subplots(2, 3, figsize=(12.7, 6.6), sharex=True)
    fig.subplots_adjust(left=.08, right=.985, top=.855, bottom=.11, wspace=.3, hspace=.36)
    for ax, (key, title) in zip(axes.flat, series):
        for i, seed in enumerate(seeds):
            a, b = (ends[seed, k][key] for k in ("mu", "nu"))
            ax.plot([i - .13, i + .13], [a, b], color="#8993a0", lw=1.1, zorder=1)
        for arm, name, offset, color, marker in arms:
            x = np.arange(len(seeds)) + offset
            y = [ends[s, arm][key] for s in seeds]
            lo = [r[f"{key}_{name}_min"] for r in tails]
            hi = [r[f"{key}_{name}_max"] for r in tails]
            ax.vlines(x, lo, hi, color=color, lw=1.4)
            ax.hlines(lo, x - .045, x + .045, color=color, lw=1)
            ax.hlines(hi, x - .045, x + .045, color=color, lw=1)
            ax.scatter(x, y, color=color, marker=marker, s=37, zorder=3)
        if key == "d_short":
            ax.axhline(126., lw=.9, color="#79818a", ls=":")
        ax.set_title(title, fontsize=10.3, loc="left")
        ax.set_xticks(np.arange(len(seeds)), seeds)
        ax.set_xlim(-.5, len(seeds) - .5)
        ax.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
        ax.grid(axis="y", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1, 1].set_xlabel("Paired initialization seed")
    fig.supylabel("Cost units", fontsize=11)
    handles = [Line2D([], [], ls="none", marker=marker, color=color, label=label)
               for (_, _, _, color, marker), label in zip(arms, ("Original B (μ)", "Successor-weighted B (ν)"))]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(.5, 1.))
    fig.text(.5, .919, "Points show update 15,000. Whiskers span the 11 snapshots from update 14,000 to 15,000.",
             ha="center", fontsize=10, color="#414851")
    fig.savefig(root / "comparison.png", dpi=175)
    plt.close(fig)
