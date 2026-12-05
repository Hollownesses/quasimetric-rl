"""Cross-length tables and paired action-gap figure for the cheap graphs."""
import numpy as np

from experiments.qrl_exact_hinge.balanced.train import LABELS, SEEDS


SIZES = (64, 128, 256)
ARMS = ("mu", "nu")


def expected_keys():
    return {(n, m, a, s) for n in SIZES for m in LABELS for a in ARMS for s in SEEDS
            if n != 256 or a == "mu" or m == "exact_hinge"}


def tables(rows):
    index = {(r["nodes"], r["method"], r["arm"], r["seed"]): r for r in rows}
    if set(index) != expected_keys() or len(index) != len(rows):
        raise ValueError("expected exactly five seeds for each measured length, method and distribution")
    lengths = {r["nodes"]: r["length"] for r in rows}
    summary, paired = [], []
    for base in LABELS:
        for arm in ARMS:
            for n in SIZES:
                group = [index[n, base, arm, s] for s in SEEDS if (n, base, arm, s) in index]
                result = dict(nodes=n, length=lengths[n], method=base, arm=arm, runs=len(group),
                              correct=sum(r["route"] == "short" for r in group) if group else None,
                              within_0p2=sum(r["gap_error"] < .2 for r in group) if group else None)
                for key in ("d_short", "d_long", "gap", "gap_error", "mu_mae", "nu_mae", "max_query_error", "remaining_mae"):
                    result[key] = float(np.mean([r[key] for r in group])) if group else None
                summary.append(result)
            for seed in SEEDS:
                line = dict(method=base, arm=arm, seed=seed)
                for n in SIZES:
                    endpoint = index.get((n, base, arm, seed))
                    line[f"origin_{n}"] = endpoint["origin"] if endpoint else "not_run"
                    for key in ("d_short", "d_long", "gap", "gap_error", "route"):
                        line[f"{key}_{n}"] = endpoint[key] if endpoint else None
                paired.append(line)
    return summary, paired


def plot(root, rows, graphs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.6), sharey=True, layout="constrained")
    titles = ("Wide-budget QRL", "Tight-budget QRL", "Scheme B")
    for ax, base, title in zip(axes, LABELS, titles):
        ax.axhline(2., color="#45505e", linestyle="--", linewidth=1.)
        ax.axhline(0., color="#9099a1", linewidth=.8)
        for arm, label, color, marker in (("mu", "Original", "#9f521d", "s"),
                                          ("nu", "Successor-weighted", "#00756e", "o")):
            x, means, lo, hi = [], [], [], []
            for i, n in enumerate(SIZES):
                gaps = [r["gap"] for r in rows if (r["nodes"], r["method"], r["arm"]) == (n, base, arm)]
                if gaps:
                    x.append(i)
                    means.append(np.mean(gaps))
                    lo.append(min(gaps))
                    hi.append(max(gaps))
            ax.fill_between(x, lo, hi, color=color, alpha=.16)
            ax.plot(x, means, color=color, marker=marker, lw=2, markersize=5, label=label)
        ax.set(title=title, xlabel="Route lengths (steps)", xticks=range(len(SIZES)),
               xticklabels=[graphs[n]["length"] for n in SIZES], xlim=(-.12, 2.12))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.15)
    axes[0].set_ylabel("Start action gap (steps)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=2, frameon=False)
    fig.savefig(root / "action_gap_by_length.png", dpi=175, bbox_inches="tight")
    plt.close(fig)
