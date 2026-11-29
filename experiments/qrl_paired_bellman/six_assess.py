"""Reload paired six-node networks, audit target ages and measure delivered distances."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from experiments.neural_calibrated_max import train as shared
from experiments.qrl_exact_hinge import six_assess as old
from experiments.qrl_exact_hinge.certificates import CertificateGraph
from experiments.qrl_paired_bellman.support import (
    BellmanSupport, MODES, REFRESH, objective, residual_metrics,
)
from mechanism_suite.io import read_json, write_json


SCHEME_B = old.REPO / "results/qrl_exact_hinge_20261129/six_node_neural"


def assess_frozen(raw, saved, support, weights, mode):
    """Independently reconstruct all recorded losses, including the final old target."""
    for start in range(0, len(raw)-1, REFRESH):
        # Training stores detached FP32 one-step targets; score those same targets in FP64.
        frozen = support.backup(raw[start:start+1].astype(np.float32)).astype(float)
        stop = start + REFRESH + int(start + REFRESH == len(raw)-1)
        error = raw[start:stop] - frozen
        base = (error**2) @ weights[0]
        _, u, v = support.pairs.T
        separate = np.mean(error[:, u]**2 + error[:, v]**2, axis=1)
        pair = np.mean((error[:, u] - error[:, v])**2, axis=1)
        calc = objective(mode, (base, separate, pair))
        np.testing.assert_allclose(calc, saved[start:stop], atol=1e-12, rtol=3e-6)
    return float(calc[-1])


def plot(root, curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(9.5, 5.8), sharex=True, sharey="row", constrained_layout=True)
    colors = ("#526377", "#c07822", "#007e78")
    for col, query in enumerate(("u_heavy", "v_heavy")):
        axes[0, col].set_title(query[0].upper() + "-heavy queries")
        for mode, color, label in zip(MODES, colors, ("Plain", "Separate", "Paired")):
            gap, error = curves[query, mode]
            take = np.arange(0, len(gap), 10)
            axes[0, col].plot(take, gap[take], label=label, color=color, lw=.85)
            axes[1, col].plot(take, np.maximum(error[take], 1e-8), color=color, lw=.85)
        axes[0, col].axhline(.25, ls=":", lw=1., color="black", label="True gap")
        axes[0, col].axhline(0., lw=.6, color="black")
        axes[1, col].axhline(.025, ls=":", lw=1., color="black", label="0.025 threshold")
        axes[1, col].set_yscale("log")
        axes[1, col].set_xlabel("Adam updates")
        for ax in axes[:, col]:
            ax.set_xlim(0, 10000)
            ax.grid(axis="y", alpha=.15)
    axes[0, 0].set_ylabel("Start action gap (b minus a)")
    axes[1, 0].set_ylabel("Maximum query error")
    axes[0, 0].legend(ncol=2, fontsize=8, frameon=False)
    axes[1, 1].legend(fontsize=8, frameon=False)
    fig.savefig(root / "training.png", dpi=165)
    plt.close(fig)


def run(root):
    torch.set_num_threads(1)
    config = read_json(root / "config.json")
    groups = read_json(root / "completed.json")["groups"]
    assert len(groups) == 6 and all(r["refreshes"] == 400 for r in groups)
    initial = torch.load(root / "initial.pt", map_location="cpu", weights_only=True)
    initial_hash = shared.state_hash(initial)
    first = old.forward(initial, config)
    goal = config["goal"]
    support = BellmanSupport(len(first), config["src"], config["dst"], config["costs"], [goal])
    pair = support.edges[0]
    archived = {}
    with (SCHEME_B / "endpoints.csv").open() as f:
        for row in csv.DictReader(f):
            archived[row["method"], row["query"]] = row
    checks, rows, curves = {}, [], {}
    for directory in (old.HISTORICAL, old.SCHEME_A, SCHEME_B, root):
        saved = read_json(directory / "config.json")
        assert shared.state_hash(torch.load(directory / "initial.pt", weights_only=True)) == initial_hash
        assert all(config[k] == saved[k] for k in shared.CONFIG.keys() - {"groups", "penalty"})
        for name, mode, query in saved["groups"]:
            if mode == "mean":  # This other archived penalty is distinct from the original QRL budget.
                continue
            path = directory / name
            raw, losses, _ = old.replay(path, mode, query, config, initial, first)
            excess = np.maximum(raw[:, support.src, support.dst] / support.costs - 1., 0.)
            scale = np.ones(len(raw))
            if mode == "max":
                scale += excess.max(axis=1)
            elif mode == "scheme_a":
                scale += np.linalg.norm(excess, axis=1)
            values = raw[:, :, goal] / scale[:, None]
            mu = np.zeros((1, support.n))
            mu[0, config["query_sources"]] = config["queries"][query]
            graph = CertificateGraph(support.src, support.dst, support.costs, config["edge_probability"], [goal], mu)
            truth = graph.truth[0]
            err = np.abs(values - truth)
            maximum = err[:, mu[0] > 0].max(1)
            a, b = pair
            gap = support.costs[b] - support.costs[a] + values[:, support.dst[b]] - values[:, support.dst[a]]
            curves[query, mode] = gap, maximum
            frozen = assess_frozen(values, losses, support, mu, mode) if mode in MODES else None
            last = values[-1:]
            rollout = old.greedy_rollout(config, raw[-1] / scale[-1])
            row = dict(query=query, method=mode, **graph.action(last, 0, pair),
                       cost=rollout["cost"], **graph.distances(last), F=frozen,
                       **residual_metrics(support, last, mu, support.pairs),
                       last_1000_correct=int(sum(gap[-1000:] > 0)), last_1000_strict=int(sum(maximum[-1000:] < .025)))
            if mode not in MODES:
                ref = archived[mode, query]
                keys = ("action_gap", "d_a", "d_b", "max_query_error", "weighted_mae")
                np.testing.assert_allclose([row[k] for k in keys], [float(ref[k]) for k in keys], atol=1e-10, rtol=0.)
                assert row["cost"] == float(ref["route_cost"])
            checks[name] = dict(checkpoint_sha256=shared.sha256(path / "endpoint.pt"), rollout=rollout,
                                last_round_start=9975 if mode in MODES else None)
            rows.append(row)
    assert len(rows) == 14
    old.write_csv(root / "endpoints.csv", rows)
    write_json(root / "verification.json", dict(initial_sha256=initial_hash, groups=checks))
    plot(root, curves)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    run(parser.parse_args().root)
