"""Replay all ten six-node endpoints and check B2–B5 on the complete B traces."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.neural_calibrated_max import train as shared
from experiments.qrl_exact_hinge.certificates import CertificateGraph
from mechanism_suite.io import read_json, write_json

sys.path.insert(0, str(Path(shared.__file__).resolve().parent))
from evaluate import greedy_rollout


REPO = Path(shared.__file__).resolve().parents[2]
HISTORICAL = REPO / "results/neural_calibrated_max_20261119"
SCHEME_A = REPO / "results/qrl_feasible_normalization_20261129/six_node_neural"


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def forward(state, config):
    model = shared.make_model()
    model.load_state_dict(state)
    return shared.distance_matrix(model(torch.tensor(config["observations"]))).numpy()


def replay(path, method, query, config, initial, first):
    ck = torch.load(path / "endpoint.pt", map_location="cpu", weights_only=True)
    train = read_json(path / "training.json")
    assert ck["step"] == config["updates"] == 10000 and (ck["aggregation"], ck["query"]) == (method, query)
    assert train["initial_sha256"] == shared.state_hash(initial) and train["final_sha256"] == shared.state_hash(ck["model"])
    assert [int(o["step"]) for o in ck["optimizer"]["state"].values()] == train["optimizer_steps"] == [10000] * 6
    assert all(not torch.equal(ck["model"][k], initial[k]) for k in initial if k.endswith("weight"))
    with np.load(path / "trace.npz") as trace:
        np.testing.assert_array_equal(trace["step"], np.arange(10001))
        raw, losses = trace["distances"].astype(float), trace["loss"]
    np.testing.assert_array_equal(raw[0], first)
    np.testing.assert_array_equal(raw[-1], forward(ck["model"], config))
    assert raw.min() >= 0 and not np.diagonal(raw, axis1=1, axis2=2).any()
    assert np.max(raw[:, :, None, :] - raw[:, :, :, None] - raw[:, None, :, :]) < 2e-6
    return raw, losses, train["final_sha256"]


def plot(root, curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = dict(qrl="#53565d", mean="#b7a18b", max="#bf7023", scheme_a="#1b8390", scheme_b="#544db3")
    labels = dict(qrl="QRL (budget)", mean="Mean square (fixed)", max="Calibrated max", scheme_a="Scheme A", scheme_b="Scheme B")
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True, sharey="row", constrained_layout=True)
    for col, query in enumerate(("u_heavy", "v_heavy")):
        axes[0, col].set_title(query[0].upper() + "-heavy queries")
        for method in colors:
            errors, gap = curves[query, method]
            steps = np.arange(0, len(errors), 10)
            for ax, series in zip(axes[:, col], (errors, gap)):
                ax.plot(steps, series[steps], color=colors[method], lw=1.1 if method == "scheme_b" else .75,
                        alpha=1 if method == "scheme_b" else .78, label=labels[method])
        axes[0, col].set_yscale("log")
        axes[0, col].axhline(.025, ls=":", color="black", lw=.8)
        axes[1, col].axhline(.25, ls=":", color="black", lw=.8)
        axes[1, col].axhline(0., color="black", lw=.6)
        axes[1, col].set_xlabel("Adam updates")
        for ax in axes[:, col]:
            ax.set_xlim(0, 10000)
            ax.grid(axis="y", alpha=.16)
    axes[0, 0].set_ylabel("Maximum covered query error")
    axes[1, 0].set_ylabel("Start action gap (b minus a)")
    axes[0, 0].legend(frameon=False, fontsize=8, ncol=2)
    fig.savefig(root / "training.png", dpi=165)
    plt.close(fig)


def run(root):
    torch.set_num_threads(1)
    config = read_json(root / "config.json")
    assert read_json(root / "completed.json")["updates"] == 40000
    initial = torch.load(root / "initial.pt", map_location="cpu", weights_only=True)
    first = forward(initial, config)
    src, dst, costs = (np.asarray(config[k]) for k in ("src", "dst", "costs"))
    goal = config["goal"]
    pair = np.flatnonzero(src == 0)
    rows, certs, curves, audit_checks = [], [], {}, {}
    with (SCHEME_A / "summary.csv").open() as f:
        old_rows = {r["name"]: r for r in csv.DictReader(f)}
    for base in (HISTORICAL, SCHEME_A, root):
        old_cfg = read_json(base / "config.json")
        for key in shared.CONFIG.keys() - {"penalty", "groups"}:
            assert config[key] == old_cfg[key]
        assert shared.state_hash(torch.load(base / "initial.pt", weights_only=True)) == shared.state_hash(initial)
        for name, method, query in old_cfg["groups"]:
            path = base / name
            raw, recorded_loss, digest = replay(path, method, query, config, initial, first)
            local = raw[:, src, dst]
            relative = np.maximum(local / costs - 1., 0.)
            scale = np.ones(len(raw))
            if method == "scheme_a":
                scale += np.linalg.norm(relative, axis=1)
            elif method in ("mean", "max"):
                scale += relative.max(axis=1)
            mu = np.zeros((1, len(config["nodes"])))
            mu[0, config["query_sources"]] = config["queries"][query]
            graph = CertificateGraph(src, dst, costs, config["edge_probability"], [goal], mu, tol=2e-6)
            values = raw[:, :, goal] / scale[:, None]
            difference = abs(values - graph.truth)
            errors, mae = difference[:, graph.covered[0]].max(1), difference @ mu[0]
            gap = costs[pair[1]] - costs[pair[0]] + values[:, dst[pair[1]]] - values[:, dst[pair[0]]]
            curves[query, method] = errors, gap
            end = graph.action(values[-1:], 0, pair)
            route = greedy_rollout(config, raw[-1] / scale[-1])
            base_row = dict(seed=config["seed"], query=query, method=method, **end,
                route_cost=route["cost"], max_query_error=errors[-1], weighted_mae=mae[-1],
                last_1000_correct=int(np.sum(gap[-1000:] > 0.)), last_1000_strict=int(np.sum(errors[-1000:] < .025)),
                raw_risk=float(np.dot(graph.p, np.maximum(local[-1] - costs, 0.)**2)), alpha=scale[-1])
            rows.append(base_row)
            audit_checks[name] = dict(checkpoint_sha256=shared.sha256(path / "endpoint.pt"), final_network_sha256=digest,
                                      rollout=route, estimates=values[-1], max_error_state=int(np.argmax(difference[-1])))
            if name in old_rows:
                ref = old_rows[name]
                for k, col in (("weighted_mae", "weighted_mae"), ("max_query_error", "query_max_absolute_error"),
                               ("action_gap", "action_gap"), ("route_cost", "route_cost"), ("alpha", "alpha")):
                    np.testing.assert_allclose(base_row[k], float(ref[col]), atol=1e-10, rtol=0.)
            if method == "qrl":
                dual = torch.load(path / "dual.pt", map_location="cpu", weights_only=True)
                assert int(dual["optimizer"]["state"][0]["step"]) == 10000
                lam = np.load(path / "multiplier.npy")
                np.testing.assert_allclose(lam[-1], dual["multiplier"]["log_value"].exp().item())
                assert lam.shape == (10001,) and np.all(lam > 0) and lam[0] == 1.
                np.testing.assert_allclose(recorded_loss, -values @ mu[0] + lam * config["qrl_budget"], atol=2e-6, rtol=0.)
            if method == "scheme_b":
                for step, (v, e) in enumerate(zip(values, local)):
                    certificate = graph.audit(v[None, :], e)
                    decision, = certificate.pop("decisions")
                    assert abs(certificate["J_exact"] + recorded_loss[step]) < 2e-6
                    certs.append(dict(query=query, seed=config["seed"], step=step, **certificate,
                        b3_min_slack=decision["b3_min_slack"], b4_min_slack=decision["b4_min_slack"],
                        b5_threshold=decision["b5_threshold"], b5_certifies=decision["b5_certifies"]))
    assert len(rows) == len(audit_checks) == 10 and len(certs) == 20002
    write_csv(root / "endpoints.csv", rows)
    write_csv(root / "certificates.csv", certs)
    write_json(root / "verification.json", dict(initial_sha256=shared.state_hash(initial), groups=audit_checks,
               b_snapshots=len(certs), b2_max_residual=max(abs(s["b2_identity_residual"]) for s in certs),
               b3_min_slack=min(s["b3_min_slack"] for s in certs), b4_min_slack=min(s["b4_min_slack"] for s in certs)))
    plot(root, curves)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    run(parser.parse_args().root)
