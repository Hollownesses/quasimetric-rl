"""Replay the fixed endpoints, score both pairings and verify archive isolation."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from experiments.qrl_b_six_node_paired.run import (
    EDGE_WEIGHTS, QUERIES, RARE_ARCHIVE, SEEDS, SOURCE, UV_ARCHIVE,
    archive_hashes, edges, iqe, rare_model, shared, uv_rate,
)
from experiments.qrl_exact_hinge.six_assess import greedy_rollout, write_csv
from mechanism_suite.io import file_hash, read_json, write_json


def rows(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def read_checkpoint(folder, steps):
    path = folder / "endpoint.pt"
    ck = torch.load(path, map_location="cpu", weights_only=True)
    assert ck["step"] == steps
    assert all(int(v["step"]) == steps for v in ck["optimizer"]["state"].values())
    return ck


def matrix_check(field, tol):
    assert np.isfinite(field).all() and field.min() >= -tol
    assert np.max(np.abs(np.diag(field))) <= tol
    assert np.max(field[:, None, :] - field[:, :, None] - field[None, :, :]) <= tol


def evaluate_uv(root, checks):
    cfg = read_json(UV_ARCHIVE / "config.json")
    costs = np.array(cfg["costs"])
    truth = edges.shortest(costs)[:edges.G, edges.G]
    archive_rows = {(r["method"], r["query"]): r for r in rows(UV_ARCHIVE / "endpoints.csv")}
    initial = torch.load(UV_ARCHIVE / "initial.pt", weights_only=True, map_location="cpu")
    summaries, query_rows = [], []
    for query in QUERIES:
        for method in ("scheme_b", "qrl"):
            name = f"{method}_{query}"
            old, new = UV_ARCHIVE / name, root / "uv" / name
            with np.load(old / "trace.npz") as t:
                fixed = t["distances"]
            with np.load(new / "trace.npz") as t:
                decay = t["distances"]
            assert fixed.shape == decay.shape == (10001, 6, 6)
            np.testing.assert_array_equal(fixed[:8001], decay[:8001])
            for schedule, trace, path in (("constant", fixed, old), ("cosine", decay, new)):
                ck = read_checkpoint(path, 10000)
                if schedule == "cosine":
                    assert ck["initial_hash"] == shared.state_hash(initial)
                    assert ck["optimizer"]["param_groups"][0]["lr"] == uv_rate(9999)
                    if method == "qrl":
                        assert all(int(v["step"]) == 10000 for v in ck["dual_optimizer"]["state"].values())
                model = shared.make_model()
                model.load_state_dict(ck["model"])
                raw = shared.distance_matrix(model(torch.tensor(cfg["observations"]))).numpy()
                np.testing.assert_array_equal(raw, trace[-1])
                f = raw.astype(float)
                matrix_check(f, 2e-6)
                values = trace[:, :edges.G, edges.G].astype(float)
                error = abs(values - truth)
                maxima = error.max(axis=1)
                gaps = values[:, edges.B] - values[:, edges.A]
                local = f[edges.SRC, edges.DST]
                excess = np.maximum(local - costs, 0.)
                rollout = greedy_rollout(cfg, f)
                result = dict(query=query, seed=0, method=method, schedule=schedule,
                              d_a=values[-1, edges.A], d_b=values[-1, edges.B], gap=gaps[-1],
                              route_cost=rollout["cost"], max_error=maxima[-1],
                              uniform_mae=error[-1].mean(), weighted_mae=error[-1] @ cfg["queries"][query],
                              below_0025=bool(maxima[-1] < .025),
                              tail_1000_below_0025=int(sum(maxima[-1000:] < .025)),
                              tail_1000_correct=int(sum(gaps[-1000:] > 0)),
                              S=excess.sum(), risk=excess**2 @ cfg["edge_probability"])
                if schedule == "constant":
                    ref = archive_rows[method, query]
                    for k, source in (("gap", "action_gap"), ("max_error", "max_query_error"),
                                      ("weighted_mae", "weighted_mae"), ("risk", "raw_risk"),
                                      ("route_cost", "route_cost"), ("tail_1000_below_0025", "last_1000_strict")):
                        np.testing.assert_allclose(result[k], float(ref[source]), atol=2e-10, rtol=0.)
                summaries.append(result)
                for index, node in enumerate(cfg["nodes"][:-1]):
                    query_rows.append(dict(query=query, method=method, schedule=schedule, node=node,
                                           truth=truth[index], estimate=values[-1, index],
                                           signed_error=values[-1, index] - truth[index],
                                           absolute_error=error[-1, index]))
            checks[name] = dict(shared_prefix_matrices=8001, fixed_checkpoint=file_hash(old / "endpoint.pt"),
                                decay_checkpoint=file_hash(new / "endpoint.pt"))
    write_csv(root / "uv_endpoints.csv", summaries)
    write_csv(root / "uv_per_query.csv", query_rows)


def evaluate_rare(root, checks):
    original_table = {r["arm"]: r for r in rows(RARE_ARCHIVE / "table.csv")}
    cfg = read_json(UV_ARCHIVE / "config.json")
    endpoints, pairs = [], []
    init_hashes = []
    for seed in SEEDS:
        initial = iqe.digest(rare_model(seed))
        init_hashes.append(initial)
        for condition, q in EDGE_WEIGHTS.items():
            costs, weights = edges.graph(1, q)
            truth = edges.shortest(costs)[:edges.G, edges.G]
            measured = {}
            for method, training in (("qrl", condition), ("scheme_b", "b_shared")):
                folder = root / "rare_edge" / str(seed) / training
                ck = read_checkpoint(folder, iqe.STEPS)
                assert ck["initial_hash"] == initial
                model = rare_model(seed)
                model.load_state_dict(ck["model"])
                assert iqe.digest(model) == ck["final_hash"]
                f = model.full().numpy()
                matrix_check(f, 1e-8)
                with np.load(folder / "trace.npz") as t:
                    assert t["distances"].shape == (120, 6, 6)
                    np.testing.assert_array_equal(t["distances"][-1], f)
                audit = edges.evaluate(f, 1, q)
                rollout = greedy_rollout(dict(cfg, costs=costs.tolist()), f)
                assert rollout["reached_goal"]
                if audit["action"] != "tie":
                    assert rollout["cost"] == 3 + audit["regret_low"] == 3 + audit["regret_high"]
                error = abs(f[:edges.G, edges.G] - truth)
                excess = np.maximum(f[edges.SRC, edges.DST] - costs, 0.)
                np.testing.assert_allclose(excess**2 @ weights, audit["risk"], rtol=0., atol=1e-14)
                risk = float(audit["risk"])
                result = dict(condition=condition, q=q, seed=seed, method=method, action=audit["action"],
                              route_cost=rollout["cost"], d_a=f[edges.A,edges.G], d_b=f[edges.B,edges.G],
                              gap=audit["m"], gap_abs_error=abs(audit["m"]-1.), uniform_mae=error.mean(),
                              max_error=error.max(), weighted_square_risk=risk, risk_le_budget=risk<=edges.ETA,
                              risk_le_budget_tol=edges.feasible(audit, table=False), S=excess.sum(),
                              reference_gap=(float(original_table[edges.tag(1,q)]["m"]) if method=="qrl" else 1.),
                              trained_as=training)
                endpoints.append(result)
                measured[method] = result
                key = f"{seed}/{training}"
                checks[key] = dict(initial=initial, final=ck["final_hash"],
                                   checkpoint_sha256=file_hash(folder / "endpoint.pt"))
                if method == "qrl" and seed == 606:
                    old = RARE_ARCHIVE / "iqe" / edges.tag(1,q)
                    old_log = read_json(Path(str(old) + ".json"))
                    assert ck["initial_hash"] == old_log["initial_sha256"]
                    assert ck["final_hash"] == old_log["final_sha256"]
                    with np.load(Path(str(old) + ".npz")) as ref:
                        np.testing.assert_array_equal(f, ref["D"])
                    checks[key]["matches_old_parameters_and_distances"] = True
            b, sq = measured["scheme_b"], measured["qrl"]
            pairs.append(dict(condition=condition, seed=seed, qrl_action=sq["action"], b_action=b["action"],
                              qrl_risk_strict=sq["risk_le_budget"], qrl_risk_tol=sq["risk_le_budget_tol"],
                              qrl_gap=sq["gap"], b_gap=b["gap"], cost_saved_by_b=sq["route_cost"]-b["route_cost"],
                              gap_error_reduction=sq["gap_abs_error"]-b["gap_abs_error"],
                              mae_reduction=sq["uniform_mae"]-b["uniform_mae"]))
    assert len(set(init_hashes)) == len(SEEDS)
    write_csv(root / "rare_endpoints.csv", endpoints)
    write_csv(root / "rare_paired.csv", pairs)
    summary = []
    for condition in EDGE_WEIGHTS:
        for method in ("qrl","scheme_b"):
            rr = [r for r in endpoints if r["condition"]==condition and r["method"]==method]
            summary.append(dict(condition=condition, method=method, seed_count=len(rr),
                                short=sum(r["action"]=="a" for r in rr),
                                long=sum(r["action"]=="b" for r in rr),
                                tie=sum(r["action"]=="tie" for r in rr),
                                risk_strict=sum(r["risk_le_budget"] for r in rr),
                                risk_tol=sum(r["risk_le_budget_tol"] for r in rr),
                                **{k:float(np.mean([r[k] for r in rr])) for k in
                                   ("gap","gap_abs_error","route_cost","uniform_mae","max_error","S","weighted_square_risk")}))
    write_csv(root / "rare_summary.csv", summary)


@torch.no_grad()
def run(root):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    started = read_json(root / "started.json")
    complete = read_json(root / "completed.json")
    assert complete["new_runs"] == 19 and complete["updates"] == 220000
    assert started["protocol_sha256"] == file_hash(root / "PROTOCOL.md")
    assert started["training_sha256"] == file_hash(SOURCE / "run.py")
    checks = {}
    evaluate_uv(root, checks)
    evaluate_rare(root, checks)
    assert started["archive_hashes"] == archive_hashes()
    write_json(root / "verification.json", dict(verified_new_runs=19, verified_new_updates=220000,
               archived_files_unchanged=len(started["archive_hashes"]),
               scoring_sha256=file_hash(__file__), checks=checks))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    run(parser.parse_args().root.resolve())
