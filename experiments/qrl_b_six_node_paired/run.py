"""Run the two paired experiments in a fresh output directory."""
import argparse
import math
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import torch

from experiments.edge_weight_graph import graph as edges
from experiments.neural_calibrated_max import train as shared
from experiments.qrl_exact_hinge.six_train import BudgetObjective, b_loss
from mechanism_suite.exact_hinge import exact_penalty
from mechanism_suite.io import file_hash, read_json, write_json

REPO = Path(__file__).resolve().parents[2]
SOURCE = Path(__file__).resolve().parent
UV_ARCHIVE = REPO / "results/qrl_exact_hinge_20261129/six_node_neural"
RARE_ARCHIVE = REPO / "results/edge_weight_graph_20261102"
# This archived module imports its sibling as the top-level module 'graph'.
sys.path.insert(0, str(Path(edges.__file__).parent))
from experiments.edge_weight_graph import iqe

MODULE = "experiments.qrl_b_six_node_paired.run"
SEEDS = (606, 607, 608, 609, 610)
QUERIES = ("u_heavy", "v_heavy")
EDGE_WEIGHTS = {"uniform": 1. / 7., "rare": 3e-5}


def archive_hashes():
    return {str(p.relative_to(REPO)): file_hash(p) for archive in (UV_ARCHIVE, RARE_ARCHIVE)
            for p in sorted(archive.rglob("*")) if p.is_file()}


def uv_rate(i):
    if i < 8000:
        return .001
    return .00001 + (.001 - .00001) * (1. + math.cos(math.pi * (i - 8000) / 1999)) / 2.


def train_uv(root, query):
    cfg = read_json(UV_ARCHIVE / "config.json")
    initial = torch.load(UV_ARCHIVE / "initial.pt", map_location="cpu", weights_only=True)
    obs = torch.tensor(cfg["observations"], dtype=torch.float32)
    src, dst = torch.tensor(cfg["src"]), torch.tensor(cfg["dst"])
    costs = torch.tensor(cfg["costs"])
    sources, weights = torch.tensor(cfg["query_sources"]), torch.tensor(cfg["queries"][query])
    for method in ("scheme_b", "qrl"):
        folder = root / "uv" / f"{method}_{query}"
        folder.mkdir(parents=True)
        model = shared.make_model()
        model.load_state_dict(initial)
        optim = torch.optim.Adam(model.parameters(), lr=.001, betas=tuple(cfg["betas"]),
                                 eps=cfg["epsilon"], weight_decay=cfg["weight_decay"], foreach=False)
        dual = BudgetObjective() if method == "qrl" else None
        objective = b_loss if dual is None else dual
        fields = np.empty((cfg["updates"] + 1, 6, 6), dtype=np.float32)
        for i in range(cfg["updates"]):
            optim.param_groups[0]["lr"] = uv_rate(i)
            optim.zero_grad(set_to_none=True)
            field = shared.distance_matrix(model(obs))
            fields[i] = field.detach().numpy()
            loss = objective(field, src, dst, costs, sources, cfg["goal"], weights)
            loss.backward()
            optim.step()
            if dual is not None:
                dual.step()
        with torch.no_grad():
            fields[-1] = shared.distance_matrix(model(obs)).numpy()
        assert np.isfinite(fields).all()
        np.savez_compressed(folder / "trace.npz", distances=fields)
        ck = dict(model=model.state_dict(), optimizer=optim.state_dict(), step=i + 1,
                  initial_hash=shared.state_hash(initial))
        if dual is not None:
            ck.update(multiplier=dual.lam.state_dict(), dual_optimizer=dual.optimizer.state_dict())
        torch.save(ck, folder / "endpoint.pt")
        print(f"finished uv {query} {method}", flush=True)


def rare_model(seed):
    model = iqe.NodeIQE()
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        model.z.copy_(torch.randn(model.z.shape, generator=generator, dtype=model.z.dtype) * .1)
    return model


def train_rare(root, seed):
    for setting in ("b_shared", "uniform", "rare"):
        folder = root / "rare_edge" / str(seed) / setting
        folder.mkdir(parents=True)
        model = rare_model(seed)
        initial_hash = iqe.digest(model)
        q = EDGE_WEIGHTS.get(setting, 1. / 7.)
        costs, w = map(torch.from_numpy, edges.graph(1, q))
        optim = torch.optim.Adam(model.parameters(), lr=.01, foreach=False)
        dual = torch.zeros(1, dtype=torch.float64)
        trace = []

        def residual(local):
            return (torch.linalg.vector_norm(w.sqrt() * (local - costs).relu())
                    / math.sqrt(edges.ETA) - 1).reshape(1)

        for i in range(iqe.STEPS):
            optim.param_groups[0]["lr"] = iqe.rate(i)
            optim.zero_grad()
            d = model.full()
            local = d[iqe.SRC_T, iqe.DST_T]
            loss = -d[:edges.G, edges.G].mean()
            if setting == "b_shared":
                loss = loss + exact_penalty(local, costs, gamma=1., rho=0.)
            else:
                loss = loss + (((dual + residual(local)).relu().square() - dual.square()) / 2).sum()
            loss.backward()
            optim.step()
            if (i + 1) % 100 == 0:
                with torch.no_grad():
                    d = model.full()
                    local = d[iqe.SRC_T, iqe.DST_T]
                    if setting != "b_shared":
                        dual = (dual + residual(local)).relu()
                    trace.append(d.numpy().copy())
        assert np.isfinite(trace).all()
        np.savez_compressed(folder / "trace.npz", distances=np.stack(trace))
        torch.save(dict(model=model.state_dict(), optimizer=optim.state_dict(), step=i + 1,
                        initial_hash=initial_hash, final_hash=iqe.digest(model), dual=dual),
                   folder / "endpoint.pt")
        print(f"finished rare-edge {seed} {setting}", flush=True)


def worker(root, name):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if name in QUERIES:
        train_uv(root, name)
    else:
        train_rare(root, int(name))


def run(root, workers):
    root = root.resolve()
    if any(p == root or p in root.parents for p in (UV_ARCHIVE, RARE_ARCHIVE)):
        raise ValueError("Choose a new directory outside the archives.")
    root.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(SOURCE / "PROTOCOL.md", root / "PROTOCOL.md")
    write_json(root / "started.json", dict(
        utc=datetime.now(timezone.utc).isoformat(), protocol_sha256=file_hash(root / "PROTOCOL.md"),
        training_sha256=file_hash(__file__), archive_hashes=archive_hashes(),
        python=sys.version, torch=str(torch.__version__), numpy=np.__version__, seeds=SEEDS,
        uv_seed=0, workers=workers))
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", MKL_NUM_THREADS="1")

    def launch(name):
        subprocess.run([sys.executable, "-B", "-m", MODULE, "--root", str(root),
                        "--worker", str(name)], cwd=REPO, env=env, check=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(launch, (*QUERIES, *SEEDS)))
    write_json(root / "completed.json", dict(utc=datetime.now(timezone.utc).isoformat(),
               new_runs=4 + 3 * len(SEEDS), updates=4 * 10000 + 3 * len(SEEDS) * iqe.STEPS))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=2)
    parser.add_argument("--worker", choices=(*QUERIES, *map(str, SEEDS)), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker is None:
        run(args.root, args.workers)
    else:
        worker(args.root, args.worker)
