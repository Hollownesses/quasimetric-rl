"""Three frozen-target losses on the two six-state query distributions, from seed zero."""
import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.neural_calibrated_max import train as shared
from experiments.qrl_paired_bellman.neural import freeze_targets, frozen_loss
from experiments.qrl_paired_bellman.support import BellmanSupport, MODES, REFRESH, ZETA


CONFIG = {k: v for k, v in shared.CONFIG.items() if k not in ("groups", "penalty")}
CONFIG.update(refresh=REFRESH, zeta=ZETA, groups=[
    [f"{mode}_{query}", mode, query] for mode in MODES for query in CONFIG["queries"]])


class SixObjective:
    def __init__(self, mode, support, query):
        self.mode, self.support, self.step = mode, support, 0
        self.weights = torch.zeros((1, support.n))
        self.weights[0, CONFIG["query_sources"]] = torch.tensor(CONFIG["queries"][query])
        self.pairs = torch.from_numpy(support.pairs)
        self.target = None
        self.refreshes = 0

    def __call__(self, field, src, dst, costs, sources, goal, weights):
        values = field[:, goal].unsqueeze(0)
        if self.step % REFRESH == 0 and self.step < CONFIG["updates"]:
            self.target = freeze_targets(self.support, values)
            self.refreshes += 1
        return frozen_loss(self.mode, values, self.target, self.weights, self.pairs)

    def advance(self):
        self.step += 1


def run(root):
    root.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(CONFIG["seed"])
    np.random.seed(CONFIG["seed"])
    initial = shared.make_model().state_dict()
    torch.save(initial, root / "initial.pt")
    shared.write_json(root / "config.json", CONFIG)
    support = BellmanSupport(len(CONFIG["nodes"]), CONFIG["src"], CONFIG["dst"], CONFIG["costs"], [CONFIG["goal"]])
    completed = []
    for name, mode, query in CONFIG["groups"]:
        loss = SixObjective(mode, support, query)
        row = shared.train_group(name, mode, query, initial, root, config=CONFIG,
                                 objective=loss, after_step=loss.advance)
        assert loss.step == CONFIG["updates"] and loss.refreshes == CONFIG["updates"] // REFRESH
        completed.append(dict(row, refreshes=loss.refreshes))
    shared.write_json(root / "completed.json", dict(groups=completed, initial_sha256=shared.state_hash(initial)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    run(parser.parse_args().root)
