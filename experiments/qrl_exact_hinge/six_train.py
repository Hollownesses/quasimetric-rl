"""Train B and the original cost-unit QRL budget with the archived six-node Adam loop."""
import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.neural_calibrated_max import train as shared
from mechanism_suite.exact_hinge import exact_penalty
from mechanism_suite.methods import Config, Multiplier, QRL


CONFIG = {k: v for k, v in shared.CONFIG.items() if k not in ("groups", "penalty")}
CONFIG.update(gamma=1., rho=0., qrl_budget=.05, dual_lr=Config.dual_lr, initial_lam=Config.initial_lam,
              groups=[[f"{method}_{query}", method, query] for method in ("scheme_b", "qrl")
                      for query in CONFIG["queries"]])


def b_loss(field, src, dst, costs, sources, goal, weights):
    push = torch.dot(weights, field[sources, goal])
    return -push + exact_penalty(field[src, dst], costs, gamma=CONFIG["gamma"], rho=CONFIG["rho"])


class BudgetObjective:
    """Use the suite's primal/dual loss with exact six-node population weights."""
    def __init__(self):
        self.lam = Multiplier(CONFIG["initial_lam"])
        self.optimizer = torch.optim.Adam(self.lam.parameters(), lr=CONFIG["dual_lr"], foreach=False)
        self.history = []

    def __call__(self, field, src, dst, costs, sources, goal, weights):
        self.optimizer.zero_grad(set_to_none=True)
        risk = torch.relu(field[src, dst] - costs).square().mean()
        lam = self.lam()
        self.history.append(lam.detach().item())
        return QRL.saddle_loss(torch.dot(weights, field[sources, goal]), risk, lam, CONFIG["qrl_budget"])

    def step(self):
        self.optimizer.step()
        with torch.no_grad():
            self.lam.log_value.clamp_(-20, 20)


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
    shared.write_json(root / "started.json", dict(protocol=shared.sha256(Path(__file__).with_name("six_protocol.md")),
        training=shared.sha256(__file__), shared_training=shared.sha256(shared.__file__),
        torch=torch.__version__, initial_sha256=shared.state_hash(initial)))
    completed = []
    for name, method, query in CONFIG["groups"]:
        budget = BudgetObjective() if method == "qrl" else None
        completed.append(shared.train_group(name, method, query, initial, root, config=CONFIG,
            objective=budget if budget else b_loss, after_step=budget.step if budget else None))
        if budget:
            torch.save(dict(multiplier=budget.lam.state_dict(), optimizer=budget.optimizer.state_dict()),
                       root / name / "dual.pt")
            np.save(root / name / "multiplier.npy", budget.history)
    shared.write_json(root / "completed.json", dict(groups=completed, updates=sum(r["optimizer_steps"][0] for r in completed)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    run(parser.parse_args().root)
