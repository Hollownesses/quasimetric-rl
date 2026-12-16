"""One-time export of the exact standard normal vectors from the PointMaze code."""
from pathlib import Path
import numpy as np
from experiments.qrl_power_repair.repair import jax
from experiments.qrl_budget_transfer.common import save,ROOT

if __name__=='__main__':
    vectors={str(w):np.asarray(jax.random.normal(jax.random.PRNGKey(4267),(w,)))
             for w in (64,128)}
    save(ROOT/'results/lift32_graph_audit_20261214/shifts.json',vectors)
