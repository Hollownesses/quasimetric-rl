"""Current network risk evaluation and complete logged-support separation."""
import time

import jax
import numpy as np

from experiments.ogbench_calibrated_max_v2.working_set import separation_certificate


@jax.jit
def distances(agent, source, target):
    return agent.network.select("value")(source, target)


def evaluate_edges(agent, observations, indices, return_distances=False):
    d = np.asarray(distances(agent, observations[indices], observations[indices+1]))
    if not np.isfinite(d).all():
        raise FloatingPointError("nonfinite current edge distance")
    return d if return_distances else np.square(np.maximum(d.astype(np.float64)-1, 0))


def full_scan(agent, observations, valid, working=None, batch_size=8192, atol=1e-4, rtol=.01,
              return_distances=False):
    start = time.perf_counter()
    edge_distances = np.empty(len(valid), np.float32)
    for offset in range(0, len(valid), batch_size):
        indices = valid[offset:offset+batch_size]
        n = len(indices)
        indices = np.pad(indices, (0, batch_size-n), mode="edge")
        edge_distances[offset:offset+n] = evaluate_edges(agent, observations, indices, return_distances=True)[:n]
    risks = np.square(np.maximum(edge_distances.astype(np.float64)-1, 0))
    result = dict(edges=len(valid), seconds=time.perf_counter()-start,
                  global_max_risk=float(risks.max()), mean_squared_slack=float(risks.mean()),
                  global_worst_source_row=int(valid[int(risks.argmax())]),
                  calibration_alpha=1+float(np.sqrt(risks.max())))
    if working is not None:
        result.update(separation_certificate(risks, valid, working.indices, atol=atol, rtol=rtol))
    return result, edge_distances if return_distances else risks
