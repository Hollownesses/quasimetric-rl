"""Read-only complete logged-support audit; no network or adversary updates."""
import time

import jax
import numpy as np


@jax.jit
def distances(agent, source, target):
    return agent.network.select("value")(source, target)


@jax.jit
def dynamics(agent, batch):
    return agent.dynamics_loss(batch, grad_params=None)[0]


def full_audit(agent, adversary, train, diagnostic, step, scan_batch=8192):
    start = time.perf_counter()
    valid = np.asarray(train.dataset.valid_idxs)
    observations = np.asarray(train.dataset["observations"])
    q = adversary.probabilities()
    edge_distance = np.empty(len(valid), np.float32)
    for offset in range(0, len(valid), scan_batch):
        indices = valid[offset:offset+scan_batch]
        n = len(indices)
        indices = np.pad(indices, (0, scan_batch-n), mode="edge")
        edge_distance[offset:offset+n] = np.asarray(distances(
            agent, observations[indices], observations[indices+1]))[:n]
    risks = np.maximum(edge_distance.astype(np.float64)-1, 0)**2
    maximum, weighted = float(risks.max()), float(q @ risks)
    alpha = max(1., float(edge_distance.max()))
    query = np.empty(len(diagnostic["observations"]), np.float32)
    dynamics_sum = 0.
    batch_size = 1024
    assert len(query) % batch_size == 0
    for offset in range(0, len(query), batch_size):
        batch = {key: value[offset:offset+batch_size] for key, value in diagnostic.items()}
        query[offset:offset+batch_size] = np.asarray(distances(
            agent, batch["observations"], batch["value_goals"]))
        dynamics_sum += float(dynamics(agent, batch))
    push_loss = float(np.mean(100*np.logaddexp(0, 5-query.astype(np.float64)/100)))
    dynamics_loss = dynamics_sum / (len(query)/batch_size)
    penalty = agent.config["max_penalty"]
    result = dict(step=step, complete_logged_edges=len(valid), diagnostic_queries=len(query),
                  mean_squared_slack=float(risks.mean()), max_squared_slack=maximum,
                  adversary_weighted_risk=weighted, dual_best_response_gap=maximum-weighted,
                  penalized_dual_gap=penalty*(maximum-weighted),
                  relative_dual_gap=(maximum-weighted)/max(maximum, 1e-12),
                  raw_max_edge_distance=float(edge_distance.max()), calibration_alpha=alpha,
                  calibrated_max_edge_distance=float(edge_distance.max())/alpha,
                  query_loss_fixed_sample=push_loss, query_distance_mean=float(query.mean()),
                  dynamics_loss_fixed_sample=dynamics_loss,
                  critic_max_objective_fixed_queries=push_loss+penalty*maximum+dynamics_loss,
                  critic_saddle_objective_fixed_queries=push_loss+penalty*weighted+dynamics_loss,
                  argmax_valid_ordinal=int(risks.argmax()), seconds=time.perf_counter()-start,
                  adversary=adversary.diagnostics(),
                  global_neural_optimality_certified=False,
                  note=f"Exact edge maximum and q best-response gap at fixed neural weights; query/dynamics means estimated on frozen {len(query)}-row training sample. The critic primal optimality gap is unknown.")
    assert maximum >= weighted - 1e-10 * (1 + maximum)
    return result, query / alpha
