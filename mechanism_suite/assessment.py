"""Post-training assessment. This module is never imported by algorithm updates."""
from pathlib import Path

import numpy as np

from .evaluation import evaluate_policy, decision_metrics
from .io import read_json
from .references import reference, shortest_to_goal


def assess(method, data, task_dir):
    root = Path(task_dir) / "evaluation"
    protocol = read_json(root / "protocol.json")
    structure = read_json(root / "structure.json")
    references = read_json(root / "references.json")
    # The first prepared budget is the common baseline stratum, also for methods without a budget.
    primary_reference = next(iter(references.values()))
    goal_index = protocol["goal_index"]
    goal = int(data.goals[goal_index])
    truth = shortest_to_goal(data, goal)
    pi = method.export_policy(data, goal_index)
    probe_mu = np.zeros(data.n)
    for probe in protocol["probes"]:
        probe_mu[probe["state"]] += probe["weight"]
    probe_mu /= probe_mu.sum()
    execution = evaluate_policy(data, pi, goal, probe_mu, protocol["horizon"])
    probes = [dict(state=probe["state"], weight=probe["weight"],
                   **decision_metrics(data, pi, truth, probe["state"], protocol["tie_tolerance"],
                                      protocol["corrected_bad_probability"])) for probe in protocol["probes"]]
    optimal_cost = float(probe_mu @ truth)
    execution["optimal_cost"] = optimal_cost
    execution["regret"] = None if execution["expected_cost"] is None else execution["expected_cost"] - optimal_cost
    result = dict(evaluated_steps=method.steps, primary_reference=primary_reference, probes=probes, execution=execution,
                  information="logged-successor native policy; no extra actor or learned dynamics",
                  attribution="reference labels are not a certificate of neural optimization or causal attribution",
                  diagnostics={})
    if hasattr(method, "optimization_diagnostics"):
        result["optimization"] = method.optimization_diagnostics()
    nonterminal = np.arange(data.n) != goal
    result["secondary"] = dict(uniform_source_success=float(execution["hitting_probability"][nonterminal].mean()),
                               uniform_source_cost=float(execution["state_cost"][nonterminal].mean())
                               if np.all(execution["proper_states"][nonterminal]) else None)
    capabilities = set(method.capabilities())
    if "distance" not in capabilities:
        result["diagnostics"]["distance"] = dict(available=False, reason="method has no distance capability")
        return result
    values = method.distance(data.observations, data.observations[goal])
    local_distances = method.distance(data.observations[data.src], data.observations[data.dst])
    violation = np.maximum(local_distances - data.costs, 0.)
    risk = float(data.p_risk @ violation ** 2)
    ea, eb = structure["probe_edges"]
    margin = float(data.costs[eb] + values[data.dst[eb]] - data.costs[ea] - values[data.dst[ea]])
    probe_successors = [
        dict(edge=int(edge), state=int(data.dst[edge]), true_distance=float(truth[data.dst[edge]]),
             estimate=float(values[data.dst[edge]]))
        for edge in (ea, eb)
    ]
    distance_info = dict(available=True, risk=risk, margin=margin,
                         positive_query_count=int(np.count_nonzero(data.mu[goal_index])),
                         probe_successors=probe_successors,
                         strict_wrong=margin < -protocol["tie_tolerance"],
                         mean_absolute_error=float(np.mean(abs(values - truth))),
                         max_violation=float(violation.max()),
                         violation_fraction=float(np.mean(violation > 0)),
                         goal_values=values, edge_distances=local_distances)
    output_scale = result.get("optimization", {}).get("output_scale", 1.)
    distance_info["raw_margin"] = float(data.costs[eb] + values[data.dst[eb]] / output_scale -
                                       data.costs[ea] - values[data.dst[ea]] / output_scale)
    reference_spec = method.reference_spec() if hasattr(method, "reference_spec") else None
    objective = (reference_spec or {}).get("objective")
    if objective in ("calibrated_max", "feasible_normalization", "exact_hinge"):
        if objective == "calibrated_max":
            calibrated = calibrated_max_diagnostics(method, data, reference_spec["penalty"])
            gap_kind = "raw penalized objective; not the calibrated push or a QRL budget"
        elif objective == "feasible_normalization":
            calibrated = feasible_normalization_diagnostics(method, data)
            gap_kind = "complete-class linear push gap after all-edge L2 normalization"
        else:
            calibrated = exact_hinge_diagnostics(method, data, reference_spec)
            gap_kind = "C_star minus the raw exact hinge objective in original cost units"
        result["diagnostics"][objective] = calibrated
        distance_info.update(
            method_reference=dict(objective=objective, mechanism="no_extra_path_preference",
                                  optimal_loss=calibrated["optimal_loss"],
                                  margin=float(data.costs[eb] + truth[data.dst[eb]] - data.costs[ea] - truth[data.dst[ea]])),
            objective_gap_to_full_class_reference=calibrated["objective_gap"],
            objective_gap_kind=gap_kind,
        )
    elif reference_spec is not None:
        if reference_spec["push"] != "linear":
            raise ValueError("v1 references certify linear push only")
        budget = reference_spec["risk_budget"]
        own_reference = references.get(str(float(budget)))
        if own_reference is None:
            own_reference = reference(data, structure, budget)
        push = float(data.mu[goal_index] @ values)
        distance_info.update(method_reference=own_reference, push=push,
                             risk_within_budget=risk <= budget,
                             risk_within_numerical_tolerance=risk <= budget + max(1e-8, budget * 1e-3),
                             objective_gap_to_full_class_reference=own_reference["dual_upper"] - push if risk <= budget else None,
                             margin_matches_reference=bool(np.sign(margin) == np.sign(own_reference["margin"])))
    flow_spec = method.flow_diagnostic_spec() if hasattr(method, "flow_diagnostic_spec") else None
    if flow_spec is not None and flow_spec["objective"] == "local_complementarity":
        w, u = method.auxiliaries(data, goal_index)
        nu = data.p_log * data.goal_mass[goal_index]
        flow = nu * w
        residual = data.mu[goal_index] - (np.bincount(data.src, weights=flow, minlength=data.n) -
                                        np.bincount(data.dst, weights=flow, minlength=data.n))
        residual[goal] = 0
        deficit = np.maximum(residual, 0.)
        A = data.costs + values[data.dst] - values[data.src]
        S = float(flow @ np.maximum(A, 0.))
        D = float(deficit.sum())
        P = S + flow_spec["risk_weight"] * risk + flow_spec["rho"] * D
        H = S + flow_spec["risk_weight"] * risk + float(residual @ u)
        incoming = (data.src != goal) & (data.dst == goal)
        terminal_mass = float(nu[incoming].sum())
        active = data.src != goal
        states = np.arange(data.n) != goal
        internal = active & (data.dst != goal)
        training_mass = float(data.mu[goal_index].sum())
        training_execution = evaluate_policy(data, pi, goal, data.mu[goal_index] / training_mass, protocol["horizon"])
        actual = training_execution["executed_flow"]
        if actual is not None:
            actual = actual * training_mass
        result["diagnostics"]["flow"] = dict(
            available=True, S=S, R=risk, D=D, P=P, H=H, inner_gap=P-H,
            absorption=float(flow[incoming].sum()), injection=float(data.mu[goal_index].sum()),
            total_flow=float(flow.sum()), density_quantiles=np.quantile(w[active], [0, .5, .9, .99, 1]),
            terminal_reference_mass=terminal_mass,
            necessary_max_density=float(data.mu[goal_index].sum() / terminal_mass) if terminal_mass else None,
            ess_fraction=float((nu @ w) ** 2 / (nu @ w ** 2)) if np.any(w) else 0.,
            dual_mean=float(u[states].mean()), dual_std=float(u[states].std()),
            dual_saturated_fraction=float(np.mean(u[states] >= .99 * flow_spec["rho"])),
            internal_potential_difference=float(np.mean(abs(u[data.dst[internal]] - u[data.src[internal]]))),
            internal_shrink_fraction=float(np.mean((np.maximum(A, 0.) + u[data.dst] - u[data.src])[internal] > 0)),
            candidate_vs_training_execution_l1=float(np.sum(abs(flow - actual))) if actual is not None else None,
            comparison_note="both flows use mu_train; superflow can exceed execution, so equality is not required",
            candidate_flow=flow, density=w, potentials=u, positive_deficit=deficit)
    else:
        result["diagnostics"]["flow"] = dict(available=False, reason="no supported flow diagnostic specification")
    result["diagnostics"]["distance"] = distance_info
    result["neural_baseline_evidence"] = dict(
        reference_active=primary_reference["mechanism"] == "active",
        observed_distance_reversal=bool(distance_info["strict_wrong"]),
        risk_feasibility=distance_info.get("risk_within_budget"),
        limit="matching signs alone do not exclude representation or optimization error; inspect paired interventions and objective gap")
    return result


def calibrated_max_diagnostics(method, data, penalty):
    """Independent reference and exact gap split, never called by update()."""
    truth = np.asarray([shortest_to_goal(data, int(goal)) for goal in data.goals])
    covered = data.mu > 0
    if not np.isfinite(truth[covered]).all():
        raise ValueError("calibrated maximum reference requires finite covered distances")
    nominal = float(np.sum(data.mu[covered] * truth[covered]))
    optimum = nominal + nominal ** 2 / (4 * penalty)
    optimal_scale = 1 + nominal / (2 * penalty)

    def measure(raw_values, raw_edges):
        alpha = max(1., float(np.max(raw_edges / data.costs)))
        calibrated = raw_values / alpha
        error = truth[covered] - calibrated[covered]
        push = float(np.sum(data.mu[covered] * raw_values[covered]))
        loss = -push + penalty * (alpha - 1) ** 2
        gap = loss + optimum
        geometry = float(alpha * np.sum(data.mu[covered] * error))
        radial = penalty * (alpha - optimal_scale) ** 2
        return dict(alpha=alpha, loss=loss, objective_gap=gap,
                    relative_objective_gap=gap / optimum, geometry_gap=geometry, scale_gap=radial,
                    gap_identity_residual=gap - geometry - radial,
                    query_max_absolute_error=float(np.max(abs(error))),
                    query_weighted_absolute_error=float(np.sum(data.mu[covered] * abs(error))),
                    query_weighted_underestimate=float(np.sum(data.mu[covered] * error)))

    header = dict(nominal_query_cost=nominal, optimal_loss=-optimum, optimal_alpha=optimal_scale, penalty=penalty)
    return _measure_normalized_trace(method, data, measure, header)


def feasible_normalization_diagnostics(method, data):
    truth = np.asarray([shortest_to_goal(data, int(goal)) for goal in data.goals])
    covered = data.mu > 0
    distances, weights = truth[covered], data.mu[covered]
    if not np.isfinite(distances).all():
        raise ValueError("finite distances required on covered queries")
    optimum = float(weights @ distances)

    def measure(raw_values, raw_edges):
        alpha = 1. + float(np.linalg.norm(np.maximum(raw_edges / data.costs - 1., 0.)))
        values = raw_values[covered] / alpha
        error = distances - values
        loss = -float(weights @ values)
        gap = optimum + loss
        mae = float(weights @ np.abs(error))
        return dict(alpha=alpha, loss=loss, objective_gap=gap,
                    relative_objective_gap=gap / optimum if optimum else 0.,
                    query_max_absolute_error=float(np.max(np.abs(error))), query_weighted_absolute_error=mae,
                    gap_identity_residual=gap - mae, max_query_overestimate=float(np.maximum(-error, 0.).max()),
                    max_edge_violation=float(np.maximum(raw_edges / alpha - data.costs, 0.).max()))

    return _measure_normalized_trace(method, data, measure, dict(nominal_query_cost=optimum, optimal_loss=-optimum))


def exact_hinge_diagnostics(method, data, spec):
    truth = np.asarray([shortest_to_goal(data, int(g)) for g in data.goals])
    covered = data.mu > 0
    weights = data.mu[covered]
    optimum = float(weights @ truth[covered])

    def measure(values, local):
        x = np.maximum(local - data.costs, 0.)
        total, square = float(x.sum()), float(data.p_risk @ x**2)
        push = float(weights @ values[covered])
        score = push - (1. + spec["gamma"]) * total - spec["rho"] * square
        gap = optimum - score
        error = np.abs(values[covered] - truth[covered])
        return dict(alpha=1., push=push, S=total, H_p=square, J_exact=score, loss=-score, objective_gap=gap,
                    relative_objective_gap=gap / optimum if optimum else 0., query_max_absolute_error=float(error.max()),
                    query_weighted_absolute_error=float(weights @ error))

    return _measure_normalized_trace(method, data, measure, dict(nominal_query_cost=optimum, optimal_loss=-optimum))


def _measure_normalized_trace(method, data, measure, header):
    scale = method.optimization_diagnostics()["output_scale"]
    raw_values = np.asarray([method.distance(data.observations, data.observations[g]) / scale for g in data.goals])
    raw_edges = method.distance(data.observations[data.src], data.observations[data.dst]) / scale
    measured = measure(raw_values, raw_edges)
    if not np.isclose(scale * measured["alpha"], 1., atol=1e-10, rtol=1e-10):
        raise ValueError("distance output does not use its full-support normalization")
    result = dict(**header, **measured,
                  reference_scope="complete quasimetric class; IQE realizability/global convergence not assumed")
    if hasattr(method, "optimization_trace"):
        trace = method.optimization_trace()
        lookup = {tuple(obs): i for i, obs in enumerate(trace["observations"])}
        order = [lookup[tuple(obs)] for obs in data.observations]
        rows = []
        for record in trace["records"]:
            goals = {tuple(g): k for k, g in enumerate(record["goals"])}
            if not all(tuple(data.observations[g]) in goals for g in data.goals):
                continue  # A sampled multi-goal snapshot may not cover all goals.
            goal_order = [goals[tuple(data.observations[g])] for g in data.goals]
            values = np.asarray(record["values"])[goal_order][:, order]
            rows.append(dict(step=record["step"], **measure(values, np.asarray(record["edge_distances"]))))
        result["trace"] = rows
        tail = [r for r in rows if r["step"] >= method.steps - 1000]
        result["last_1000_snapshot_summary"] = dict(snapshots=len(tail),
            **{key: dict(min=min(r[key] for r in tail), max=max(r[key] for r in tail),
                         mean=float(np.mean([r[key] for r in tail])))
               for key in ("objective_gap", "relative_objective_gap", "query_max_absolute_error", "alpha")}) if tail else {}
    return result
