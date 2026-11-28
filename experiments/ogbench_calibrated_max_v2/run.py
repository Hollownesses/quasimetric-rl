"""Fixed-budget QRL comparison with current full-support Metal best responses."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import pickle
import random
import shutil
import sys
import time
from types import SimpleNamespace

import numpy as np

from experiments.ogbench_calibrated_max.run import atomic_json, append_csv

SETTINGS = dict(seed=0, train_steps=100000, batch_size=1024, log_interval=1000,
                eval_interval=10000, save_interval=10000, eval_episodes=50,
                eval_temperature=0., eval_gaussian=None, video_episodes=0,
                max_penalty=5., separation_interval=1000, early_audit_steps=[1, 100, 500],
                metal_batch_size=65536, native_refinement_topk=256,
                scan_batch_size=8192, gap_atol=1e-4, gap_rtol=.01,
                query_audit_interval=10000, diagnostic_rows=65536)
OLD_ROOT = Path("results/ogbench_calibrated_max_20261123")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    with Path(path).open("x") as file:
        json.dump(value, file, indent=2, allow_nan=False)
        file.write("\n")


def source_hashes():
    names = ["experiments/ogbench_calibrated_max_v2/"+name for name in
             ("run.py", "agent.py", "oracle.py", "working_set.py", "metal_oracle.py", "metal_worker.py", "iqe_union.metal")]
    names += ["experiments/ogbench_calibrated_max/run.py", "experiments/ogbench_calibrated_max/evaluation.py",
              "experiments/ogbench_calibrated_max/audit.py", "experiments/ogbench_diagnostics/core.py"]
    return {name: sha(name) for name in names}


def freeze(raw, root, common, torch_python):
    main = root/"main"
    verification = read(root/"verification/verification.json")
    assert verification["passed"] and verification["pilot_steps"] >= 200
    assert verification["solver"] == "current_full_support_metal_native_refine"
    assert verification["metal_batch_size"] == SETTINGS["metal_batch_size"]
    assert verification["native_refinement_topk"] == SETTINGS["native_refinement_topk"]
    assert torch_python.resolve() == Path(verification["torch_python"]).resolve()
    assert verification["gap_atol"] == SETTINGS["gap_atol"] and verification["gap_rtol"] == SETTINGS["gap_rtol"]
    tested_sources = read(root/"verification/source_sha256.json")
    for name in ("agent.py", "oracle.py", "working_set.py", "metal_oracle.py", "metal_worker.py", "iqe_union.metal"):
        assert sha(Path(__file__).with_name(name)) == tested_sources[name]
    previous = read(OLD_ROOT/"main/frozen_config.json")
    assert sha(Path(previous["baseline"])/"flags.json") == previous["baseline_flags_sha256"]
    base = read(Path(previous["baseline"])/"flags.json")
    for key in ("seed", "train_steps", "log_interval", "eval_interval", "save_interval", "eval_episodes",
                "eval_temperature", "eval_gaussian", "video_episodes"):
        assert SETTINGS[key] == base[key]
    assert SETTINGS["batch_size"] == base["agent"]["batch_size"]
    assert sha(Path(previous["baseline"])/"params_100000.pkl") == common.BASE_SHA
    main.mkdir(parents=True, exist_ok=False)
    for name in ("paired_cases.json", "baseline_reuse.json"):
        shutil.copy2(OLD_ROOT/name, root/name)
    shutil.copy2(OLD_ROOT/"main/diagnostic_sample.npz", main/"diagnostic_sample.npz")
    for name, digest in source_hashes().items():
        target = main/"source"/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(name, target)
    config = dict(reference_commit=previous["reference_commit"], upstream_commit=previous["upstream_commit"],
                  baseline=previous["baseline"], baseline_checkpoint_sha256=common.BASE_SHA,
                  baseline_paired_summary=str((OLD_ROOT/"qrl_100k_paired/summary.json").resolve()),
                  baseline_paired_summary_sha256=sha(OLD_ROOT/"qrl_100k_paired/summary.json"),
                  env_name=previous["env_name"], settings=SETTINGS,
                  agent_config=dict(base["agent"], max_penalty=5.), raw_root=str(raw.resolve()),
                  torch_python=str(torch_python.absolute()), oracle_metadata=verification["oracle_metadata"],
                  bank_sha256=sha(root/"paired_cases.json"), diagnostic_sample_sha256=sha(main/"diagnostic_sample.npz"),
                  data_sha256=previous["data_sha256"], validation_data_sha256=previous["validation_data_sha256"],
                  common_helper_sha256=sha(common.__file__), source_sha256=source_hashes(),
                  verification_sha256=sha(root/"verification/verification.json"),
                  failed_run=str(OLD_ROOT.resolve()), failed_run_resumed=False,
                  selection="fixed 100k endpoint; no policy-success-based tuning or checkpoint selection",
                  method=dict(target="official query loss + 5 * max_logged relu(d-1)^2 + official shared dynamics",
                      inner_solver="every update: all million valid edges at CURRENT parameters on Metal, top 256 refined in original JAX",
                      numerical_audit="independent full original-JAX scan at steps 0,1,100,500 and every 1000",
                      importance_weights=False, dual_log_weights=False, entropy_regularization=False,
                      gradient="one freshly selected worst logged edge, same theta as candidate evaluation",
                      global_claim="full logged support searched every step; float32 cross-backend selection independently audited, not claimed bit-identical",
                      gate="stop and save if native full maximum minus current oracle result exceeds atol + rtol * maximum; no audit witness fed to training",
                      actor_and_dynamics="unchanged official functions and shared gradients",
                      calibration="distance divided by final full-scan alpha; native actor unchanged"),
                  fairness="same seed/network/native sampler/lr/update cap/evaluation as QRL; extra GPU full-support forwards and CPU audits, separately counted; not compute matched")
    write(main/"frozen_config.json", config)
    (main/"frozen_config.sha256").write_text(sha(main/"frozen_config.json")+"\n")
    print(main/"frozen_config.json", flush=True)


def query_audit(agent, diagnostic, global_risk, alpha, previous):
    from experiments.ogbench_calibrated_max_v2.oracle import distances
    from experiments.ogbench_calibrated_max.audit import dynamics
    values = np.empty(len(diagnostic["observations"]), np.float32)
    dynamics_loss = 0.
    for offset in range(0, len(values), 1024):
        batch = {key: value[offset:offset+1024] for key, value in diagnostic.items()}
        values[offset:offset+1024] = np.asarray(distances(agent, batch["observations"], batch["value_goals"]))
        dynamics_loss += float(dynamics(agent, batch))
    dynamics_loss /= len(values)/1024
    push = float(np.mean(100*np.logaddexp(0., 5-values.astype(np.float64)/100)))
    calibrated = values/alpha
    result = dict(query_loss_fixed_sample=push, dynamics_loss_fixed_sample=dynamics_loss,
                  critic_max_objective_fixed_queries=push+5*global_risk+dynamics_loss,
                  query_distance_mean=float(values.mean()), calibration_alpha=alpha,
                  diagnostic_rows=len(values), neural_global_optimality_certified=False)
    if previous is not None:
        delta = np.abs(calibrated-previous)
        result["calibrated_query_change_since_previous_audit"] = dict(mean=float(delta.mean()), max=float(delta.max()))
    return result, calibrated


def train(raw, root, common):
    import jax
    from agents.qrl import QRLAgent
    from utils.evaluation import evaluate
    from utils.flax_utils import save_agent, restore_agent
    from experiments.ogbench_calibrated_max.evaluation import paired_evaluate
    from experiments.ogbench_calibrated_max_v2.agent import WorkingMaxAgent
    from experiments.ogbench_calibrated_max_v2.oracle import full_scan, evaluate_edges
    from experiments.ogbench_calibrated_max_v2.metal_oracle import MetalOracle
    assert jax.default_backend() == "cpu", "keep the official native training backend"
    main = root/"main"
    protocol = read(main/"frozen_config.json")
    assert protocol["source_sha256"] == source_hashes()
    assert protocol["settings"] == SETTINGS
    assert sha(main/"frozen_config.json") == (main/"frozen_config.sha256").read_text().strip()
    assert sha(common.__file__) == protocol["common_helper_sha256"]
    assert sha(root/"paired_cases.json") == protocol["bank_sha256"]
    assert sha(main/"diagnostic_sample.npz") == protocol["diagnostic_sample_sha256"]
    assert sha(raw/"experiments/ogbench_official_qrl/data/pointmaze-medium-navigate-v0.npz") == protocol["data_sha256"]
    assert sha(raw/"experiments/ogbench_official_qrl/data/pointmaze-medium-navigate-v0-val.npz") == protocol["validation_data_sha256"]
    with (main/"LAUNCHED").open("x") as file:
        file.write(str(time.time())+"\n")
    start = time.perf_counter()
    write(main/"pid.json", dict(pid=os.getpid()))
    config = protocol["agent_config"]
    for key in ("actor_hidden_dims", "value_hidden_dims"):
        config[key] = tuple(config[key])
    env, train_dataset, validation = common.load_data(config)
    valid = np.asarray(train_dataset.dataset.valid_idxs)
    observations = np.asarray(train_dataset.dataset["observations"])
    assert len(valid) == 1000000
    random.seed(0); np.random.seed(0)
    example = train_dataset.sample(1)
    agent = WorkingMaxAgent.create(0, example["observations"], example["actions"], config)
    initial = agent
    reference = QRLAgent.create(0, example["observations"], example["actions"], config)
    assert common.tree_equal(agent.network.params, reference.network.params)
    del reference
    write(main/"initialization.json", dict(official_seed0_parameters_equal=True, adam_count=0,
          parameter_digest=common.tree_digest(agent.network.params), failed_checkpoint_loaded=False,
          native_training_devices=[str(device) for device in jax.devices()]))
    with np.load(main/"diagnostic_sample.npz") as data:
        diagnostic = {key: data[key] for key in data.files}
    counters = dict(native_training_transition_reads=0, training_query_pairs=0,
        metal_searches=0, metal_valid_pair_evaluations=0, metal_adjacent_pair_evaluations=0,
        metal_encoded_observation_evaluations=0, native_refinement_pair_evaluations=0,
        selected_edge_gradient_pair_evaluations=0, validation_transition_reads=0,
        validation_mean_risk_pair_evaluations=0,
        separation_valid_pair_evaluations=0, separation_edge_pair_evaluations=0,
        diagnostic_query_pairs=0, diagnostic_dynamics_transitions=0,
        formal_evaluation_episodes=0, formal_evaluation_steps=0,
        training_seconds=0., first_update_seconds=0., metal_oracle_seconds=0., separation_seconds=0., diagnostic_seconds=0., evaluation_seconds=0.)
    atomic_json(main/"progress.json", dict(status="initializing_global_oracle", step=0, target_steps=100000,
                counters=counters, wall_seconds=time.perf_counter()-start))
    oracle = MetalOracle(protocol["torch_python"], observations, valid, main/"metal_worker.log",
                         batch_size=SETTINGS["metal_batch_size"], topk=SETTINGS["native_refinement_topk"])
    assert oracle.metadata == protocol["oracle_metadata"]
    write(main/"oracle_runtime.json", dict(worker_pid=oracle.process.pid, metadata=oracle.metadata))
    def search(current_agent):
        selected, distance, result = oracle.search(current_agent)
        counters["metal_searches"] += 1
        counters["metal_valid_pair_evaluations"] += result["scanned_valid_edges"]
        counters["metal_adjacent_pair_evaluations"] += result["scanned_adjacent_pairs"]
        counters["metal_encoded_observation_evaluations"] += result["encoded_observation_rows"]
        counters["native_refinement_pair_evaluations"] += result["native_refinement_pairs"]
        counters["metal_oracle_seconds"] += result["total_seconds"]
        return selected, distance, result
    def compact(result):
        return {k:v for k,v in result.items() if k not in ("indices", "distances", "full_distances")}
    _, _, initial_oracle = search(agent)
    first, _ = full_scan(agent, observations, valid, SimpleNamespace(indices=np.asarray(initial_oracle["indices"])),
                        batch_size=SETTINGS["scan_batch_size"])
    first.update(step=0, phase="initial_independent_native_audit", search=compact(initial_oracle), cpu_witness_inserted=False)
    assert first["passed"], "initial full-support numerical oracle failed"
    write(main/"separation_0.json", first)
    scan_pairs = ((len(valid)+SETTINGS["scan_batch_size"]-1)//SETTINGS["scan_batch_size"])*SETTINGS["scan_batch_size"]
    counters["separation_valid_pair_evaluations"] += len(valid)
    counters["separation_edge_pair_evaluations"] += scan_pairs
    counters["separation_seconds"] += first["seconds"]
    save_agent(agent, str(main), 0)
    digest = bytes(32)
    previous_query = None
    last_separation = first
    recent_update_seconds = []

    def checkpoint(step):
        if (main/f"aux_{step}.pkl").exists():
            return
        if not (main/f"params_{step}.pkl").exists():
            save_agent(agent, str(main), step)
        with (main/f"aux_{step}.pkl").open("xb") as file:
            pickle.dump(dict(oracle_has_no_history=True, numpy_rng=np.random.get_state(),
                python_rng=random.getstate(), env_rng=copy.deepcopy(env.unwrapped.np_random.bit_generator.state),
                action_rng=copy.deepcopy(env.action_space.np_random.bit_generator.state),
                counters=counters.copy(), batch_digest=digest, previous_query=previous_query,
                checkpoint_sha256=sha(main/f"params_{step}.pkl")), file)

    for step in range(1, SETTINGS["train_steps"]+1):
        tick = time.perf_counter()
        try:
            selected, selected_distance, oracle_result = search(agent)
        except Exception as error:
            checkpoint(step-1)
            stop = dict(status="oracle_runtime_failed", step=step-1, target_steps=100000,
                        formal_comparison_complete=False, error=repr(error), counters=counters,
                        wall_seconds=time.perf_counter()-start, last_checkpoint=step-1)
            write(main/"oracle_runtime_failure.json", stop)
            atomic_json(main/"progress.json", stop)
            env.close(); oracle.close()
            print(json.dumps(stop), flush=True)
            return 3
        native = train_dataset.dataset.get_random_idxs(1024)
        batch = train_dataset.sample(1024, idxs=native)
        selected_risk = max(0., selected_distance-1)**2
        batch.update(worst_observations=observations[[selected]], worst_next_observations=observations[[selected+1]])
        agent, info = agent.update(batch)
        info = {key: float(value) for key, value in info.items()}
        if not all(np.isfinite(value) for value in info.values()):
            raise FloatingPointError(f"nonfinite neural update at {step}")
        assert abs(info["value/selected_max_risk"]-selected_risk) <= 2e-4*(1+selected_risk)
        update_seconds = time.perf_counter()-tick
        counters["training_seconds"] += update_seconds
        if step == 1:
            counters["first_update_seconds"] = update_seconds
        else:
            recent_update_seconds.append(update_seconds)
            recent_update_seconds = recent_update_seconds[-100:]
        counters["native_training_transition_reads"] += 1024
        counters["training_query_pairs"] += 1024
        counters["selected_edge_gradient_pair_evaluations"] += 1
        digest = hashlib.sha256(digest+native.tobytes()).digest()
        if step % SETTINGS["log_interval"] == 0:
            val = validation.sample(1024)
            val_witness, _, validation_oracle = search(agent)
            val.update(worst_observations=observations[[val_witness]],
                       worst_next_observations=observations[[val_witness+1]])
            _, val_info = agent.total_loss(val, grad_params=None)
            metrics = dict(step=step, **{f"training/{key}": value for key, value in info.items()},
                           **{f"validation/{key}": float(value) for key, value in val_info.items()},
                           oracle_seconds=oracle_result["total_seconds"],
                           oracle_max_candidate_distance_error=oracle_result["gpu_cpu_max_candidate_distance_error"],
                           training_seconds=counters["training_seconds"], wall_seconds=time.perf_counter()-start)
            from experiments.ogbench_calibrated_max_v2.oracle import distances
            val_d = np.asarray(distances(agent, val["observations"], val["next_observations"]))
            metrics["validation/uniform_mean_squared_slack"] = float(np.mean(np.maximum(val_d-1, 0)**2))
            assert all(np.isfinite(value) for value in metrics.values())
            append_csv(main/"train.csv", metrics)
            counters["validation_transition_reads"] += 1024
            counters["validation_mean_risk_pair_evaluations"] += 1024

        if step % SETTINGS["separation_interval"] == 0 or step in SETTINGS["early_audit_steps"]:
            if step % SETTINGS["log_interval"] == 0:
                current_oracle = validation_oracle
            else:
                _, _, current_oracle = search(agent)
            separated, _ = full_scan(agent, observations, valid, SimpleNamespace(indices=np.asarray(current_oracle["indices"])),
                batch_size=SETTINGS["scan_batch_size"], atol=SETTINGS["gap_atol"], rtol=SETTINGS["gap_rtol"],
                return_distances=False)
            separated.update(step=step, penalized_missing_risk=5*separated["inner_gap_before_refresh"],
                             search=compact(current_oracle), cpu_witness_inserted=False)
            counters["separation_valid_pair_evaluations"] += len(valid)
            counters["separation_edge_pair_evaluations"] += scan_pairs
            counters["separation_seconds"] += separated["seconds"]
            if not separated["passed"]:
                # Save the failing current oracle result; CPU audit witnesses
                # are never inserted to manufacture an apparent pass.
                write(main/f"separation_{step}.json", separated)
                checkpoint(step)
                stop = dict(status="solver_gate_failed", step=step, target_steps=100000,
                            formal_comparison_complete=False, separation=separated, counters=counters,
                            wall_seconds=time.perf_counter()-start, last_checkpoint=step)
                write(main/"solver_gate_failure.json", stop)
                atomic_json(main/"progress.json", stop)
                (main/"STOPPED_SOLVER_GAP").write_text("Independent native full-support oracle gap exceeded frozen tolerance.\n")
                env.close()
                oracle.close()
                print(json.dumps(stop), flush=True)
                return 2
            write(main/f"separation_{step}.json", separated)
            last_separation = separated
            print(json.dumps(dict(separation=separated)), flush=True)
            if step % SETTINGS["query_audit_interval"] == 0:
                tick = time.perf_counter()
                audit, previous_query = query_audit(agent, diagnostic, separated["global_max_risk"],
                                                    separated["calibration_alpha"], previous_query)
                audit.update(step=step, separation=separated)
                write(main/f"audit_{step}.json", audit)
                counters["diagnostic_seconds"] += time.perf_counter()-tick
                counters["diagnostic_query_pairs"] += len(previous_query)
                counters["diagnostic_dynamics_transitions"] += len(previous_query)

        if step == 1 or step % SETTINGS["eval_interval"] == 0:
            tick = time.perf_counter()
            row = dict(step=step)
            for task in range(1, 6):
                stats, trajectories, _ = evaluate(agent, env, task_id=task, config=config,
                    num_eval_episodes=50, num_video_episodes=0, eval_temperature=0., eval_gaussian=None)
                row[f"task{task}_success"] = float(stats["success"])
                counters["formal_evaluation_episodes"] += len(trajectories)
                counters["formal_evaluation_steps"] += sum(len(t["action"]) for t in trajectories)
            row["overall_success"] = float(np.mean([row[f"task{t}_success"] for t in range(1, 6)]))
            append_csv(main/"eval.csv", row)
            counters["evaluation_seconds"] += time.perf_counter()-tick
            print(json.dumps(dict(evaluation=row)), flush=True)
        if step % SETTINGS["save_interval"] == 0:
            checkpoint(step)
        if step == 1 or step % 100 == 0:
            atomic_json(main/"progress.json", dict(status="running", step=step, target_steps=100000,
                counters=counters, wall_seconds=time.perf_counter()-start, last_separation=last_separation,
                median_recent_update_seconds=float(np.median(recent_update_seconds)) if recent_update_seconds else None,
                native_batch_digest=digest.hex()))
            if step % 1000 == 0:
                print(json.dumps(dict(step=step, wall_seconds=time.perf_counter()-start)), flush=True)
    restored = restore_agent(initial, str(main), 100000)
    assert common.tree_equal(agent, restored) and int(restored.network.opt_state[0].count) == 100000
    with (main/"aux_100000.pkl").open("rb") as file:
        aux = pickle.load(file)
    assert aux["oracle_has_no_history"]
    paired = paired_evaluate(restored, env, read(root/"paired_cases.json"), main/"paired_endpoint")
    env.close()
    oracle.close()
    done = dict(status="complete", steps=100000, counters=counters, wall_seconds=time.perf_counter()-start,
                paired_success=paired["overall_success"], paired_evaluation_seconds=paired["seconds"],
                final_checkpoint_sha256=sha(main/"params_100000.pkl"), checkpoint_round_trip=True,
                all_independent_oracle_audits_passed=True, neural_global_optimality_certified=False,
                native_batch_digest=digest.hex())
    write(main/"completion.json", done)
    atomic_json(main/"progress.json", done)
    (main/"COMPLETE").write_text("100k updates, oracle gates and paired evaluation complete.\n")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "train"))
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--torch-python", type=Path,
                        default=Path(__file__).resolve().parents[3]/"quasimetric-rl/.venv/bin/python")
    args = parser.parse_args()
    sys.path.insert(0, str(args.raw.resolve()/"experiments/ogbench_critic"))
    import common
    if args.command == "freeze":
        freeze(args.raw, args.output, common, args.torch_python)
    else:
        sys.exit(train(args.raw.resolve(), args.output, common))


if __name__ == "__main__":
    main()
