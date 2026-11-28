"""100k seed0 experiment matching 29ddd49, with a stochastic max-risk solver."""
import argparse
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import pickle
import random
import shutil
import sys
import time

import numpy as np

from experiments.ogbench_calibrated_max.saddle import SimplexAdversary

SETTINGS = dict(seed=0, train_steps=100000, batch_size=1024, log_interval=1000,
                eval_interval=10000, save_interval=10000, eval_episodes=50,
                eval_temperature=0., eval_gaussian=None, video_episodes=0,
                max_penalty=5., adversary_rate=.0001, adversary_exploration=.5,
                adversary_seed=1701, adversary_batch_size=1024,
                scan_interval=10000, scan_batch_size=8192, diagnostic_rows=65536,
                diagnostic_seed=230117, validation_adversary_seed=1702)


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")
    temporary.replace(path)


def append_csv(path, row):
    exists = Path(path).exists()
    with Path(path).open("a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def source_hashes():
    names = ("run.py", "agent.py", "saddle.py", "audit.py", "evaluation.py")
    root = Path(__file__).parent
    return {name: hashlib.sha256((root/name).read_bytes()).hexdigest() for name in names}


def freeze(raw, output, common):
    from experiments.ogbench_calibrated_max.evaluation import sha, write
    output.mkdir(parents=True, exist_ok=False)
    _, cfg = common.load_base()
    smoke = output.parent / "smoke/verification.json"
    verification = json.loads(smoke.read_text())
    assert verification["finite_updates"] == 30 and verification["checkpoint_round_trip"]
    root = Path(__file__).resolve().parents[2]
    sources = output / "source"
    sources.mkdir()
    for p in Path(__file__).parent.glob("*.py"):
        shutil.copy2(p, sources / p.name)
    raw_flags = common.BASE / "flags.json"
    write(output / "frozen_config.json", dict(
        reference_commit="29ddd492587ebb31aa7308e6ac8239c6f5949d04",
        upstream_commit=(raw / "experiments/ogbench_official_qrl/OFFICIAL_COMMIT").read_text().strip(),
        env_name="pointmaze-medium-navigate-v0", settings=SETTINGS,
        agent_config=dict(cfg, max_penalty=SETTINGS["max_penalty"]),
        baseline_flags_sha256=sha(raw_flags), baseline_checkpoint_sha256=common.BASE_SHA,
        data_sha256=sha(raw / "experiments/ogbench_official_qrl/data/pointmaze-medium-navigate-v0.npz"),
        validation_data_sha256=sha(raw / "experiments/ogbench_official_qrl/data/pointmaze-medium-navigate-v0-val.npz"),
        bank_sha256=sha(output.parent / "paired_cases.json"), source_sha256=source_hashes(),
        baseline=str(common.BASE), raw_root=str(raw), source_root=str(root),
        common_helper_sha256=sha(common.__file__),
        smoke_verification_sha256=sha(smoke), selection=f"fixed {SETTINGS['train_steps']} endpoint, no checkpoint/hyperparameter selection",
        method=dict(name="calibrated_max_stochastic_saddle", distance_risk="5 * max_logged relu(d-1)^2",
                    solver="unregularized simplex adversary; simultaneous Adam descent / entropic mirror ascent",
                    proposal="0.5 q + 0.5 uniform; both gradients importance corrected",
                    query_loss="official 100 * softplus(5 - d/100), unchanged",
                    calibration="distance / max(1, complete logged maximum edge distance)",
                    actor="official DDPG+BC and sample_actions, unchanged",
                    dynamics="official gradient coupling, unchanged",
                    differences_from_qrl=["fixed penalty 5 replaces learned mean-risk multiplier/eps constraint",
                                          "q-weighted local risk instead of mean risk",
                                          "additional independent 1024-transition risk batch per update"],
                    differences_from_small_graph_max=["official monotone concave query utility instead of linear push",
                                                     "stochastic saddle solver instead of an exact max oracle at every update",
                                                     "official shared-encoder dynamics and learned actor retained"],
                    convergence="audit the full-support dual best-response gap and fixed-query changes; no neural global-optimum certificate"),
        io_adaptations=["local CSV, no W&B service", "raw checkpoint/data reused read-only",
                        "full-support diagnostic scans every 10k", "additional paired endpoint episodes"],
        fairness="same seed0/network/native batch/Adam lr/goals/updates/official evaluation cadence; extra adversary reads and audit costs separately reported; no assertion of equal FLOPs or historical exact RNG replay"))
    (output / "frozen_config.sha256").write_text(sha(output / "frozen_config.json")+"\n")
    print(output / "frozen_config.json", flush=True)


def train(raw, output, common, resume_step):
    import jax
    from agents.qrl import QRLAgent
    from utils.evaluation import evaluate
    from utils.flax_utils import save_agent, restore_agent
    from experiments.ogbench_calibrated_max.agent import CalibratedMaxAgent
    from experiments.ogbench_calibrated_max.audit import full_audit
    from experiments.ogbench_calibrated_max.evaluation import sha, write, paired_evaluate
    frozen_path = output / "frozen_config.json"
    assert sha(frozen_path) == (output / "frozen_config.sha256").read_text().strip()
    protocol = json.loads(frozen_path.read_text())
    assert protocol["settings"] == SETTINGS and protocol["source_sha256"] == source_hashes()
    assert protocol["common_helper_sha256"] == sha(common.__file__)
    assert sha(output.parent / "paired_cases.json") == protocol["bank_sha256"]
    settings = protocol["settings"]
    config = protocol["agent_config"]
    for key in ("value_hidden_dims", "actor_hidden_dims"):
        config[key] = tuple(config[key])
    env, dataset, validation = common.load_data(config)
    assert len(dataset.dataset.valid_idxs) == 1000000
    random.seed(0)
    np.random.seed(0)
    example = dataset.sample(1)
    agent = CalibratedMaxAgent.create(0, example["observations"], example["actions"], config)
    reference = QRLAgent.create(0, example["observations"], example["actions"], config)
    assert common.tree_equal(agent.network.params, reference.network.params)
    del reference
    adversary = SimplexAdversary(len(dataset.dataset.valid_idxs), batch_size=settings["adversary_batch_size"],
                                 rate=settings["adversary_rate"], exploration=settings["adversary_exploration"],
                                 seed=settings["adversary_seed"])
    validation_adversary_rng = np.random.default_rng(settings["validation_adversary_seed"])
    valid = np.asarray(dataset.dataset.valid_idxs)
    observations = np.asarray(dataset.dataset["observations"])
    counters = dict(native_training_transition_reads=0, training_query_pairs=0, training_adversary_transition_reads=0,
                    validation_native_transition_reads=0, validation_adversary_transition_reads=0,
                    audit_edge_pairs=0, audit_query_pairs=0, audit_dynamics_transitions=0,
                    formal_evaluation_episodes=0, formal_evaluation_steps=0,
                    training_seconds=0., audit_seconds=0., evaluation_seconds=0.)
    digest = bytes(32)
    diagnostic_path = output / "diagnostic_sample.npz"
    if not diagnostic_path.exists():
        numpy_state = np.random.get_state()
        np.random.seed(settings["diagnostic_seed"])
        diagnostic = dataset.sample(settings["diagnostic_rows"])
        np.random.set_state(numpy_state)
        np.savez_compressed(diagnostic_path, **diagnostic)
    with np.load(diagnostic_path) as data:
        diagnostic = {key: data[key] for key in data.files}
    previous_query = None
    start_step = 0
    prior_wall = 0.
    if resume_step is not None:
        agent = restore_agent(agent, str(output), resume_step)
        with (output / f"aux_{resume_step}.pkl").open("rb") as file:
            auxiliary = pickle.load(file)
        assert auxiliary["checkpoint_sha256"] == sha(output / f"params_{resume_step}.pkl")
        adversary = SimplexAdversary.from_state_dict(auxiliary["adversary"])
        np.random.set_state(auxiliary["numpy_rng"])
        random.setstate(auxiliary["python_rng"])
        env.unwrapped.np_random.bit_generator.state = auxiliary["env_rng"]
        env.action_space.np_random.bit_generator.state = auxiliary["action_rng"]
        validation_adversary_rng.bit_generator.state = auxiliary["validation_adversary_rng"]
        counters, digest = auxiliary["counters"], auxiliary["batch_digest"]
        previous_query, prior_wall = auxiliary["previous_query"], auxiliary["wall_seconds"]
        start_step = resume_step
        assert int(agent.network.opt_state[0].count) == adversary.steps == start_step
    else:
        with (output / "LAUNCHED").open("x") as file:
            file.write(str(time.time())+"\n")
        save_agent(agent, str(output), 0)
        write(output / "initialization.json", dict(parameters_match_official_seed0=True,
              params_sha256=common.tree_digest(agent.network.params), adam_count=0,
              diagnostic_sample_sha256=sha(diagnostic_path)))
    start = time.perf_counter()
    atomic_json(output / "pid.json", dict(pid=os.getpid(), resume_step=resume_step))
    for step in range(start_step+1, settings["train_steps"]+1):
        tick = time.perf_counter()
        native_indices = dataset.dataset.get_random_idxs(settings["batch_size"])
        batch = dataset.sample(settings["batch_size"], idxs=native_indices)
        ids, weights, proposal = adversary.sample()
        edge_indices = valid[ids]
        batch.update(risk_observations=observations[edge_indices],
                     risk_next_observations=observations[edge_indices+1],
                     risk_weights=weights.astype(np.float32))
        agent, info = agent.update(batch)
        risks = np.asarray(info.pop("value/dual_risks"))
        adversary.update(ids, proposal, risks)
        counters["training_seconds"] += time.perf_counter()-tick
        counters["native_training_transition_reads"] += settings["batch_size"]
        counters["training_query_pairs"] += settings["batch_size"]
        counters["training_adversary_transition_reads"] += len(ids)
        digest = hashlib.sha256(digest + native_indices.tobytes()).digest()
        if step % settings["log_interval"] == 0:
            metrics = {"step": step, **{f"training/{key}": float(value) for key, value in info.items()}}
            val = validation.sample(settings["batch_size"])
            # Independent training-support adversary draw for validation. This
            # is NOT a validation-support maximum; ordinary val edge risk is
            # reported separately, keeping the distinction explicit.
            q = adversary.probabilities()
            proposal_all = (1-adversary.exploration)*q + adversary.exploration/adversary.size
            cdf = np.cumsum(proposal_all); cdf[-1] = 1.
            ids_v = np.searchsorted(cdf, validation_adversary_rng.random(adversary.batch_size))
            rows_v = valid[ids_v]
            val.update(risk_observations=observations[rows_v], risk_next_observations=observations[rows_v+1],
                       risk_weights=(q[ids_v]/proposal_all[ids_v]).astype(np.float32))
            _, val_info = agent.total_loss(val, grad_params=None)
            val_info.pop("value/dual_risks")
            metrics.update({f"validation/{key}": float(value) for key, value in val_info.items()})
            val_distances = np.asarray(common.distances(agent, val["observations"], val["next_observations"]))
            metrics["validation/uniform_mean_squared_slack"] = float(np.mean(np.maximum(val_distances-1, 0)**2))
            metrics["time/total_seconds"] = prior_wall + time.perf_counter()-start
            metrics["time/training_seconds"] = counters["training_seconds"]
            assert all(np.isfinite(value) for value in metrics.values())
            append_csv(output / "train.csv", metrics)
            counters["validation_native_transition_reads"] += settings["batch_size"]
            counters["validation_adversary_transition_reads"] += adversary.batch_size

        if step == 1 or step % settings["eval_interval"] == 0:
            tick = time.perf_counter()
            row = dict(step=step)
            for task in range(1, 6):
                result, trajectories, _ = evaluate(agent, env, task_id=task, config=config,
                    num_eval_episodes=settings["eval_episodes"], num_video_episodes=0,
                    eval_temperature=0., eval_gaussian=None)
                row[f"task{task}_success"] = float(result["success"])
                counters["formal_evaluation_episodes"] += len(trajectories)
                counters["formal_evaluation_steps"] += sum(len(t["action"]) for t in trajectories)
            row["overall_success"] = float(np.mean([row[f"task{t}_success"] for t in range(1, 6)]))
            counters["evaluation_seconds"] += time.perf_counter()-tick
            append_csv(output / "eval.csv", row)
            print(json.dumps(dict(evaluation=row)), flush=True)

        if step % settings["scan_interval"] == 0:
            result, calibrated_query = full_audit(agent, adversary, dataset, diagnostic, step, settings["scan_batch_size"])
            if previous_query is not None:
                delta = np.abs(calibrated_query-previous_query)
                result["calibrated_query_change_since_previous_audit"] = dict(mean=float(delta.mean()), max=float(delta.max()))
            previous_query = calibrated_query
            counters["audit_edge_pairs"] += len(valid)
            counters["audit_query_pairs"] += len(calibrated_query)
            counters["audit_dynamics_transitions"] += len(calibrated_query)
            counters["audit_seconds"] += result["seconds"]
            write(output / f"audit_{step}.json", result)
            print(json.dumps(dict(full_support_audit=result)), flush=True)

        if step % settings["save_interval"] == 0:
            save_agent(agent, str(output), step)
            with (output / f"aux_{step}.pkl").open("xb") as file:
                pickle.dump(dict(adversary=adversary.state_dict(), numpy_rng=np.random.get_state(),
                    python_rng=random.getstate(), env_rng=copy.deepcopy(env.unwrapped.np_random.bit_generator.state),
                    action_rng=copy.deepcopy(env.action_space.np_random.bit_generator.state),
                    validation_adversary_rng=copy.deepcopy(validation_adversary_rng.bit_generator.state),
                    counters=counters, batch_digest=digest, previous_query=previous_query,
                    wall_seconds=prior_wall+time.perf_counter()-start,
                    checkpoint_sha256=sha(output / f"params_{step}.pkl")), file)
        if step == 1 or step % 100 == 0:
            progress = dict(status="running", step=step, target_steps=settings["train_steps"],
                            wall_seconds=prior_wall+time.perf_counter()-start, counters=counters,
                            native_batch_digest=digest.hex(), last_sampled_max_risk=float(risks.max()))
            atomic_json(output / "progress.json", progress)
            if step % 1000 == 0:
                print(json.dumps(dict(step=step, wall_seconds=progress["wall_seconds"],
                                      training_seconds=counters["training_seconds"])), flush=True)
    # Fixed endpoint: require a genuine saved-state round trip before paired eval.
    restored = restore_agent(agent, str(output), settings["train_steps"])
    assert common.tree_equal(agent, restored)
    assert int(restored.network.opt_state[0].count) == settings["train_steps"]
    assert adversary.steps == settings["train_steps"]
    with (output / f"aux_{settings['train_steps']}.pkl").open("rb") as file:
        saved_auxiliary = pickle.load(file)
    restored_adversary = SimplexAdversary.from_state_dict(saved_auxiliary["adversary"])
    np.testing.assert_array_equal(adversary.log_weights, restored_adversary.log_weights)
    assert saved_auxiliary["checkpoint_sha256"] == sha(output / f"params_{settings['train_steps']}.pkl")
    bank = json.loads((output.parent / "paired_cases.json").read_text())
    paired = paired_evaluate(restored, env, bank, output / "paired_endpoint")
    env.close()
    summary = dict(status="complete", steps=settings["train_steps"], counters=counters,
                   wall_seconds=prior_wall+time.perf_counter()-start,
                   paired_evaluation_seconds=paired["seconds"], paired_success=paired["overall_success"],
                   final_checkpoint_sha256=sha(output / f"params_{settings['train_steps']}.pkl"),
                   checkpoint_round_trip=True, training_data_source=protocol["data_sha256"],
                   native_batch_digest=digest.hex(), convergence_claim=False,
                   note="Completion is budget/evaluation completion, not a neural global-convergence certificate.")
    write(output / "completion.json", summary)
    atomic_json(output / "progress.json", summary)
    (output / "COMPLETE").write_text(f"{settings['train_steps']} updates, endpoint audits and paired evaluation complete.\n")
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "train"))
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume-step", type=int)
    args = parser.parse_args()
    raw = args.raw.resolve()
    sys.path.insert(0, str(raw / "experiments/ogbench_critic"))
    import common
    if args.command == "freeze":
        freeze(raw, args.output, common)
    else:
        train(raw, args.output, common, args.resume_step)


if __name__ == "__main__":
    main()
