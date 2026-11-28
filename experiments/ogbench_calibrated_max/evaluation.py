"""Frozen official-task resets for an additional paired endpoint evaluation."""
import hashlib
import json
from pathlib import Path
import time

import jax
import numpy as np

from experiments.ogbench_diagnostics import core


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    with Path(path).open("x") as file:
        json.dump(value, file, indent=2, allow_nan=False)
        file.write("\n")


def freeze_bank(env, path):
    """Independent seeds; preserves training NumPy state; no learned selection."""
    if Path(path).exists():
        return json.loads(Path(path).read_text())
    rng = np.random.get_state()
    cases = []
    for task in range(1, 6):
        for episode in range(50):
            seed = 2026112300 + (task - 1) * 50 + episode
            np.random.seed(seed)
            env.action_space.seed(seed)
            observation, info = env.reset(seed=seed, options=dict(task_id=task, render_goal=False))
            cases.append(dict(name=f"task{task}_{episode:02d}", seed=seed, task=task,
                              observation=observation.tolist(), goal=info["goal"].tolist(),
                              integration=core.save_integration(env).tolist(), horizon=1000))
    np.random.set_state(rng)
    bank = dict(protocol="5 official tasks, 50 fixed complete resets per task, temperature 0",
                historical_resets_reconstructed=False, selection="model independent", cases=cases,
                source_sha256=sha(__file__), core_sha256=sha(core.__file__))
    write(path, bank)
    return bank


def paired_evaluate(agent, env, bank, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    rng = np.random.get_state()
    records = []
    actor_key = jax.random.PRNGKey(0)
    for case in bank["cases"]:
        # Match official batch-one action inference; no batched numerical change,
        # action search, successor oracle, or policy optimization at evaluation.
        def actor(observation, goal, step):
            return agent.sample_actions(observations=observation, goals=np.asarray(goal),
                                        seed=jax.random.fold_in(actor_key, step), temperature=0.)
        row, trajectory = core.rollout(env, case, actor=actor)
        row.update(name=case["name"], task=case["task"])
        records.append(row)
        np.savez_compressed(output / (case["name"] + ".npz"), **trajectory)
        if len(records) % 50 == 0:
            print(json.dumps(dict(paired_evaluation=str(output), episodes=len(records),
                                  task_successes=sum(r["success"] for r in records[-50:]))), flush=True)
    np.random.set_state(rng)
    tasks = {str(task): dict(successes=sum(r["success"] for r in records if r["task"] == task),
                            episodes=50) for task in range(1, 6)}
    result = dict(tasks=tasks, overall_success=float(np.mean([r["success"] for r in records])),
                  episodes=250, environment_steps=sum(r["steps"] for r in records),
                  seconds=time.perf_counter()-start, records=records,
                  policy="pinned official sample_actions; temperature=0; no Gaussian noise")
    write(output / "summary.json", result)
    return result


def main():
    import argparse
    import sys
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.raw.resolve() / "experiments/ogbench_critic"))
    import common
    import ogbench
    args.output.mkdir(parents=True, exist_ok=True)
    base, _ = common.load_base()
    before = common.tree_digest(base)
    env = ogbench.make_env_and_datasets("pointmaze-medium-navigate-v0", env_only=True)
    bank_path = args.output / "paired_cases.json"
    bank = freeze_bank(env, bank_path)
    result = paired_evaluate(base, env, bank, args.output / "qrl_100k_paired")
    env.close()
    assert common.tree_digest(base) == before
    write(args.output / "baseline_reuse.json", dict(
        checkpoint=str(common.BASE / "params_100000.pkl"), checkpoint_sha256=common.BASE_SHA,
        bank_sha256=sha(bank_path), no_training_updates=True, state_unchanged=True,
        historical_success=.8, paired_success=result["overall_success"],
        evaluation_seconds=result["seconds"]))


if __name__ == "__main__":
    main()
