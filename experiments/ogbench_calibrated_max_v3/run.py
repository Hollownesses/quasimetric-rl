"""Frozen maximum-risk experiment with transactional updates and full restarts."""
import argparse
import copy
import fcntl
import hashlib
import os
from pathlib import Path
import pickle
import random
import shutil
import signal
import sys
import time

import numpy as np

from experiments.ogbench_calibrated_max_v3.state import (
    atomic_bytes, atomic_json, append_csv, capture_rng, restore_rng, sha, read,
    save_checkpoint, load_checkpoint, mark_failure, output_snapshot, rollback_outputs)
from experiments.ogbench_calibrated_max_v2.run import SETTINGS as PREVIOUS_SETTINGS

SETTINGS = dict(PREVIOUS_SETTINGS, save_interval=500)
PREVIOUS = Path("results/ogbench_calibrated_max_v2_20261123")


def source_hashes():
    paths = ["experiments/ogbench_calibrated_max_v3/" + name for name in
             ("agent.py", "metal_oracle.py", "state.py", "run.py", "launch.py")]
    paths += ["experiments/ogbench_calibrated_max_v2/" + name for name in
              ("agent.py", "oracle.py", "working_set.py", "metal_oracle.py", "metal_worker.py",
               "iqe_union.metal", "run.py")]
    paths += ["experiments/ogbench_calibrated_max/" + name for name in
              ("run.py", "audit.py", "evaluation.py")]
    paths += ["experiments/ogbench_diagnostics/core.py"]
    return {p: sha(p) for p in paths}


def freeze(raw, root, common, verification=False):
    previous = read(PREVIOUS / "main/frozen_config.json")
    if not verification:
        proof = read(root / "verification/verification.json")
        if not proof["passed"] or proof["source_sha256"] != source_hashes():
            raise RuntimeError("actual cross-process save/exit/resume verification required for these sources")
    base = read(Path(previous["baseline"]) / "flags.json")
    for key in ("seed", "train_steps", "log_interval", "eval_interval", "eval_episodes",
                "eval_temperature", "eval_gaussian", "video_episodes"):
        assert SETTINGS[key] == base[key]
    assert SETTINGS["batch_size"] == base["agent"]["batch_size"]
    assert sha(Path(previous["baseline"]) / "params_100000.pkl") == common.BASE_SHA
    main = root / "main"
    main.mkdir(parents=True, exist_ok=False)
    for name in ("paired_cases.json", "baseline_reuse.json"):
        shutil.copy2(PREVIOUS / name, root / name)
    shutil.copy2(PREVIOUS / "main/diagnostic_sample.npz", main / "diagnostic_sample.npz")
    for name in source_hashes():
        dst = main / "source" / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(name, dst)
    protocol = dict(previous, settings=SETTINGS, raw_root=str(raw.resolve()),
                    source_sha256=source_hashes(), mode="verification" if verification else "formal",
                    prior_v2_failure=str((PREVIOUS / "jax_failure_11605/diagnosis.json").resolve()),
                    verification_sha256=None if verification else sha(root / "verification/verification.json"))
    protocol["method"] = dict(previous["method"],
        inner_solver="current full million-edge Metal search; top 256 native canonical value_and_grad",
        gradient="canonical compiled 256-edge risk and derivative; add query/official dynamics/actor gradients; one unchanged Adam step",
        numerical_audit="independent full original-JAX scan compared with the actual canonical risk executable",
        compilation_boundary="risk forward and reverse in one executable; no batch-one reevaluation",
        checkpoint="atomic complete state every 500 committed updates, before post-update diagnostics; resume pending stage")
    protocol["fairness"] += "; checkpoint interval changed from 10000 to 500 for restart safety"
    atomic_json(main / "frozen_config.json", protocol)
    atomic_bytes(main / "frozen_config.sha256", (sha(main / "frozen_config.json") + "\n").encode())
    print(str(main / "frozen_config.json"), flush=True)


class NumericalConsistencyError(RuntimeError):
    pass


class Runner:
    def __init__(self, args, common):
        self.args, self.common = args, common
        self.root, self.main = args.output.resolve(), args.output.resolve() / "main"
        self.attempt = args.attempt or f"{time.time_ns()}_{os.getpid()}"
        self.attempt_dir = self.main / "attempts" / self.attempt
        self.context = dict(attempted_step=0, committed_step=0, phase="initialization")
        self.agent = self.state = self.env = self.oracle = None
        self.phase_rng = self.phase_state = self.phase_outputs = None
        self.last_checkpoint = None
        self.start = time.perf_counter()
        self.wall_base = 0.

    def wall(self):
        return self.wall_base + time.perf_counter() - self.start

    def inflight(self, **fields):
        self.context.update(fields)
        atomic_json(self.main / "inflight.json", dict(self.context, updated_unix=time.time(), pid=os.getpid(),
                    counters=self.state["counters"] if self.state else None))

    def progress(self, status="running"):
        atomic_json(self.main / "progress.json", dict(status=status, step=self.state["step"],
            phase=self.state["phase"], target_steps=100000, pid=os.getpid(), attempt=self.attempt,
            counters=self.state["counters"], wall_seconds=self.wall(),
            last_checkpoint=self.last_checkpoint, last_separation=self.state["last_separation"],
            median_recent_update_seconds=float(np.median(self.state["recent"])) if self.state["recent"] else None,
            native_batch_digest=self.state["digest"].hex(), formal_comparison_complete=False,
            updated_unix=time.time()))

    def checkpoint(self, kind="scheduled"):
        self.state["wall_seconds"] = self.wall()
        tick = time.perf_counter()
        self.last_checkpoint = save_checkpoint(self.main, self.agent, self.state, self.env,
                                               self.config_sha, kind=kind)
        self.state["counters"]["checkpoint_seconds"] += time.perf_counter() - tick
        self.progress()
        return self.last_checkpoint

    def initialize(self):
        import jax
        from agents.qrl import QRLAgent
        from experiments.ogbench_calibrated_max_v3.agent import CoherentMaxAgent
        from experiments.ogbench_calibrated_max_v3.metal_oracle import MetalOracle
        if jax.default_backend() != "cpu":
            raise RuntimeError("official training backend must remain CPU")
        self.protocol = read(self.main / "frozen_config.json")
        self.config_sha = sha(self.main / "frozen_config.json")
        assert self.config_sha == (self.main / "frozen_config.sha256").read_text().strip()
        assert self.protocol["source_sha256"] == source_hashes()
        assert self.protocol["settings"] == SETTINGS
        assert sha(self.common.__file__) == self.protocol["common_helper_sha256"]
        assert sha(self.root / "paired_cases.json") == self.protocol["bank_sha256"]
        assert sha(self.main / "diagnostic_sample.npz") == self.protocol["diagnostic_sample_sha256"]
        data_dir = self.args.raw.resolve() / "experiments/ogbench_official_qrl/data"
        assert sha(data_dir / "pointmaze-medium-navigate-v0.npz") == self.protocol["data_sha256"]
        assert sha(data_dir / "pointmaze-medium-navigate-v0-val.npz") == self.protocol["validation_data_sha256"]
        assert sha(Path(self.protocol["baseline"]) / "params_100000.pkl") == self.protocol["baseline_checkpoint_sha256"]
        assert sha(Path(self.protocol["baseline_paired_summary"])) == self.protocol["baseline_paired_summary_sha256"]
        if self.args.fail_at is not None and self.protocol["mode"] != "verification":
            raise ValueError("failure injection is forbidden in a formal run")
        if self.args.checkpoint and not self.args.resume:
            raise ValueError("--checkpoint requires --resume")
        self.attempt_dir.mkdir(parents=True, exist_ok=False)
        atomic_json(self.attempt_dir / "started.json", dict(pid=os.getpid(), resume=self.args.resume,
                    started_unix=time.time(), requested_checkpoint=str(self.args.checkpoint)))
        config = copy.deepcopy(self.protocol["agent_config"])
        for key in ("actor_hidden_dims", "value_hidden_dims"):
            config[key] = tuple(config[key])
        self.config = config
        self.env, self.dataset, self.validation = self.common.load_data(config)
        self.valid = np.asarray(self.dataset.dataset.valid_idxs)
        self.observations = np.asarray(self.dataset.dataset["observations"])
        assert len(self.valid) == 1000000
        random.seed(0)
        np.random.seed(0)
        example = self.dataset.sample(1)
        initial = CoherentMaxAgent.create(0, example["observations"], example["actions"], config)
        self.initial = initial
        reference = QRLAgent.create(0, example["observations"], example["actions"], config)
        assert self.common.tree_equal(initial.network.params, reference.network.params)
        assert self.common.tree_equal(initial.network.opt_state, reference.network.opt_state)
        with np.load(self.main / "diagnostic_sample.npz") as data:
            self.diagnostic = {key: data[key] for key in data.files}
        if self.args.resume:
            agent, payload, manifest = load_checkpoint(self.main, initial, self.config_sha, self.args.checkpoint)
            rollback_outputs(self.main, payload["outputs"], self.attempt)
            restore_rng(self.env, payload["random"])
            self.agent, self.state, self.last_checkpoint = agent, payload["state"], manifest
            self.wall_base = self.state["wall_seconds"]
            self.start = time.perf_counter()
            for name in ("FAILED", "failure.json", "STOPPED.json", "runtime.json"):
                p = self.main / name
                if p.exists():
                    shutil.copy2(p, self.attempt_dir / ("previous_" + name))
                    p.unlink()
            atomic_json(self.attempt_dir / "restored.json", dict(checkpoint=manifest,
                step=self.state["step"], adam_count=int(agent.network.opt_state[0].count),
                agent_digest=self.common.tree_digest(agent), batch_digest=self.state["digest"].hex(),
                parameter_digest=self.common.tree_digest(agent.network.params),
                optimizer_digest=self.common.tree_digest(agent.network.opt_state),
                jax_rng=np.asarray(agent.rng)))
        else:
            if (self.main / "LAUNCHED").exists():
                raise RuntimeError("existing run requires --resume")
            atomic_json(self.main / "LAUNCHED", dict(pid=os.getpid(), unix=time.time()))
            self.agent = initial
            counters = {k: 0 for k in (
                "native_training_transition_reads", "training_query_pairs", "committed_updates",
                "metal_searches", "metal_valid_pair_evaluations", "metal_adjacent_pair_evaluations",
                "metal_encoded_observation_evaluations", "native_candidate_forward_gradient_pairs",
                "risk_gradient_calls", "validation_transition_reads", "validation_mean_risk_pair_evaluations",
                "separation_valid_pair_evaluations", "separation_edge_pair_evaluations",
                "diagnostic_query_pairs", "diagnostic_dynamics_transitions",
                "formal_evaluation_episodes", "formal_evaluation_steps")}
            counters.update({k: 0. for k in ("training_seconds", "first_update_seconds", "metal_oracle_seconds",
                "separation_seconds", "diagnostic_seconds", "evaluation_seconds", "checkpoint_seconds")})
            self.state = dict(step=0, phase="initial_audit", counters=counters, digest=bytes(32),
                              previous_query=None, last_separation=None, recent=[], wall_seconds=0.,
                              info=None, oracle_result=None)
            atomic_json(self.main / "initialization.json", dict(official_seed0_parameters_equal=True,
                official_optimizer_equal=True, parameter_digest=self.common.tree_digest(initial.network.params),
                failed_checkpoint_loaded=False, native_training_devices=[str(d) for d in jax.devices()]))
        self.progress("initializing_global_oracle")
        self.oracle = MetalOracle(self.protocol["torch_python"], self.observations, self.valid,
                                  self.attempt_dir / "metal_worker.log",
                                  batch_size=SETTINGS["metal_batch_size"], topk=SETTINGS["native_refinement_topk"])
        assert self.oracle.metadata == self.protocol["oracle_metadata"]
        atomic_json(self.attempt_dir / "oracle.json", dict(worker_pid=self.oracle.process.pid,
                                                         metadata=self.oracle.metadata))

    def risk(self):
        from experiments.ogbench_calibrated_max_v3.agent import maximum_value_and_grad
        indices, result = self.oracle.candidates(self.agent)
        c = self.state["counters"]
        c["metal_searches"] += 1
        for key, field in (("metal_valid_pair_evaluations", "scanned_valid_edges"),
                           ("metal_adjacent_pair_evaluations", "scanned_adjacent_pairs"),
                           ("metal_encoded_observation_evaluations", "encoded_observation_rows")):
            c[key] += result[field]
        c["metal_oracle_seconds"] += result["total_seconds"]
        self.inflight(stage="canonical_maximum", candidate_rows=indices,
                      metal_candidate_distances=result["distances"],
                      oracle_request_sha256=result["request_sha256"])
        c["native_candidate_forward_gradient_pairs"] += len(indices)
        c["risk_gradient_calls"] += 1
        risk_result = maximum_value_and_grad(self.agent, self.observations[indices],
                                             self.observations[indices + 1], indices.astype(np.int32))
        risk, info, grad = risk_result
        values = {key: np.asarray(value) for key, value in info.items()}
        position = int(values["selected_candidate_position"])
        selected = int(values["selected_source_row"])
        d = float(values["selected_edge_distance"])
        risk_value = float(risk)
        expected = float(np.square(np.maximum(np.float32(d) - np.float32(1), np.float32(0))))
        tolerance = 8 * np.finfo(np.float32).eps * max(1., abs(expected))
        self.inflight(stage="canonical_maximum_checked", selected_source_row=selected,
            selected_observation=self.observations[selected], next_observation=self.observations[selected + 1],
            native_candidate_distances=values["candidate_distances"], selected_edge_distance=d,
            selected_max_risk=risk_value, scalar_check_risk=expected,
            scalar_check_error=abs(risk_value - expected), scalar_check_tolerance=tolerance)
        if (not all(np.isfinite(v).all() for v in values.values()) or not np.isfinite(risk_value) or
            selected != int(indices[position]) or position != int(values["candidate_distances"].argmax()) or
            abs(risk_value - expected) > tolerance or
            float(values["candidate_distances"][position]) != d):
            raise NumericalConsistencyError("canonical forward/risk/selection inconsistent; see edge and values in failure context")
        result.update(refined_max_distance=d, selected_source_row=selected, selected_max_risk=risk_value,
            native_refinement_pairs=len(indices),
            gpu_cpu_max_candidate_distance_error=float(np.max(np.abs(values["candidate_distances"] - np.asarray(result["distances"])))))
        return risk_result, result

    @staticmethod
    def compact(result):
        return {k: v for k, v in result.items() if k not in ("indices", "distances", "full_distances")}

    def audit(self, result):
        from experiments.ogbench_calibrated_max_v2.oracle import full_scan
        tick = time.perf_counter()
        separated, risks = full_scan(self.agent, self.observations, self.valid,
                                     batch_size=SETTINGS["scan_batch_size"])
        indices = np.asarray(result["indices"])
        same_scan_max = float(risks[np.searchsorted(self.valid, indices)].max())
        maximum = separated["global_max_risk"]
        canonical = result["selected_max_risk"]
        gap = max(0., maximum - canonical)
        selection_gap = max(0., maximum - same_scan_max)
        allowed = SETTINGS["gap_atol"] + SETTINGS["gap_rtol"] * maximum
        separated.update(step=self.state["step"], canonical_max_risk=canonical,
            candidate_max_in_full_scan=same_scan_max, inner_gap_before_refresh=gap,
            cross_executable_risk_difference=canonical - same_scan_max,
            relative_inner_gap_before_refresh=gap / max(maximum, 1e-12),
            candidate_selection_gap=selection_gap, allowed_gap=allowed,
            passed=bool(max(gap, selection_gap, abs(canonical - same_scan_max)) <= allowed),
            search=self.compact(result), cpu_witness_inserted=False)
        c = self.state["counters"]
        c["separation_valid_pair_evaluations"] += len(self.valid)
        c["separation_edge_pair_evaluations"] += int(np.ceil(len(self.valid) / SETTINGS["scan_batch_size"])) * SETTINGS["scan_batch_size"]
        c["separation_seconds"] += time.perf_counter() - tick
        atomic_json(self.main / f"separation_{self.state['step']}.json", separated)
        self.inflight(stage="independent_full_audit", separation=separated)
        if not separated["passed"]:
            raise NumericalConsistencyError("independent full-support JAX audit exceeded frozen tolerance")
        self.state["last_separation"] = separated
        print(str({"audit_step": self.state["step"], "global_risk": maximum, "canonical_risk": canonical,
                   "gap": gap, "passed": True}), flush=True)

    def update(self):
        tick = time.perf_counter()
        step = self.state["step"] + 1
        risk_result, oracle_result = self.risk()
        native = self.dataset.dataset.get_random_idxs(1024)
        batch = self.dataset.sample(1024, idxs=native)
        c = self.state["counters"]
        c["native_training_transition_reads"] += 1024
        c["training_query_pairs"] += 1024
        self.inflight(stage="native_gradient_and_Adam", batch_indices_sha256=hashlib.sha256(native.tobytes()).hexdigest())
        if self.args.fail_at == step:
            self.inflight(injected_failure=True, injection="after canonical edge/risk calculation, before Adam commit")
            raise NumericalConsistencyError("intentional verification failure; real edge and computed values recorded")
        updated, info = self.agent.update_with_risk(batch, risk_result)
        scalar_info = {key: float(value) for key, value in info.items() if np.ndim(value) == 0}
        self.inflight(update_metrics=scalar_info)
        if not all(np.isfinite(v) for v in scalar_info.values()) or not scalar_info["state/finite"]:
            raise FloatingPointError("nonfinite model, Adam or training metrics; proposed update NOT committed")
        if int(updated.network.opt_state[0].count) != step:
            raise RuntimeError("Adam count does not match proposed update")
        duration = time.perf_counter() - tick
        next_state = dict(self.state, step=step, phase="post_update", info=scalar_info,
                          oracle_result=self.compact(oracle_result),
                          digest=hashlib.sha256(self.state["digest"] + native.tobytes()).digest())
        c["committed_updates"] += 1
        c["training_seconds"] += duration
        if step == 1:
            c["first_update_seconds"] = duration
        else:
            next_state["recent"] = (self.state["recent"] + [duration])[-100:]
        self.agent, self.state = updated, next_state
        self.inflight(committed_step=step, stage="committed", phase="post_update")
        if step % SETTINGS["save_interval"] == 0:
            self.checkpoint()

    def post_update(self):
        from utils.evaluation import evaluate
        from experiments.ogbench_calibrated_max_v2.oracle import distances
        from experiments.ogbench_calibrated_max_v2.run import query_audit
        step, c = self.state["step"], self.state["counters"]
        current_result = None
        if step % SETTINGS["log_interval"] == 0:
            val = self.validation.sample(1024)
            c["validation_transition_reads"] += 1024
            risk_result, current_result = self.risk()
            _, info = self.agent.total_loss(val, grad_params=None)
            info = {k: float(v) for k, v in info.items()}
            for key in ("value/value_loss", "value/total_loss"):
                info[key] += SETTINGS["max_penalty"] * float(risk_result[0])
            info["value/selected_max_risk"] = float(risk_result[0])
            metrics = dict(step=step, **{"training/" + k: v for k, v in self.state["info"].items()},
                           **{"validation/" + k: v for k, v in info.items()},
                           training_seconds=c["training_seconds"], wall_seconds=self.wall())
            val_d = np.asarray(distances(self.agent, val["observations"], val["next_observations"]))
            c["validation_mean_risk_pair_evaluations"] += len(val_d)
            metrics["validation/uniform_mean_squared_slack"] = float(np.square(np.maximum(val_d - 1, 0)).mean())
            if not all(np.isfinite(v) for v in metrics.values()):
                raise FloatingPointError("nonfinite validation metrics")
            append_csv(self.main / "train.csv", metrics)
        if step % SETTINGS["separation_interval"] == 0 or step in SETTINGS["early_audit_steps"]:
            if current_result is None:
                _, current_result = self.risk()
            self.audit(current_result)
            if step % SETTINGS["query_audit_interval"] == 0:
                tick = time.perf_counter()
                separated = self.state["last_separation"]
                audit, previous = query_audit(self.agent, self.diagnostic, separated["global_max_risk"],
                                             separated["calibration_alpha"], self.state["previous_query"])
                self.state["previous_query"] = previous
                atomic_json(self.main / f"audit_{step}.json", dict(audit, step=step, separation=separated))
                c["diagnostic_seconds"] += time.perf_counter() - tick
                c["diagnostic_query_pairs"] += len(previous)
                c["diagnostic_dynamics_transitions"] += len(previous)
        if step == 1 or step % SETTINGS["eval_interval"] == 0:
            tick = time.perf_counter()
            row = dict(step=step)
            for task in range(1, 6):
                self.inflight(stage="official_evaluation", evaluation_task=task)
                stats, trajectories, _ = evaluate(self.agent, self.env, task_id=task, config=self.config,
                    num_eval_episodes=50, num_video_episodes=0, eval_temperature=0., eval_gaussian=None)
                row[f"task{task}_success"] = float(stats["success"])
                c["formal_evaluation_episodes"] += len(trajectories)
                c["formal_evaluation_steps"] += sum(len(t["action"]) for t in trajectories)
            row["overall_success"] = float(np.mean([row[f"task{t}_success"] for t in range(1, 6)]))
            append_csv(self.main / "eval.csv", row)
            c["evaluation_seconds"] += time.perf_counter() - tick
            print(str({"evaluation": row}), flush=True)
        self.state["phase"] = "ready"
        if step == 1 or step % 100 == 0:
            self.progress()

    def finalize(self):
        import flax.serialization
        from experiments.ogbench_calibrated_max.evaluation import paired_evaluate
        if self.state["step"] != 100000 or self.state["phase"] != "ready":
            raise RuntimeError("finalization before fixed endpoint")
        self.checkpoint("final")
        restored, payload, _ = load_checkpoint(self.main, self.initial, self.config_sha)
        assert self.common.tree_equal(restored, self.agent)
        atomic_bytes(self.main / "params_100000.pkl", pickle.dumps(dict(agent=payload["agent"]), protocol=4))
        endpoint = self.main / "paired_endpoint"
        if endpoint.exists():
            shutil.move(str(endpoint), str(self.attempt_dir / "previous_partial_paired_endpoint"))
        paired = paired_evaluate(restored, self.env, read(self.root / "paired_cases.json"), endpoint)
        done = dict(status="complete", step=100000, target_steps=100000, formal_comparison_complete=True,
                    counters=self.state["counters"], wall_seconds=self.wall(),
                    native_batch_digest=self.state["digest"].hex(),
                    paired_success=paired["overall_success"], paired_evaluation_seconds=paired["seconds"],
                    checkpoint_round_trip=True, final_checkpoint_sha256=sha(self.main / "params_100000.pkl"),
                    last_separation=self.state["last_separation"], neural_global_optimality_certified=False)
        atomic_json(self.main / "completion.json", done)
        atomic_json(self.main / "progress.json", done)
        atomic_json(self.main / "COMPLETE", done)

    def run(self):
        try:
            self.initialize()
            while True:
                self.phase_rng = capture_rng(self.env)
                self.phase_state = copy.deepcopy(self.state)
                self.phase_outputs = output_snapshot(self.main)
                phase = self.state["phase"]
                attempted = self.state["step"] + (1 if phase == "ready" else 0)
                self.context = dict(attempted_step=attempted, committed_step=self.state["step"], phase=phase)
                self.inflight(stage=phase)
                if phase == "initial_audit":
                    _, result = self.risk()
                    self.audit(result)
                    self.state["phase"] = "ready"
                    self.checkpoint("initial")
                elif phase == "post_update":
                    self.post_update()
                elif self.args.stop_after is not None and self.state["step"] >= self.args.stop_after:
                    self.checkpoint("stopped")
                    self.progress("stopped")
                    atomic_json(self.main / "STOPPED.json", dict(step=self.state["step"], attempt=self.attempt,
                                checkpoint=self.last_checkpoint, intentional=True))
                    return 0
                elif self.state["step"] == SETTINGS["train_steps"]:
                    self.finalize()
                    return 0
                else:
                    self.update()
        except BaseException as error:
            mark_failure(self.main, self.context, error, self.state, self.attempt)
            try:
                if self.phase_rng is not None and self.state["step"] == self.phase_state["step"]:
                    restore_rng(self.env, self.phase_rng)
                if self.phase_state is not None and self.state["step"] == self.phase_state["step"]:
                    counters = self.state["counters"]
                    self.state = copy.deepcopy(self.phase_state)
                    self.state["counters"] = counters  # attempted work is charged, even if retried
                    rollback_outputs(self.main, self.phase_outputs, self.attempt)
                if self.agent is not None and self.state is not None:
                    self.state["wall_seconds"] = self.wall()
                    manifest = save_checkpoint(self.main, self.agent, self.state, self.env,
                                               self.config_sha, kind="emergency")
                    atomic_json(self.attempt_dir / "emergency_checkpoint.json", manifest)
                    failure = read(self.main / "failure.json")
                    failure["emergency_checkpoint"] = manifest
                    atomic_json(self.main / "failure.json", failure)
                    progress = read(self.main / "progress.json")
                    progress["last_checkpoint"] = manifest
                    atomic_json(self.main / "progress.json", progress)
            except BaseException as save_error:
                atomic_json(self.attempt_dir / "emergency_save_failed.json", dict(error=repr(save_error)))
            import traceback
            traceback.print_exc()
            return 2
        finally:
            if self.oracle is not None:
                try:
                    self.oracle.close()
                except Exception as error:
                    atomic_json(self.attempt_dir / "cleanup_error.json", dict(error=repr(error)))
            if self.env is not None:
                self.env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "train"))
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verification", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--fail-at", type=int)
    parser.add_argument("--attempt")
    args = parser.parse_args()
    sys.path.insert(0, str(args.raw.resolve() / "experiments/ogbench_critic"))
    import common
    if args.command == "freeze":
        freeze(args.raw, args.output, common, args.verification)
        return
    main_dir = args.output.resolve() / "main"
    with (main_dir / "training.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        def interrupted(signum, frame):
            raise InterruptedError(f"training received signal {signum}")
        signal.signal(signal.SIGTERM, interrupted)
        signal.signal(signal.SIGINT, interrupted)
        sys.exit(Runner(args, common).run())


if __name__ == "__main__":
    main()
