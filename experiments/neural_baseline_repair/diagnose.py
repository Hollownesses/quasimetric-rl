"""Bounded optimization diagnostics; references are used only for measurement."""
import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from mechanism_suite.data import LoggedGraph, Sampler
from mechanism_suite.io import file_hash, read_json, write_json
from mechanism_suite.methods import create_method
from mechanism_suite.runner import source_manifest, verify_case


class Stratified(Sampler):
    @staticmethod
    def draw(rng, probabilities, count):
        cumulative = np.cumsum(probabilities)
        cumulative[-1] = 1.
        uniforms = (np.arange(count) + rng.random(count)) / count
        rng.shuffle(uniforms)
        return np.searchsorted(cumulative, uniforms, side="right")


def measure(model, data, structure, reference):
    goal = data.observations[int(data.goals[0])]
    values = model.distance(data.observations, goal)
    edges = model.distance(data.observations[data.src], data.observations[data.dst])
    risk = float(data.p_risk @ np.maximum(edges - data.costs, 0.) ** 2)
    a, b = structure['probe_edges']
    push = float(data.mu[0] @ values)
    return dict(step=model.steps, risk=risk, push=push,
                margin=float(data.costs[b]+values[data.dst[b]]-data.costs[a]-values[data.dst[a]]),
                reference_gap=reference['dual_upper']-push,
                lam=float(model.networks['lam']().detach()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--case', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--mode', choices=['iid', 'stratified', 'population'], default='iid')
    parser.add_argument('--budget', type=float, default=.0001)
    parser.add_argument('--steps', type=int, default=10000)
    parser.add_argument('--batch', type=int, default=256)
    parser.add_argument('--lr', type=float, default=.0003)
    parser.add_argument('--lr-end', type=float)
    parser.add_argument('--decay-start', type=int, default=0)
    parser.add_argument('--dual-lr', type=float, default=.003)
    parser.add_argument('--seed', type=int, default=2001)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    manifest = verify_case(args.case)
    data = LoggedGraph.load(args.case / manifest['train_file'])
    config = read_json(args.config) if args.config else {}
    config.update(risk_budget=args.budget, lr=args.lr, dual_lr=args.dual_lr)
    model = create_method('qrl', data, config, args.seed)
    sampler = (Stratified if args.mode == 'stratified' else Sampler)(data, 3001)
    if args.checkpoint:
        saved = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        assert saved['method']['config']['risk_budget'] == args.budget
        model.load_state_dict(saved['method'])
        if 'sampler' in saved:
            sampler.load_state_dict(saved['sampler'])
    for group in model.optimizers['distance'].param_groups:
        group['lr'] = args.lr
    for group in model.optimizers['lam'].param_groups:
        group['lr'] = args.dual_lr
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out/'protocol.json', dict(arguments=vars(args), config=config,
               source=source_manifest('qrl'), script_sha256=file_hash(__file__),
               input_checkpoint_sha256=file_hash(args.checkpoint) if args.checkpoint else None,
               diagnostic_only=True, oracle_training_labels=False,
               population_note='population mode uses exact weighted finite training log, no optimal labels'))
    structure = read_json(args.case/'evaluation/structure.json')
    ref = read_json(args.case/'evaluation/references.json')[str(args.budget)]
    start = model.steps
    started = time.perf_counter()
    rows = [measure(model, data, structure, ref)]
    # Exact quadrature is a diagnostic variance control, not an iid training claim.
    if args.mode == 'population':
        s, t = model.tensor(data.observations[data.src]), model.tensor(data.observations[data.dst])
        c, p = model.tensor(data.costs), model.tensor(data.p_risk)
        x, g = model.tensor(data.observations), model.tensor(np.broadcast_to(data.observations[data.goals[0]], data.observations.shape).copy())
        mu = model.tensor(data.mu[0])
    with (args.out/'history.jsonl').open('w') as log:
        for i in range(args.steps):
            if args.lr_end is not None:
                fraction = max(0, i-args.decay_start) / max(1, args.steps-1-args.decay_start)
                lr = args.lr_end + (args.lr-args.lr_end) * (1+math.cos(math.pi*fraction))/2
                for group in model.optimizers['distance'].param_groups:
                    group['lr'] = lr
            if args.mode == 'population':
                d = model.networks['distance']
                risk = (p * torch.relu(d(s,t)-c)**2).sum()
                push = (mu * d(x,g)).sum()
                lam = model.networks['lam']()
                model._step(-push + lam.detach()*risk + lam*(args.budget-risk.detach()))
                with torch.no_grad(): model.networks['lam'].log_value.clamp_(-20,20)
            else:
                model.update(sampler.sample(args.batch))
            if (i+1) % 1000 == 0 or i == args.steps-1:
                row = measure(model, data, structure, ref)
                row['seconds'] = time.perf_counter()-started
                rows.append(row)
                log.write(json.dumps(row)+'\n'); log.flush()
                print(args.out.name, row, flush=True)
    torch.save(dict(method=model.state_dict(),sampler=sampler.state_dict()), args.out/'checkpoint.pt')
    write_json(args.out/'result.json',dict(initial_step=start, additional_steps=args.steps,
               seconds=time.perf_counter()-started, trajectory=rows, final=rows[-1]))


if __name__ == '__main__':
    main()
