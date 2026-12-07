"""Paired small-graph training using the archived round-2 optimizer and batch tapes."""
from concurrent.futures import ProcessPoolExecutor
import fcntl
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

from fixture import digest
from round2 import read, read_inputs, save_json, train_arm
from training import initialize, tree_digest


def archive(cfg):
    return Path(__file__).resolve().parents[3] / cfg['round2']


def is_old(case, cfg):
    return case in cfg['small']['existing_cases']


def input_dir(out, cfg, case):
    return archive(cfg)/case if is_old(case,cfg) else out/'small'/'graphs'/case


def methods(case, cfg):
    if is_old(case,cfg) and case != 'play':
        return [('B','a'),('budget','a'),('budget','b')]
    return [('B','natural'),('budget','natural')]


def run_dir(out, cfg, case, seed, method, frequency):
    if seed == 0 and is_old(case,cfg):
        return archive(cfg)/case/'runs'/f'{method}_{frequency}'
    return out/'small'/f'seed{seed}'/case/'runs'/f'{method}_{frequency}'


@lru_cache(maxsize=2)
def prepared(out, case, seed):
    cfg = read(out/'config.json')
    parent = read(archive(cfg)/'round2_manifest.json')
    settings = {**parent['settings'], 'network_seed':seed}
    data = read_inputs(input_dir(out,cfg,case))
    graph, weights, queries, actor_goals, truth = data
    agent = initialize(graph, truth['action_count'], settings)
    hashes = dict(tape_sha256=digest(queries,actor_goals), graph_sha256=digest(graph.pixels,graph.edges,graph.groups,graph.reach),
                  weight_sha256={k:digest(v) for k,v in weights.items()})
    if is_old(case,cfg):
        assert all(parent['cases'][case][k] == v for k,v in hashes.items())
    manifest = dict(design={'readout_steps':cfg['small']['readout_steps'],'curve_interval':128},settings=settings,
                    cases={case:hashes},init_sha256=tree_digest(agent.network.params),
                    initial_adam_sha256=tree_digest(agent.network.opt_state),round2_sha256=parent['run_sha256'])
    manifest['run_sha256'] = sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
    case_dir = out/'small'/f'seed{seed}'/case
    case_dir.mkdir(parents=True,exist_ok=True)
    return manifest,data,agent,case_dir


def worker(job):
    from runtime import prepare
    prepare()
    out,case,seed,method,freq,target = job
    manifest,data,agent,case_dir = prepared(out,case,seed)
    with (case_dir/'.manifest.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        fn=case_dir/'manifest.json'
        if fn.exists():
            assert read(fn)==manifest
        else:
            save_json(fn,manifest)
    path=case_dir/'runs'/f'{method}_{freq}'
    path.mkdir(parents=True,exist_ok=True)
    with (path/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        train_arm(case_dir,case,method,freq,manifest,data,agent,target)


def train(args,out,cfg):
    spec=cfg['small']
    cases=list(spec['existing_cases']) if args.suite!='new' else []
    if args.suite!='existing':
        cases.extend(read(out/'small'/'selection.json')['cases'])
    if args.case:
        if not set(args.case)<=set(cases):
            raise ValueError(f'Choose a subset of {cases}')
        cases=list(args.case)
    target=args.target or spec['main_step']
    if target not in (2048,4096) or args.workers<1:
        raise ValueError('Use target 2048 or 4096 and a positive worker count')
    jobs=[(out,c,s,m,f,target) for c in cases for s in spec['seeds'] if s or not is_old(c,cfg)
          for m,f in methods(c,cfg)]
    if args.workers==1:
        for job in jobs:
            worker(job)
    else:
        # Spawn imports the parent module before the pinned vendor path is added.
        import os,sys
        os.environ['PYTHONPATH']=os.pathsep.join(str(x) for x in sys.path if x)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(worker,jobs))
