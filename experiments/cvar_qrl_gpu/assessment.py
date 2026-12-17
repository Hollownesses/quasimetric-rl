"""Checkpoint-only measurements. No evaluation output is used for training."""
from hashlib import sha256
from pathlib import Path
import numpy as np
import jax
import ogbench
from flax import serialization as fs
from experiments.ogbench_diagnostics.core import rollout, load_case
from experiments.ar_qrl.train import tree_hash, digest, read
from checkpoint import atomic, put, state_of_sampler, restore_sampler
from actor_kernel import step as actor_step, KEY, EXTRA, frozen_digest

BANK = Path(__file__).resolve().parent/'bundle/paired_cases.json'
ENV = 'pointmaze-medium-navigate-v0'


def policy_rollouts(agent, dest, count):
    cases = read(BANK)['cases']
    assert len(cases)==250 and 1 <= count <= 50
    keys = jax.random.split(jax.random.PRNGKey(0), 1000)
    def action(s, g, t):
        return agent.sample_actions(np.asarray(s),np.asarray(g),seed=keys[t],temperature=0.)
    identity = dict(bank=digest(BANK), model=tree_hash(agent.network.params), per_task=count)
    file = dest/'episodes.json'
    saved = read(file) if file.exists() else dict(identity=identity,rows=[])
    if saved['identity'] != identity:
        raise RuntimeError('Mismatched evaluation input')
    rows = saved['rows']
    subset = [c for i,c in enumerate(cases) if i%50<count]
    assert [r['case'] for r in rows] == [c['name'] for c in subset[:len(rows)]]
    env = ogbench.make_env_and_datasets(ENV, env_only=True)
    try:
        for case in subset[len(rows):]:
            row,trace = rollout(env,case,actor=action)
            row.update(task=case['task'],case=case['name'])
            rows.append(row)
            if case['task']==3:
                # Post-hoc diagnosis only, never passed back to the learner.
                (dest/'task3').mkdir(parents=True, exist_ok=True)
                np.savez_compressed(dest/'task3'/case['name'], **trace)
            if len(rows)%10==0 or len(rows)%count==0:
                put(file, saved)
    finally:
        env.close()
    hits = [sum(r['success'] for r in rows if r['task']==i) for i in range(1,6)]
    assert len(rows)==5*count
    score = dict(per_task=count, by_task=hits, total=sum(hits), trials=len(rows),
                 rate=sum(hits)/len(rows), mean_steps=sum(r['steps'] for r in rows)/len(rows),
                 task3_stuck=sum(r['task']==3 and not r['success'] and
                                 r['max_last100_displacement']<.01 for r in rows))
    put(dest/'summary.json',score)
    print(dest.name,score,flush=True)
    return score


def extra_actor(log, agent, dest, extra):
    # Split off the original optimizer and sampler at this exact checkpoint.
    frozen = frozen_digest(agent)
    stream = sha256()
    start = int(agent.network.opt_state[0].count)
    for i in range(extra):
        agent,loss = actor_step(agent, log.gather(log.draw(stream)))
        if (i+1)%100==0 or i+1==extra:
            if not np.isfinite(float(loss)):
                raise FloatingPointError('Non-finite actor loss')
    assert frozen_digest(agent)==frozen and int(agent.network.opt_state[0].count)==start+extra
    actor = agent.network.params[KEY]
    assert all(np.isfinite(np.asarray(x)).all() for x in jax.tree_util.tree_leaves(actor))
    atomic(dest/'actor.msgpack',fs.to_bytes(actor))
    put(dest/'fit.json',dict(extra=extra,frozen=frozen,batches=stream.hexdigest(),
                             actor_sha=digest(dest/'actor.msgpack')))
    return agent


def task3_field(agent, scale):
    # Independent 0.2 geometry grid, for interpretation only.
    from experiments.ogbench_diagnostics.core import geometry, build_graph, graph_metrics, ANCHOR
    from experiments.ar_qrl.train import distances
    from scipy.spatial import cKDTree
    cases = read(BANK)['cases'][100:150]
    env = ogbench.make_env_and_datasets(ENV,env_only=True)
    try:
        load_case(env,cases[0])
        nodes,graph = build_graph(*geometry(env))
    finally:
        env.close()
    assert len(nodes)==7091 and graph.nnz==53950
    tree = cKDTree(nodes)
    rows=[]
    for c in cases:
        xy = nodes.astype('f')
        goal = np.asarray(c['goal'])
        g = np.broadcast_to(goal.astype('f'),xy.shape)
        v = np.asarray(distances(agent,xy,g),dtype=float)*scale
        assert np.isfinite(v).all()
        stats,arrays = graph_metrics(nodes,graph,v,goal=goal,anchor=ANCHOR)
        rows.append(dict(case=c['name'],
                         start_descent=bool(arrays['reachable'][tree.query(c['observation'])[1]]),
                         gate_gap_ratio=stats['minimum_peak_gap']/max(stats['anchor_value'],1e-9)))
    return dict(strict_descent=sum(r['start_descent'] for r in rows),
                median_gate_gap_ratio=float(np.median([r['gate_gap_ratio'] for r in rows])),rows=rows)


def evaluate(log, agent, record, dest, smoke=False, field=True):
    data = dest/'summary.json'
    if data.exists():
        assert read(data)['tree']==record['tree']
        return read(data)
    np_state = state_of_sampler()
    result = dict(step=record['step'],tree=record['tree'],smoke=smoke)
    try:
        count,extra = (1,3) if smoke else (50,EXTRA)
        result['joint'] = policy_rollouts(agent,dest/'joint',count)
        restore_sampler(np_state)
        fork = extra_actor(log,agent,dest/'actor_only',extra)
        result['actor_only'] = policy_rollouts(fork,dest/'actor_only',count)
        if field:
            field_result = task3_field(agent,record['scale'])
            put(dest/'task3_geometry.json',field_result)
            result['task3'] = {k:v for k,v in field_result.items() if k!='rows'}
        assert tree_hash((agent.network.params,agent.network.opt_state,agent.rng)) == record['tree']
    finally:
        restore_sampler(np_state)
    put(data,result)
    return result
