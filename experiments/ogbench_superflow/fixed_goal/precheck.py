"""Offline-only feasibility gate. Reference paths/weights never enter training."""
import json
import time
import numpy as np
from experiments.native_margin.shared import sha, write
from experiments.ogbench_superflow.fixed_goal.settings import CONFIG, HERE, OLD, ROOT
from experiments.ogbench_superflow.fixed_goal.data import read_log, cell_ids, state_index, balance, flow_stats


def precheck(raw, out):
    start = time.monotonic()
    out.mkdir(parents=True, exist_ok=False)
    (out/'PROTOCOL.md').write_bytes((HERE/'PROTOCOL.md').read_bytes())
    sources = list(HERE.glob('*.py'))+[HERE/'PROTOCOL.md']
    previous = json.loads((OLD/'frozen.json').read_text())
    for name, digest in previous['sources'].items():
        assert sha(ROOT/name)==digest, name
    frozen = dict(config=CONFIG, raw=str(raw), previous_run=str(OLD),
                  sources={str(p.relative_to(ROOT)):sha(p) for p in sources},
                  previous_sources=previous['sources'], inputs=previous['inputs'],
                  probe=previous['probe'], env_spec=previous['env_spec'],
                  initial_agent_sha256=previous['initial_agent_sha256'],
                  historical_stream_sha256=previous['historical_stream_sha256'],
                  previous_report_sha256=sha(OLD/'report.md'))
    write(out/'frozen_before_precheck.json', frozen)
    for name, digest in frozen['inputs'].items():
        assert sha(raw/name)==digest, name
    obs, act, terminal, valid = read_log(raw)
    goal = np.asarray(previous['probe']['case']['goal'], np.float32)
    probe = np.asarray(previous['probe']['case']['observation'], np.float32)
    n = len(obs); row = np.arange(n)
    inside = np.linalg.norm(obs-goal, axis=1)<=CONFIG['goal_radius']
    hits = np.minimum.accumulate(np.where(inside,row,n)[::-1])[::-1]
    ends = np.minimum.accumulate(np.where(terminal,row,n)[::-1])[::-1]
    eligible = (~terminal & ~inside & (hits<=ends)
                & ((hits-row)<=CONFIG['continuation_horizon'])
                & (np.linalg.norm(obs-probe, axis=1)>CONFIG['probe_exclusion_tolerance']))
    src = np.flatnonzero(eligible)
    cells = cell_ids(obs[src])
    routes = previous['probe']['routes']
    exclusive = {g:set(map(tuple,routes[g]))-set(map(tuple,routes['B' if g=='A' else 'A'])) for g in ('A','B')}
    groups = {g:np.array([tuple(c) in exclusive[g] for c in cells]) for g in ('A','B')}
    report = dict(passed=False, source_count=len(src), side_counts={g:int(v.sum()) for g,v in groups.items()},
                  demand_per_group=1., goal=goal.tolist(), probe_source_mass=0.,
                  criteria_frozen_sha256=sha(out/'frozen_before_precheck.json'), groups={})
    if not len(src) or not all(v.any() for v in groups.values()):
        report['failure']='Empty common or directional complete-continuation source pool.'
        write(out/'precheck.json',report); return False
    mu = {g:np.full(len(src),CONFIG['shared_source_weight']/len(src))
          +CONFIG['background_weight']*mask/mask.sum() for g,mask in groups.items()}
    # Export only source demand to the trainer, not the witness continuation or its weight.
    np.savez_compressed(out/'query_distribution.npz', source_rows=src, goal=goal,
                        mu_A=mu['A'],mu_B=mu['B'])
    cases=[c for c in json.loads((OLD/'cases.json').read_text()) if c['cohort']=='query']
    assert len(cases)==19 and cases[0]['observation']==probe.tolist()
    write(out/'cases.json',cases)
    with np.load(OLD/'heldout.npz') as data:
        heldout={k:data[k] for k in ('indices','observations','next_observations','actions')}
    np.savez_compressed(out/'heldout.npz',**heldout,
                        value_goals=np.broadcast_to(goal,heldout['observations'].shape))
    index=state_index(obs)
    # Enforce that a witness can assign one value to each network input (s,a,g).
    _, alias, counts = np.unique(np.c_[obs[valid],act[valid]],axis=0,
                                return_inverse=True,return_counts=True)
    report['duplicate_input_rows']=int(np.sum(counts-1))
    entry = ~inside[valid] & inside[valid+1]
    entry_frequency=float(entry.mean())
    report.update(goal_entry_edges=int(entry.sum()),goal_entry_probability=entry_frequency,
                  necessary_max_density_for_unit_absorption=1./entry_frequency,
                  complete_continuation_max=int((hits[src]-src).max()),
                  source_episode_count=int(len(np.unique(ends[src]))),
                  source_exclusive_cells={g:sorted(map(list,c)) for g,c in exclusive.items()})
    witnesses={}; okay=True
    for g in ('A','B'):
        demand=np.zeros(n,np.float64); demand[src]=mu[g]
        delta=demand.copy();np.add.at(delta,hits[src],-mu[g])
        # Restart the sum at episode boundaries to avoid accumulated roundoff
        # across independent paths (and to prohibit any cross-episode flow).
        rawflow=np.zeros(n,np.float64);lo=0
        for end in np.flatnonzero(terminal):
            rawflow[lo:end+1]=np.cumsum(delta[lo:end+1]);lo=end+1
        # Only remove floating-point summation dust at exactly unused rows.
        rawflow[np.abs(rawflow)<1e-14]=0.
        raw_balance=demand-(rawflow-np.r_[0.,rawflow[:-1]])
        raw_balance[inside]=0.
        raww=rawflow[valid]*len(valid)
        w=(np.bincount(alias,weights=raww)/counts)[alias]
        b,_=balance(obs,valid,w,src,mu[g],goal,index)
        expected_length=float(mu[g]@(hits[src]-src))
        tol=CONFIG['balance_tolerance']
        checks=dict(source_sum=abs(mu[g].sum()-1)<tol,
                    nonnegative_finite=bool(np.isfinite(w).all() and w.min()>=0),
                    complete_paths=bool(np.all(hits[src]<=ends[src]) and np.all((hits[src]-src)>0)),
                    no_terminal_outflow=bool(np.max(abs(rawflow[terminal]))<tol),
                    raw_balance=bool(np.abs(raw_balance).sum()<tol),
                    physical_balance=b['balance_l1_error']<tol and b['balance_max_error']<tol,
                    absorption=abs(b['absorption_mass']-1)<tol and b['goal_outflow']==0.,
                    path_cost_identity=abs(w.mean()-expected_length)<tol)
        checks={k:bool(v) for k,v in checks.items()}
        passed=all(checks.values()); okay &= passed
        report['groups'][g]=dict(passed=passed,checks=checks,balance=b,flow=flow_stats(w),
                 mean_logged_continuation_length=expected_length,
                 raw_balance_l1=float(np.abs(raw_balance).sum()),
                 functionization_max_change=float(np.max(abs(w-raww))),
                 A_source_mass=float(mu[g][groups['A']].sum()),
                 B_source_mass=float(mu[g][groups['B']].sum()))
        witnesses['w_'+g]=w
    np.savez_compressed(out/'reference_flow.npz',valid_rows=valid,source_rows=src,
                        arrival_rows=hits[src],**witnesses)
    frozen.update(query_sha256=sha(out/'query_distribution.npz'),
                  cases_sha256=sha(out/'cases.json'),heldout_sha256=sha(out/'heldout.npz'),
                  reference_sha256=sha(out/'reference_flow.npz'))
    write(out/'frozen.json',frozen)
    report.update(passed=bool(okay),seconds=time.monotonic()-start)
    write(out/'precheck.json',report)
    print('Offline feasibility',json.dumps(report,ensure_ascii=False),flush=True)
    return okay
