"""Freeze, verify, and run the predeclared corridor experiment in a new directory."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import flax.serialization
import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import linprog
from experiments.neural_corridor_transport.model import CONFIG, ARMS, Transport, problem, metrics

HERE = Path(__file__).resolve().parent
CORE_FILES = [HERE/'PROTOCOL.md', HERE/'model.py', HERE/'run.py',
              ROOT/'experiments/ogbench_superflow/superflow.py']


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n')


def timestamp(): return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def preflight():
    n, rho = CONFIG['length'], CONFIG['rho']
    B = np.eye(n)
    B[np.arange(1,n),np.arange(n-1)] = -1
    mu = problem()['mu']
    lp = linprog(np.r_[np.ones(n),np.full(n,rho)],
                 A_ub=np.c_[-B,-np.eye(n)], b_ub=-mu, bounds=(0,None), method='highs')
    assert lp.success and abs(lp.fun-n) < 1e-9
    assert np.max(abs(lp.x[:n]-1)) < 1e-9
    ref = metrics(np.full(n,n), np.arange(n,-1,-1))
    assert ref['joint_pass'] and abs(ref['P']-n) < 1e-12 and ref['inner_gap']==0
    rng = np.random.default_rng(119)
    w = rng.uniform(.2,40,n); u = np.r_[rng.uniform(1,50,n),0.]
    def obj(a,b): return np.mean(a*(1+np.diff(b)))+b[0]
    expected_w = (1+np.diff(u))/n
    expected_u = mu-B@(w/n)
    fdw=[]; fdu=[]; h=1e-5
    for i in range(n):
        wp=w.copy(); wm=w.copy(); wp[i]+=h; wm[i]-=h
        up=u.copy(); um=u.copy(); up[i]+=h; um[i]-=h
        fdw.append((obj(wp,u)-obj(wm,u))/(2*h))
        fdu.append((obj(w,up)-obj(w,um))/(2*h))
    fd_error=max(float(np.max(abs(fdw-expected_w))),float(np.max(abs(fdu-expected_u))))
    assert fd_error < 1e-7
    def jl(a,b):
        full=jnp.r_[b,0.]
        return jnp.mean(a*(1+jnp.diff(full)))+b[0]
    jw,ju=jax.grad(jl,argnums=(0,1))(jnp.asarray(w),jnp.asarray(u[:-1]))
    ad_error=max(float(np.max(abs(np.asarray(jw)-expected_w))),float(np.max(abs(np.asarray(ju)-expected_u))))
    assert ad_error < 1e-5
    initial={}
    neural=Transport('neural_neural'); baseline=neural.initial(CONFIG['seeds'][0])
    for arm in ARMS:
        model=Transport(arm); state=model.initial(CONFIG['seeds'][0])
        iw,iu=model.outputs(state)
        assert np.max(abs(np.asarray(iw)-1)) < 2e-6
        assert np.max(abs(np.asarray(iu)[:-1]-1)) < 2e-6 and float(iu[-1])==0
        for component,kind in zip(('w','u'),ARMS[arm]):
            if kind=='neural':
                assert all(np.array_equal(a,b) for a,b in zip(jax.tree_util.tree_leaves(state[component]),jax.tree_util.tree_leaves(baseline[component])))
        objective=float(model.loss(state['w'],state['u']))
        calc=metrics(iw,iu)
        assert abs(objective-calc['H'])<1e-5
        # Network directional derivative at a fixed, non-trained initialization.
        directional_errors={}
        for component in ('w','u'):
            if ARMS[arm][0 if component=='w' else 1]!='neural': continue
            def chosen(p): return model.loss(p,state['u']) if component=='w' else model.loss(state['w'],p)
            grad=jax.grad(chosen)(state[component])
            # All-ones output-bias direction is nonzero with a zero output kernel.
            plus=jax.tree_util.tree_map(lambda x:x,state[component]); minus=jax.tree_util.tree_map(lambda x:x,state[component])
            plus={**plus,'Dense_2':{**plus['Dense_2'],'bias':plus['Dense_2']['bias']+.01}}
            minus={**minus,'Dense_2':{**minus['Dense_2'],'bias':minus['Dense_2']['bias']-.01}}
            finite=(float(chosen(plus))-float(chosen(minus)))/.02
            analytic=float(grad['Dense_2']['bias'][0]); err=abs(finite-analytic)
            assert err < 5e-4, (arm,component,finite,analytic)
            directional_errors[component]=err
        initial[arm]=dict(H=objective, metrics=calc, directional_errors=directional_errors)
    return dict(passed=True, linear_program_value=float(lp.fun), analytic_reference=ref,
                finite_difference_error=fd_error, autodiff_error=ad_error, initial=initial,
                oracle_used_for_training=False)


def check_sources(manifest):
    for rel,digest in manifest['sources'].items(): assert sha(ROOT/rel)==digest, rel


def run_one(model, seed, out, deadline, manifest):
    arm=model.arm; dest=out/f'{arm}_seed{seed}'; dest.mkdir()
    state=model.initial(seed); template=state; start=time.monotonic()
    records=[]; ws=[]; us=[]; steps=[]
    points=sorted({0,512,*range(CONFIG['log_every'],CONFIG['steps']+1,CONFIG['log_every'])})
    previous=0
    for point in points:
        if point>previous: state=model.block(state,length=point-previous)
        w,u=model.outputs(state); w=np.asarray(w); u=np.asarray(u)
        assert np.isfinite(w).all() and np.isfinite(u).all()
        m=metrics(w,u); record=dict(step=point,elapsed_seconds=time.monotonic()-start,**m)
        assert m['P'] >= CONFIG['length']-1e-3 and m['inner_gap']>=-1e-3
        records.append(record); ws.append(w); us.append(u); steps.append(point)
        with (dest/'history.jsonl').open('a') as stream: stream.write(json.dumps(record,allow_nan=False)+'\n')
        if point==0 or point==512 or point%2000==0:
            print(json.dumps(dict(arm=arm,seed=seed,**{k:record[k] for k in ('step','D','absorption','C','P','u_source','dual_violation','joint_pass','elapsed_seconds')})),flush=True)
        if time.monotonic()>deadline:
            (dest/'incomplete.msgpack').write_bytes(flax.serialization.to_bytes(state))
            np.savez_compressed(dest/'profiles_incomplete.npz',steps=steps,w=np.stack(ws),u=np.stack(us))
            raise TimeoutError('Predeclared total runtime budget exceeded; no continuation performed.')
        previous=point
    assert int(state['step'])==CONFIG['steps']
    assert int(state['w_opt'][0].count)==CONFIG['steps'] and int(state['u_opt'][0].count)==CONFIG['steps']
    (dest/'checkpoint.msgpack').write_bytes(flax.serialization.to_bytes(state))
    restored=flax.serialization.from_bytes(template,(dest/'checkpoint.msgpack').read_bytes())
    assert all(np.array_equal(a,b) for a,b in zip(jax.tree_util.tree_leaves(state),jax.tree_util.tree_leaves(restored)))
    rw,ru=model.outputs(restored)
    assert np.array_equal(np.asarray(rw),ws[-1]) and np.array_equal(np.asarray(ru),us[-1])
    np.savez_compressed(dest/'profiles.npz',steps=steps,w=np.stack(ws),u=np.stack(us))
    tail=[r for r in records if r['step']>=CONFIG['steps']-2000]
    result=dict(arm=arm,seed=seed,final=records[-1],
                tail=dict(checkpoints=len(tail),transport_pass_fraction=float(np.mean([r['transport_pass'] for r in tail])),
                          joint_pass_fraction=float(np.mean([r['joint_pass'] for r in tail])),
                          D_min=min(r['D'] for r in tail),D_max=max(r['D'] for r in tail),
                          absorption_min=min(r['absorption'] for r in tail),absorption_max=max(r['absorption'] for r in tail)),
                runtime_seconds=time.monotonic()-start,checkpoint_sha256=sha(dest/'checkpoint.msgpack'),
                profiles_sha256=sha(dest/'profiles.npz'),history_sha256=sha(dest/'history.jsonl'),
                updates=CONFIG['steps'],edge_reads=CONFIG['steps']*CONFIG['length'],
                goal_entry_reads=CONFIG['steps'],source_reads=CONFIG['steps'],roundtrip=True)
    write(dest/'result.json',result); check_sources(manifest)
    return result


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('output',type=Path); args=parser.parse_args()
    out=args.output.resolve(); out.mkdir(parents=True,exist_ok=False)
    started=time.monotonic()
    manifest=dict(config=CONFIG,started_at=timestamp(),python=sys.version,executable=sys.executable,
                  platform=platform.platform(),jax_devices=str(jax.devices()),jax_x64=bool(jax.config.jax_enable_x64),
                  dependencies={p:importlib.metadata.version(p) for p in ('jax','jaxlib','flax','optax','numpy','scipy','matplotlib')},
                  sources={str(p.relative_to(ROOT)):sha(p) for p in CORE_FILES})
    write(out/'manifest.json',manifest)
    shutil.copyfile(HERE/'PROTOCOL.md',out/'PROTOCOL.md')
    for path in CORE_FILES:
        dest=out/'source'/path.relative_to(ROOT); dest.parent.mkdir(parents=True,exist_ok=True); shutil.copyfile(path,dest)
    np.savez_compressed(out/'input.npz',**problem())
    write(out/'input_identity.json',dict(sha256=sha(out/'input.npz'),goal_entry_count=1,edges=32,
                                       source_mass=1,full_batch=True,training_labels=False))
    audit=preflight(); write(out/'preflight.json',audit)
    results=[]; models={'neural_neural':Transport('neural_neural')}; deadline=started+CONFIG['wall_seconds']
    for seed in CONFIG['seeds']:
        results.append(run_one(models['neural_neural'],seed,out,deadline,manifest))
        write(out/'progress.json',results)
    failed=[r['seed'] for r in results if not r['final']['joint_pass']]
    decision=dict(triggered=bool(failed),selected_seed=min(failed) if failed else None,
                  reason='Lowest numbered main seed failing the predeclared joint gate.' if failed else 'All main seeds passed.')
    write(out/'control_decision.json',decision)
    if failed:
        for arm in ('neural_table','table_neural','table_table'):
            models[arm]=Transport(arm)
            results.append(run_one(models[arm],min(failed),out,deadline,manifest))
            write(out/'progress.json',results)
    check_sources(manifest)
    write(out/'results.json',dict(completed=True,finished_at=timestamp(),runtime_seconds=time.monotonic()-started,
                                  control_decision=decision,runs=results))
    columns=['arm','seed','transport_pass','dual_pass','joint_pass','C','D','absorption','min_flow','P','H','inner_gap',
             'dual_violation','repaired_dual_bound','u_source','u_std','internal_drop_mean']
    with (out/'summary.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns); writer.writeheader()
        for r in results: writer.writerow({k:({'arm':r['arm'],'seed':r['seed'],**r['final']})[k] for k in columns})
    print('Training complete:',out,flush=True)


if __name__=='__main__': main()
