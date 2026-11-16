"""Predeclared solver grid, equal gradient budgets, and dense stability windows."""
import argparse
import csv
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT))
import flax.serialization
import jax
import jax.numpy as jnp
import numpy as np
import optax
from experiments.corridor_saddle_solvers.model import CONFIG, build, cases, incidence, adam_game_step, tail_summary
from experiments.neural_corridor_transport.model import CONFIG as OLD, Transport, problem, metrics

HERE=Path(__file__).resolve().parent
CORE=[HERE/'model.py',HERE/'run.py',HERE/'PROTOCOL.md',
      ROOT/'experiments/neural_corridor_transport/model.py',ROOT/'experiments/ogbench_superflow/superflow.py']


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v): Path(p).write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def same(a,b): return all(np.array_equal(x,y) for x,y in zip(jax.tree_util.tree_leaves(a),jax.tree_util.tree_leaves(b)))


def preflight():
    B=incidence(); mu=problem()['mu']; L=np.linalg.norm(B,2); eta=.9/L
    assert abs(eta**2*L**2-.81)<1e-12
    rng=np.random.default_rng(119); checks={}
    for algo in ('pgda','eg','pdhg'):
        model=build(dict(kind='table',algorithm=algo)); s=model.initial(0)
        f=rng.uniform(0,2,32).astype('float32'); u=rng.uniform(0,64,32).astype('float32')
        s={**s,'f':jnp.asarray(f),'u':jnp.asarray(u),'fbar':jnp.asarray(f)}
        if algo=='pdhg':
            un=np.clip(u+eta*(mu-B@f),0,64); fn=np.maximum(f-eta*(1-B.T@un),0)
        else:
            fn=np.maximum(f-eta*(1-B.T@u),0); un=np.clip(u+eta*(mu-B@f),0,64)
            if algo=='eg': fn,un=np.maximum(f-eta*(1-B.T@un),0),np.clip(u+eta*(mu-B@fn),0,64)
        actual=model.update(s)
        error=max(float(np.max(abs(np.asarray(actual['f'])-fn))),float(np.max(abs(np.asarray(actual['u'])-un))))
        assert error<1e-5,(algo,error)
        kkt={**s,'f':jnp.ones(32),'fbar':jnp.ones(32),'u':jnp.arange(32,0,-1,dtype=jnp.float32)}
        nxt=model.update(kkt)
        assert np.array_equal(nxt['f'],kkt['f']) and np.array_equal(nxt['u'],kkt['u'])
        checks[algo]=dict(numpy_step_error=error,kkt_fixed_point=True)
    # Independently check ExtraAdam's moment clock and base-point correction.
    for beta1 in CONFIG['beta1s']:
        lr=.0003; b2=.999; eps=1e-8; tx=optax.adam(lr,b1=beta1,b2=b2,eps=eps)
        p=jnp.array([.7,-1.1]); opt=tx.init(p)
        def op(z): return jnp.array([z[1],-z[0]])
        def numpy_adam(g,m,v,count):
            m=beta1*m+(1-beta1)*g; v=b2*v+(1-b2)*g*g
            delta=-lr*(m/(1-beta1**count))/(np.sqrt(v/(1-b2**count))+eps)
            return delta,m,v
        base=np.asarray(p,dtype='float64'); g=np.array([base[1],-base[0]])
        d1,m,v=numpy_adam(g,np.zeros(2),np.zeros(2),1); pred=base+d1
        d2,_,_=numpy_adam(np.array([pred[1],-pred[0]]),m,v,2)
        actual,os=adam_game_step(p,opt,op,tx,True)
        error=float(np.max(abs(np.asarray(actual)-(base+d2))))
        assert error<2e-7 and int(os[0].count)==2
        assert np.max(abs(np.asarray(actual)-(pred+d2)))>1e-4
        checks['extraadam_b'+str(beta1)]=dict(two_moment_updates=True,from_original_point=True,error=error)
    old=Transport('neural_neural'); original=old.initial(2001)
    model=build(dict(kind='neural',algorithm='adam',beta1=.9,lr=.0003)); new=model.initial(2001)
    assert same(original['w'],new['p']['w']) and same(original['u'],new['p']['u'])
    for _ in range(3): original=old.update(original); new=model.update(new)
    delta=max(float(np.max(abs(np.asarray(a)-np.asarray(b)))) for k in ('w','u')
              for a,b in zip(jax.tree_util.tree_leaves(original[k]),jax.tree_util.tree_leaves(new['p'][k])))
    assert delta<2e-6
    checks['old_adam_short_step_error']=delta
    return dict(passed=True,L=float(L),eta=float(eta),pdhg_step_product=float(eta**2*L**2),checks=checks,
                reference_only_for_audit=True)


def run_case(model,spec,out,deadline):
    dest=out/spec['id']; dest.mkdir(); start=time.monotonic(); s=model.initial(spec['seed']); template=s
    steps=[]; ws=[]; us=[]; records=[]; tails_w=[]; tails_u=[]; tails_step=[]
    density,potential=model.outputs(s)
    records.append(dict(iteration=0,gradient_calls=0,elapsed_seconds=0.,**metrics(density,potential)))
    steps.append(0); ws.append(np.asarray(density)); us.append(np.asarray(potential))
    block_length=CONFIG['log_every']//model.calls
    for used in range(CONFIG['log_every'],CONFIG['gradient_budget']+1,CONFIG['log_every']):
        s,outputs=model.block(s,length=block_length)
        all_w,all_u=map(np.asarray,outputs)
        if not (np.isfinite(all_w).all() and np.isfinite(all_u).all()):
            (dest/'nonfinite.msgpack').write_bytes(flax.serialization.to_bytes(s))
            raise FloatingPointError('Nonfinite solver outputs in '+spec['id'])
        iteration=int(s['step']); density,potential=all_w[-1],all_u[-1]
        assert iteration*model.calls==used
        record=dict(iteration=iteration,gradient_calls=used,elapsed_seconds=time.monotonic()-start,
                    **metrics(density,potential))
        records.append(record); steps.append(iteration); ws.append(density); us.append(potential)
        if used>36000:
            tails_w.append(all_w); tails_u.append(all_u)
            tails_step.extend(range(iteration-block_length+1,iteration+1))
        if used%10000==0:
            print(json.dumps(dict(case=spec['id'],gradient_calls=used,D=record['D'],P=record['P'],
                                  absorption=record['absorption'],joint_pass=record['joint_pass'],seconds=record['elapsed_seconds'])),flush=True)
        if time.monotonic()>deadline:
            (dest/'incomplete.msgpack').write_bytes(flax.serialization.to_bytes(s))
            write(dest/'history_incomplete.json',records)
            raise TimeoutError('Frozen total runtime budget exceeded')
    tw=np.concatenate(tails_w); tu=np.concatenate(tails_u)
    assert len(tw)==4000//model.calls
    tail=tail_summary(tw,tu)
    np.savez_compressed(dest/'profiles.npz',iterations=steps,gradient_calls=np.array(steps)*model.calls,w=np.stack(ws),u=np.stack(us))
    np.savez_compressed(dest/'dense_tail.npz',iterations=tails_step,gradient_calls=np.array(tails_step)*model.calls,w=tw,u=tu)
    write(dest/'history.json',records)
    blob=flax.serialization.to_bytes(s); (dest/'checkpoint.msgpack').write_bytes(blob)
    restored=flax.serialization.from_bytes(template,blob); assert same(s,restored)
    w2,u2=map(np.asarray,model.outputs(restored)); assert np.array_equal(w2,ws[-1]) and np.array_equal(u2,us[-1])
    if spec['kind']=='neural': assert int(s['opt'][0].count)==CONFIG['gradient_budget']
    result=dict(spec=spec,final=records[-1],tail=tail,iterations=int(s['step']),gradient_calls=CONFIG['gradient_budget'],
                operator_call_interpretation='B and B.T pair, staggered for PDHG' if spec['kind']=='table' else 'joint reverse-mode gradient',
                gradient_edge_exposures=32*CONFIG['gradient_budget'],gradient_goal_entry_exposures=CONFIG['gradient_budget'],
                runtime_seconds=time.monotonic()-start,roundtrip=True,
                hashes={f:sha(dest/f) for f in ('profiles.npz','dense_tail.npz','history.json','checkpoint.msgpack')})
    write(dest/'result.json',result)
    print('FINISHED',spec['id'],'stable',tail['stable_pass'],'tail_D_max',tail['D_max'],'tail_P_range',tail['P_range'],flush=True)
    return result


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('output',type=Path); args=parser.parse_args()
    out=args.output.resolve(); out.mkdir(parents=True,exist_ok=False); start=time.monotonic()
    manifest=dict(config=CONFIG,problem_config=OLD,cases=cases(),sources={str(p.relative_to(ROOT)):sha(p) for p in CORE},
                  started_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),executable=sys.executable,
                  platform=platform.platform(),jax_devices=str(jax.devices()),jax_x64=bool(jax.config.jax_enable_x64),
                  versions={k:importlib.metadata.version(k) for k in ('jax','jaxlib','flax','optax','numpy','scipy','matplotlib')})
    write(out/'manifest.json',manifest); shutil.copyfile(HERE/'PROTOCOL.md',out/'PROTOCOL.md')
    for p in CORE:
        dest=out/'source'/p.relative_to(ROOT); dest.parent.mkdir(parents=True,exist_ok=True); shutil.copyfile(p,dest)
    np.savez_compressed(out/'input.npz',**problem()); write(out/'input_identity.json',dict(sha256=sha(out/'input.npz')))
    write(out/'preflight.json',preflight())
    results=[]; cache={}
    for spec in cases():
        key=tuple((k,v) for k,v in spec.items() if k not in ('id','seed'))
        if key not in cache: cache[key]=build(spec)
        results.append(run_case(cache[key],spec,out,start+CONFIG['wall_seconds']))
        write(out/'progress.json',results)
        for p in CORE: assert sha(p)==manifest['sources'][str(p.relative_to(ROOT))]
    write(out/'results.json',dict(completed=True,runtime_seconds=time.monotonic()-start,runs=results))
    fields=['case','kind','algorithm','beta1','lr','seed','iterations','gradient_calls','joint_pass','stable_pass',
            'D','P','C','absorption','dual_violation','repaired_dual_bound','tail_joint_fraction','tail_D_max','tail_P_range','runtime_seconds']
    with (out/'summary.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields); writer.writeheader()
        for r in results:
            base={**r['spec'],**r['final'],**r}; base['case']=r['spec']['id']; base['stable_pass']=r['tail']['stable_pass']
            base.update(tail_joint_fraction=r['tail']['joint_pass_fraction'],tail_D_max=r['tail']['D_max'],tail_P_range=r['tail']['P_range'])
            writer.writerow({k:base.get(k,'') for k in fields})
    print('ALL RUNS COMPLETE',out,flush=True)


if __name__=='__main__': main()
