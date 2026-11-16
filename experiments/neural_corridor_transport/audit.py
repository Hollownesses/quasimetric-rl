"""Read-only verification of checkpoints, full graph balances, and diagnostics."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import flax.serialization
import jax
import numpy as np
from experiments.neural_corridor_transport.model import CONFIG, Transport, problem


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def independently_measure(density, potential):
    n=CONFIG['length']; rho=CONFIG['rho']
    incidence=np.zeros((n+1,n))
    for edge in range(n):
        incidence[edge,edge]=1
        incidence[edge+1,edge]=-1
    flow=np.asarray(density,dtype='float64')/n
    potential=np.asarray(potential,dtype='float64')
    b=np.zeros(n+1); b[0]=1; b[-1]=-1
    residual=(b-incidence@flow)[:-1]
    positive=np.clip(residual,0,None)
    edge_coefficient=np.ones(n)-incidence.T@potential
    cost=np.ones(n)@flow
    H=float(flow@edge_coefficient+b@potential)
    D=float(positive.sum()); P=float(cost+rho*D)
    # All upper bounds on u(0) obtained by following the path to each node.
    repaired_bound=float(np.min(np.arange(n+1)+potential))
    violation=float(np.maximum(-edge_coefficient,0).max())
    transport=bool(D<=.01 and flow[-1]>=.99 and flow.min()>=.99 and cost<=33.6)
    dual=bool(violation<=.05 and (P-H)/n<=.05 and repaired_bound>=30.4)
    return dict(C=float(cost),D=D,absorption=float(flow[-1]),min_flow=float(flow.min()),
                source_deficit=float(positive[0]),internal_deficit=float(positive[1:].sum()),
                H=H,P=P,inner_gap=P-H,penalty_excess=P-n,
                dual_violation=violation,repaired_dual_bound=repaired_bound,
                proper=bool(np.all(flow>0)),transport_pass=transport,dual_pass=dual,
                joint_pass=transport and dual),flow,residual,edge_coefficient


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('output',type=Path); args=parser.parse_args()
    out=args.output.resolve()
    manifest=json.loads((out/'manifest.json').read_text())
    assert manifest['config']==CONFIG
    for rel,digest in manifest['sources'].items():
        assert sha(ROOT/rel)==digest
        assert sha(out/'source'/rel)==digest
    assert sha(out/'PROTOCOL.md')==manifest['sources']['experiments/neural_corridor_transport/PROTOCOL.md']
    identity=json.loads((out/'input_identity.json').read_text())
    assert sha(out/'input.npz')==identity['sha256']
    with np.load(out/'input.npz') as inputs:
        for key,val in problem().items(): assert np.array_equal(inputs[key],val)
        assert len(inputs['src'])==32 and inputs['mu'].sum()==1
    result=json.loads((out/'results.json').read_text()); assert result['completed']
    main_runs=[r for r in result['runs'] if r['arm']=='neural_neural']
    assert [r['seed'] for r in main_runs]==CONFIG['seeds']
    failed=[r['seed'] for r in main_runs if not r['final']['joint_pass']]
    decision=json.loads((out/'control_decision.json').read_text())
    assert decision['triggered']==bool(failed) and decision==result['control_decision']
    assert len(result['runs'])==3+3*bool(failed)
    if failed:
        assert decision['selected_seed']==min(failed)
        assert [(r['arm'],r['seed']) for r in result['runs'][3:]]==[(a,min(failed)) for a in ('neural_table','table_neural','table_table')]
    verified=[]; all_rows=[]; max_error=0.; profile_count=0
    for r in result['runs']:
        arm,seed=r['arm'],r['seed']; dest=out/f'{arm}_seed{seed}'
        for filename,key in [('checkpoint.msgpack','checkpoint_sha256'),('profiles.npz','profiles_sha256'),('history.jsonl','history_sha256')]:
            assert sha(dest/filename)==r[key]
        model=Transport(arm); initial=model.initial(seed)
        state=flax.serialization.from_bytes(initial,(dest/'checkpoint.msgpack').read_bytes())
        assert int(state['step'])==20000
        assert int(state['w_opt'][0].count)==20000 and int(state['u_opt'][0].count)==20000
        assert all(np.isfinite(np.asarray(x)).all() for x in jax.tree_util.tree_leaves(state))
        density,potential=map(np.asarray,model.outputs(state))
        if model.w_kind=='table': assert np.all(np.asarray(state['w'])>=0)
        if model.u_kind=='table': assert np.all((np.asarray(state['u'])>=0)&(np.asarray(state['u'])<=1))
        history=[json.loads(line) for line in (dest/'history.jsonl').read_text().splitlines()]
        with np.load(dest/'profiles.npz') as z:
            assert np.array_equal(z['w'][-1],density) and np.array_equal(z['u'][-1],potential)
            assert np.array_equal(z['steps'],[h['step'] for h in history])
            assert np.array_equal(z['steps'],sorted({0,512,*range(100,20001,100)}))
            for idx,h in enumerate(history):
                recomputed,_,_,_=independently_measure(z['w'][idx],z['u'][idx])
                for key,value in recomputed.items():
                    if isinstance(value,bool): assert h[key]==value
                    else:
                        error=abs(h[key]-value); max_error=max(max_error,error)
                        assert error<1e-7,(arm,seed,key,error)
                assert np.all(z['w'][idx]>=0) and np.all(z['u'][idx]>=0)
                assert np.all(z['u'][idx]<=64+1e-6) and z['u'][idx,-1]==0
                profile_count+=1
        assert r['final']==history[-1]
        m,flow,residual,q=independently_measure(density,potential)
        assert r['edge_reads']==640000 and r['goal_entry_reads']==20000 and r['source_reads']==20000
        direct_loss=float(model.loss(state['w'],state['u']))
        assert abs(direct_loss-m['H'])<1e-3
        gradients=jax.grad(model.loss,argnums=(0,1))(state['w'],state['u'])
        norms=[float(np.sqrt(sum(float(np.sum(np.asarray(a,dtype='float64')**2)) for a in jax.tree_util.tree_leaves(g)))) for g in gradients]
        # These are derivatives w.r.t. independent raw OUTPUTS, not shared parameters.
        w_raw_derivative=(-np.expm1(-np.asarray(density,dtype='float64')))*q/32
        u_raw_derivative=residual*np.asarray(potential[:-1],dtype='float64')*(1-np.asarray(potential[:-1],dtype='float64')/64)
        diagnostics=dict(w_parameter_gradient_l2=norms[0],u_parameter_gradient_l2=norms[1],
                         terminal_flow_coefficient=float(q[-1]),
                         negative_flow_coefficient_edges=int(np.sum(q<0)),
                         neural_w_raw_derivative_max=float(np.max(abs(w_raw_derivative))) if model.w_kind=='neural' else None,
                         neural_u_raw_derivative_max=float(np.max(abs(u_raw_derivative))) if model.u_kind=='neural' else None,
                         trained_w_parameter_change_l2=float(np.sqrt(sum(float(np.sum((np.asarray(a,dtype='float64')-np.asarray(b,dtype='float64'))**2)) for a,b in zip(jax.tree_util.tree_leaves(state['w']),jax.tree_util.tree_leaves(initial['w']))))),
                         trained_u_parameter_change_l2=float(np.sqrt(sum(float(np.sum((np.asarray(a,dtype='float64')-np.asarray(b,dtype='float64'))**2)) for a,b in zip(jax.tree_util.tree_leaves(state['u']),jax.tree_util.tree_leaves(initial['u']))))))
        if model.w_kind=='neural':
            # Construct a constant feasible flow only AFTER training, never install it.
            wparam=jax.tree_util.tree_map(lambda x:x,initial['w'])
            wparam={**wparam,'Dense_2':{**wparam['Dense_2'],'bias':np.array([math.log(math.expm1(32.))],dtype='float32')}}
            represented,_=model.values(wparam,initial['u'])
            error=float(np.max(abs(np.asarray(represented)-32)))
            assert error<1e-5
            diagnostics['constant_optimal_flow_representation_error']=error
        for i in range(32):
            all_rows.append(dict(arm=arm,seed=seed,edge=i,flow=float(flow[i]),density=float(density[i]),
                                 u_source=float(potential[i]),u_next=float(potential[i+1]),
                                 deficit=float(max(residual[i],0)),flow_gradient_coefficient=float(q[i])))
        tail=[h for h in history if h['step']>=18000]
        assert len(tail)==21
        assert r['tail']['D_min']==min(h['D'] for h in tail)
        assert r['tail']['D_max']==max(h['D'] for h in tail)
        verified.append(dict(arm=arm,seed=seed,metrics=m,diagnostics=diagnostics,
                             at_512=next(h for h in history if h['step']==512),
                             recorded_transport_pass_steps=[h['step'] for h in history if h['transport_pass']],
                             recorded_joint_pass_steps=[h['step'] for h in history if h['joint_pass']],
                             max_recorded_density=max(h['w_max'] for h in history)))
    with (out/'edge_audit.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(all_rows[0])); writer.writeheader(); writer.writerows(all_rows)
    audit=dict(passed=True,independent_incidence_recomputation=True,max_metric_error=max_error,
               profiles_verified=profile_count,edges_verified=profile_count*32,
               checkpoint_count=len(verified),source_hashes_verified=True,
               additional_training_updates=0,diagnostics_are_posthoc=True,
               audit_source_sha256=sha(Path(__file__)),runs=verified)
    (out/'audit.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in audit.items() if k!='runs'},indent=2))


if __name__=='__main__': main()
