"""Independently re-evaluate all checkpoints and every stability-window iterate."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT))
import flax.serialization
import jax
import numpy as np
from experiments.corridor_saddle_solvers.model import CONFIG, build, cases
from experiments.neural_corridor_transport.model import problem


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def measure(density,potential):
    f=np.atleast_2d(np.asarray(density,dtype='float64'))/32
    u=np.atleast_2d(np.asarray(potential,dtype='float64'))
    B=np.zeros((33,32))
    for i in range(32): B[i,i]=1; B[i+1,i]=-1
    b=np.zeros(33); b[0]=1; b[-1]=-1
    r=(b[:,None]-B@f.T)[:-1].T
    q=(np.ones((32,1))-B.T@u.T).T
    C=np.ones(32)@f.T; D=np.clip(r,0,None).sum(axis=1); P=C+64*D
    H=np.einsum('ij,ij->i',f,q)+u@b
    bound=np.full(len(f),np.inf)
    for j in range(33): bound=np.minimum(bound,j+u[:,j])
    violation=np.maximum(-q,0).max(axis=1)
    transport=(D<=.01)&(f[:,-1]>=.99)&(f.min(axis=1)>=.99)&(C<=33.6)
    dual=(violation<=.05)&((P-H)/32<=.05)&(bound>=30.4)
    return dict(C=C,D=D,P=P,H=H,inner_gap=P-H,absorption=f[:,-1],min_flow=f.min(axis=1),
                dual_violation=violation,repaired_dual_bound=bound,transport_pass=transport,
                dual_pass=dual,joint_pass=transport&dual)


def main():
    p=argparse.ArgumentParser(); p.add_argument('output',type=Path); args=p.parse_args(); out=args.output.resolve()
    manifest=json.loads((out/'manifest.json').read_text()); assert manifest['config']==CONFIG
    assert manifest['cases']==cases()
    for rel,digest in manifest['sources'].items():
        assert sha(ROOT/rel)==digest and sha(out/'source'/rel)==digest,rel
    assert sha(out/'PROTOCOL.md')==manifest['sources']['experiments/corridor_saddle_solvers/PROTOCOL.md']
    assert sha(out/'input.npz')==json.loads((out/'input_identity.json').read_text())['sha256']
    with np.load(out/'input.npz') as inputs:
        for name,value in problem().items(): assert np.array_equal(inputs[name],value)
    result=json.loads((out/'results.json').read_text()); assert result['completed']
    assert [r['spec'] for r in result['runs']]==cases()
    cache={}; max_error=0.; tail_iterates=0; profile_count=0; verified=[]
    for r in result['runs']:
        spec=r['spec']; dest=out/spec['id']
        for name,digest in r['hashes'].items(): assert sha(dest/name)==digest
        key=tuple((k,v) for k,v in spec.items() if k not in ('id','seed'))
        if key not in cache: cache[key]=build(spec)
        model=cache[key]; template=model.initial(spec['seed'])
        s=flax.serialization.from_bytes(template,(dest/'checkpoint.msgpack').read_bytes())
        assert int(s['step'])*model.calls==40000
        if spec['kind']=='neural': assert int(s['opt'][0].count)==40000
        assert all(np.isfinite(np.asarray(x)).all() for x in jax.tree_util.tree_leaves(s))
        w,u=map(np.asarray,model.outputs(s))
        history=json.loads((dest/'history.json').read_text())
        with np.load(dest/'profiles.npz') as z:
            assert np.array_equal(z['w'][-1],w) and np.array_equal(z['u'][-1],u)
            assert np.array_equal(z['gradient_calls'],np.arange(0,40001,200))
            assert np.array_equal(z['iterations']*model.calls,z['gradient_calls'])
            m=measure(z['w'],z['u'])
            for key,values in m.items():
                saved=np.array([h[key] for h in history])
                if values.dtype==bool: assert np.array_equal(values,saved)
                else:
                    error=float(np.max(abs(values-saved))); max_error=max(max_error,error)
                    assert error<1e-7,(spec['id'],key,error)
            assert np.all(z['w']>=0) and np.all(z['u']>=0) and np.all(z['u']<=64)
            assert np.all(z['u'][:,-1]==0)
            profile_count+=len(z['w'])
        assert r['final']==history[-1]
        with np.load(dest/'dense_tail.npz') as z:
            assert np.array_equal(z['gradient_calls'],np.arange(36000+model.calls,40001,model.calls))
            assert np.array_equal(z['iterations']*model.calls,z['gradient_calls'])
            assert np.array_equal(z['w'][-1],w) and np.array_equal(z['u'][-1],u)
            m=measure(z['w'],z['u']); tail_iterates+=len(z['w'])
            # Every dense state, including those absent from the plotted checkpoints.
            assert np.isfinite(z['w']).all() and np.isfinite(z['u']).all()
            assert np.all(z['w']>=0) and np.all(z['u']>=0) and np.all(z['u']<=64)
            assert np.all(z['u'][:,-1]==0)
            counts=int(m['joint_pass'].sum()); prange=float(np.max(m['P'])-np.min(m['P']))
            stable=bool(counts==len(z['w']) and prange<=.32)
            assert r['tail']['stable_pass']==stable
            assert r['tail']['joint_pass_count']==counts
            assert abs(r['tail']['P_range']-prange)<1e-7
            assert abs(r['tail']['D_max']-np.max(m['D']))<1e-7
            assert abs(r['tail']['P_min']-np.min(m['P']))<1e-7
            assert abs(r['tail']['P_max']-np.max(m['P']))<1e-7
            assert abs(r['tail']['absorption_min']-np.min(m['absorption']))<1e-7
            assert r['tail']['iterates']==len(z['w'])
            tail_equal=bool(np.all(z['w']==z['w'][-1]) and np.all(z['u']==z['u'][-1]))
        # Last-iterate output displacement after one READ-ONLY solver evaluation.
        # This does not continue training or overwrite any run state/checkpoint.
        diagnostic=model.update(s); wnext,unext=map(np.asarray,model.outputs(diagnostic))
        displacement=max(float(np.max(abs(wnext/32-w/32))),float(np.max(abs(unext-u))))
        verified.append(dict(case=spec['id'],stable_pass=stable,tail_iterates=r['tail']['iterates'],
                             joint_pass_count=counts,tail_P_range=prange,
                             dense_tail_outputs_identical=tail_equal,
                             readonly_one_update_output_displacement=displacement,
                             f_error_to_reference_max=float(np.max(abs(w/32-1))),
                             u_error_to_reference_max=float(np.max(abs(u-np.arange(32,-1,-1))))))
    audit=dict(passed=True,checkpoint_count=len(verified),profile_count=profile_count,
               dense_tail_iterates_verified=tail_iterates,max_independent_metric_error=max_error,
               additional_training_updates=0,readonly_solver_evaluations=len(verified),
               audit_source_sha256=sha(Path(__file__)),cases=verified)
    (out/'audit.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in audit.items() if k!='cases'},indent=2))


if __name__=='__main__': main()
