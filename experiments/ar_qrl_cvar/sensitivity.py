"""Paired single-update counterfactual. Both sides use full local derivatives.
The optimizer is never saved back. Matched risk is frozen before differentiation.
"""
from . import OUT
from .risk import tail_weights,np
from .evaluate import load_model,Log,read,save,hashlib,jax
from experiments.ar_qrl.train import distances
from experiments.ar_qrl.common import profile
from experiments.ar_qrl.panel import panel_update
import argparse


def flat(tree):
    return np.concatenate([np.asarray(x,dtype=float).ravel()
        for x in jax.tree_util.tree_leaves(tree["modules_value"])])


def compare(x,y):
    # y relative to the matched uniform baseline x.
    xx=x@x
    yy=y@y
    assert min(xx,yy)>0
    cosine=(x@y)/np.sqrt(xx*yy)
    return dict(cosine=cosine,angle_deg=np.degrees(np.arccos(np.clip(cosine,-1.,1.))),
                relative_change=np.linalg.norm(y-x)/np.sqrt(xx),norm_ratio=np.sqrt(yy/xx))


def measure(log,mode,steps):
    agent,meta,folder=load_model(log,mode,steps,0)
    np.random.seed(0)
    stream=hashlib.sha256()
    for _ in range(steps):
        raw=log.draw(stream)
    assert stream.hexdigest()==meta["batches"]
    with np.load(folder/"replay.npz") as r:
        ids=np.r_[r["last"][[-1,-2]].ravel(),r["pool"]]
        replay_q=r["q"]
    assert np.array_equal(raw["observations"],ids[:256])
    s,t=log.obs[ids],log.obs[ids+1]
    h=np.asarray(distances(agent,s,t),dtype=float)
    p=np.full(len(ids),1./len(ids))
    q=tail_weights(h) if mode=="cvar" else np.r_[np.full(512,1./1024),replay_q/2]
    use=q>0
    a,_=profile(h[use],q[use],.05)
    u=np.maximum(a*h-1.,0.)
    risk=p@(u*u)
    np.testing.assert_allclose(a,meta["scale"],rtol=1.e-6)
    np.testing.assert_allclose(profile(h,p,risk)[0],a,rtol=1.e-8)
    np.testing.assert_allclose(q@(u*u),.05,atol=1.e-7)
    before=flat(agent.network.params)
    moment=flat(agent.network.opt_state[0].mu)
    def branch(w):
        batch=log.gather(raw)
        force=w*u/(w@u)
        batch.update(local_s=s,local_next=t,panel_a=np.float32(a),
                    panel_denom=np.float32(force@h),panel_weight=force.astype("f"))
        nxt,_=panel_update(agent,batch)
        step=flat(nxt.network.params)-before
        grad=(flat(nxt.network.opt_state[0].mu)-.9*moment)/.1
        return force,grad,step
    x,y=branch(p),branch(q)
    out=dict(model=meta["final"],mode=mode,steps=steps,scale=a,matched_r2=risk,
        pool_sha=hashlib.sha256(ids.astype("<i4").tobytes()).hexdigest(),
        fresh=np.mean(u[:512]**2),replay=np.mean(u[512:]**2),positive=int((u>0).sum()),
        force_tv=np.abs(x[0]-y[0]).sum()/2,force=compare(x[0],y[0]),
        grad=compare(x[1],y[1]),adam=compare(x[2],y[2]))
    save(OUT/"evaluation/seed0"/f"s{steps:05d}"/mode/"sensitivity.json",out)
    print(out,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--steps",type=int,choices=(3000,10000),required=True)
    ap.add_argument("modes",nargs="+",choices=("ar","cvar"))
    args=ap.parse_args()
    log=Log("pointmaze")
    for mode in args.modes:
        measure(log,mode,args.steps)
