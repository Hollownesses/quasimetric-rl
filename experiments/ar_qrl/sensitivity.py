"""Frozen 3k endpoints only. Calibration noise and q vs equal-risk local gradients."""
from .train import restore, Log, directory, jax
from .agent import local_values, jnp
from .common import read, save, profile, np
import argparse


def grad_probe(agent,log,ids,coeff):
    """VJP of local pulls at a common scale so a change of budget is controlled for."""
    net = agent.network.select("value")
    params = agent.network.params
    def flat(p):
        return jnp.concatenate([v.ravel() for v in jax.tree_util.tree_leaves(p["modules_value"])])
    @jax.jit
    def measure(p,x,y,w):
        _,pull = jax.vjp(lambda par:net(x,y,params=par),p)
        return jnp.stack([flat(pull(w[:,i])[0]) for i in (0,1)])
    total = 0.
    b = log.h["batch_size"]
    for k in range(0,len(ids),b):
        t = ids[k:k+b]
        total = total+measure(params,log.obs[t],log.obs[t+1],coeff[k:k+b].astype("f"))
    adam = agent.network.opt_state[0]
    second = np.asarray(flat(adam.nu),float)/(1-.999**int(adam.count))
    a,h = np.asarray(total,dtype=float)
    def compare(a,h):
        factor = (a@h)/(a@a)
        return dict(cosine=float((a@h)/np.linalg.norm(a)/np.linalg.norm(h)),
                    residual=float(np.linalg.norm(h-factor*a)/np.linalg.norm(h)))
    # A diagonal metric from frozen second moments, not a simulated Adam update.
    pre = 1/np.sqrt(np.sqrt(second)+1e-8)
    return dict(raw=compare(a,h),adam_metric=compare(a*pre,h*pre))


def sampling(pool,q,held,batch):
    rng = np.random.default_rng(431815)
    n = 1024
    b = batch//2
    i = (np.arange(b)[None,:]+rng.random((n,b)))/b
    ix = np.searchsorted(np.cumsum(q),i)
    y = np.concatenate([rng.choice(held,(n,b)),pool[ix]],axis=1)
    def roots(mat):
        lo = np.zeros(len(mat))
        hi = (1+np.sqrt(.05*mat.shape[1]))/np.maximum(mat.max(1),1e-12)
        for _ in range(35):
            mid = (hi+lo)*.5
            ge = (np.maximum(mid[:,None]*mat-1,0)**2).mean(1) >= .05
            hi = np.where(ge,mid,hi)
            lo = np.where(ge,lo,mid)
        ratios = (lo+hi)*.5
        assert np.isfinite(ratios).all()
        return ratios
    ratios = roots(y)
    risks = (np.maximum(y-1,0)**2).mean(1)
    by_size = {}
    for width in (1,4,16,32):
        mat = y.reshape(n//width,batch*width)
        alpha = roots(mat)
        by_size[width] = dict(count=len(alpha),rows=mat.shape[1],
            no_violation=(mat.max(1)<=1).mean(),ratios=np.quantile(alpha,[.1,.5,.9]),
            scale_cv=alpha.std()/alpha.mean())
    def summary(x):
        return dict(count=len(x),median=float(np.median(x)) if len(x) else None)
    return dict(n=n,scale_ratio_p10_p50_p90=np.quantile(ratios,[.1,.5,.9]),
                scale_ratio_cv=ratios.std()/ratios.mean(),mixed_risk_mean=risks.mean(),
                by_size=by_size,no_violation=summary(ratios[risks==0]),
                any_violation=summary(ratios[risks>0]),
                mixed_risk_p10_p50_p90=np.quantile(risks,[.1,.5,.9]))


def run(log,mode):
    dest = directory(log.env,0,mode,3000)
    agent,meta = restore(log,0,mode,3000)
    with np.load(dest/"replay.npz") as r:
        pool,q = r["pool"],r["q"]
        fresh = r["last"][-16:].ravel()
    with np.load(dest/"heldout.npz") as h:
        held = h["local"]
    ids = np.r_[fresh,pool]
    raw = local_values(log,agent,ids)
    unif = np.full(len(ids),1/len(ids))
    mix = np.r_[np.full(len(fresh),.5/len(fresh)),.5*q]
    a,u = profile(raw,mix,.05)
    np.testing.assert_allclose(a,meta["scale"],rtol=1.e-6)
    coefficients = np.stack([u*unif,u*mix],axis=1)
    coefficients /= raw@coefficients
    probe = dict(model=meta["final"],sampling=sampling(a*raw[len(fresh):],q,held,log.h["batch_size"]),
                 matched_r2=unif@(u**2),active=(u>0).mean(),
                 replay_mass_max=q.max(),panel_ess=1/(len(q)*(q@q)))
    if mode=="ar":
        probe.update(gradient=grad_probe(agent,log,ids,coefficients))
    save(dest/"sensitivity.json",probe)
    print(log.env,mode,probe,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("env",choices=("powderworld","pointmaze"))
    p.add_argument("mode",choices=("fixed","ar"))
    args = p.parse_args()
    run(Log(args.env),args.mode)

