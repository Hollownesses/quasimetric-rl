"""Post-training scale sensitivity under the same held-out positives and replay distribution."""
import argparse
from . import OUT
from .model import PanelReplay,Log,np
from experiments.ar_qrl.common import read,save
from experiments.ar_qrl.train import directory,restore


def summarize(y,q):
    # y uses the saved terminal scale. Solve for a multiplier on that same scale.
    lo = np.zeros(len(y))
    hi = (1+np.sqrt(.05/q.min()))/np.maximum(y.max(axis=1),1.e-12)
    for _ in range(36):
        x = (lo+hi)/2
        mass = np.sum(np.maximum(x[:,None]*y-1,0)**2*q,axis=1)
        lo,hi = np.where(mass<.05,x,lo),np.where(mass<.05,hi,x)
    ratios = (lo+hi)/2
    return dict(n=len(ratios),size=y.shape[1],zero=(y.max(axis=1)<=1).mean(),
        p10_p50_p90=np.quantile(ratios,[.1,.5,.9]),cv=ratios.std()/ratios.mean(),
        med_abs_log=np.median(abs(np.log(ratios))))


def check(log,mode):
    d = directory(log.env,0,mode,3000)
    model,meta = restore(log,0,mode,3000)
    replay = PanelReplay(log,0,mode=="ar")
    replay.recover(d/"replay.npz",meta["hashes"])
    ids,q = replay.contents(3000)
    current = meta["scale"]*replay.forward(model,ids)
    z = np.maximum(current-1,0)**2
    assert abs(q@z-.05)<1e-6
    with np.load(d/"heldout.npz") as dat:
        held = dat["local"]
    rng = np.random.default_rng(28631)
    rounds = 1024
    half = log.h["batch_size"]//2
    fresh = rng.choice(held,(rounds,512))
    cdf = np.cumsum(replay.q)
    cdf[-1] = 1.
    pick = np.searchsorted(cdf,(np.arange(half)+rng.random((rounds,half)))/half)
    rb = current[512:]
    small = np.concatenate([fresh[:,:half],rb[pick]],axis=1)
    large = np.concatenate([fresh,np.broadcast_to(rb,(rounds,512))],axis=1)
    # On this panel, compare the local derivative coefficients at equal ordinary risk.
    u = np.sqrt(z)
    g0 = u/(current@u)
    g1 = q*u/(current@(q*u))
    cos = float(g0@g1/np.linalg.norm(g0)/np.linalg.norm(g1))
    out = dict(final=meta["final"],training_risk=float(q@z),train_uniform_risk=z.mean(),
        active=int((u>0).sum()),q_ess_ratio=1/(len(q)*(q@q)),coefficient_cos=cos,
        small=summarize(small,np.full(half*2,1/(half*2))),large=summarize(large,q))
    save(d/"calibration.json",out)
    print(log.env,mode,out["small"]["p10_p50_p90"],out["large"]["p10_p50_p90"],flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("env",choices=("pointmaze","powderworld"))
    args = p.parse_args()
    log = Log(args.env)
    for key in ("ar","fixed"):
        check(log,key)
