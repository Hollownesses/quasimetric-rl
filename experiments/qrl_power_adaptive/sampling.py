"""Finite, unweighted offline log. Same objective, two unbiased edge-gradient samplers."""
import argparse
from dataclasses import asdict
import time
import numpy as np
import torch
from .controller import Controller,price_energy
from .train import OUT,Lift,update,stability,shared,uv_rate,UV,case,save,digest


def mixture(z,m,k):
    """One score per log row. Return proposal and IS correction to uniform replay."""
    h=price_energy(np.asarray(z,float),m,k)[0]
    if h.mean()<=1.e-12:
        return np.full_like(h,1./len(h)),np.ones_like(h)
    a=.5+.5*h/h.mean()
    return a/len(a),1./a


def trial(seed,mode):
    folder=OUT/'sampling'/mode/str(seed)
    if (folder/'end.json').exists():
        return
    folder.mkdir(exist_ok=True,parents=True)
    d,_,_=case('rare')
    n=600000
    # Generate ordinary unweighted data. IDs below are just for lossless compression
    # of repeated rows and *post hoc* reporting, never a control input.
    ids=np.repeat(np.arange(d.e),np.rint(n*d.p_log).astype(int))
    assert len(ids)==n
    np.random.default_rng(531).shuffle(ids)
    rng=np.random.default_rng(2026+seed)
    qrng=np.random.default_rng(842+seed)
    torch.manual_seed(seed)
    model=shared.make_model()
    if seed==0:
        model.load_state_dict(torch.load(UV/'initial.pt',map_location='cpu',weights_only=True))
    model[0]=Lift(model[0],d)
    init=shared.state_hash(model.state_dict())
    opt=torch.optim.Adam(model.parameters(),lr=.001,foreach=False)
    ctl=Controller(local=True,coupled=True)
    obs=torch.tensor(d.observations,dtype=torch.float32)
    src,dst=torch.tensor(d.src),torch.tensor(d.dst)
    costs=torch.tensor(d.costs,dtype=torch.float32)
    series,log_hits,scale,second=[],[],[],[]
    # Exact compression for the two extra controls. This groups identical rows
    # only to avoid repeating network arithmetic on this synthetic log.
    freq=np.bincount(ids)/n
    ema=np.zeros_like(freq)
    start=time.monotonic()
    for i in range(10000):
        opt.param_groups[0]['lr']=uv_rate(i)
        if mode=='price' and i%ctl.horizon==0:
            # Extra evaluation-only pass over the log once per window. Identical
            # observation pairs evaluated once, then broadcast scores to log rows.
            with torch.no_grad():
                m=shared.distance_matrix(model(obs))
                z=(m[src,dst]/costs).numpy()
            prob,corr=mixture(z[ids],ctl.m,ctl.k)
            cdf=np.cumsum(prob)
            cdf[-1]=1.
            assert abs(corr@prob-1.)<1.e-9 and corr.max()<=2.
        if mode in ('fresh','rms') and (mode=='fresh' or i%ctl.horizon==0):
            with torch.no_grad():
                m=shared.distance_matrix(model(obs))
                z=(m[src,dst]/costs).numpy().astype(float)
            scores=price_energy(z,ctl.m,ctl.k)[0]
            if mode=='rms':
                beta=opt.param_groups[0]['betas'][1]**ctl.horizon
                ema=beta*ema+(1.-beta)*scores**2
                scores=np.sqrt(ema)
            total=freq@scores
            a=.5+.5*scores/total if total>1.e-12 else np.ones_like(freq)
            cdf=np.cumsum(a*freq)
            cdf[-1]=1.
            corr=1/a
            np.testing.assert_allclose(corr*(a*freq),freq,atol=1e-12)
        u=rng.random(256)
        if mode=='price':
            rows=np.searchsorted(cdf,u)
            iw=corr[rows]
            batch=ids[rows]
        elif mode in ('fresh','rms'):
            batch=np.searchsorted(cdf,u)
            iw=corr[batch]
        else:
            rows=(n*u).astype(int)
            iw=np.ones(256)
            batch=ids[rows]
        qs=qrng.integers(0,5,256)
        subset,index=np.unique(batch,return_inverse=True)
        nu=torch.tensor(np.bincount(index,weights=iw)/256,dtype=torch.float32)
        q=torch.tensor(np.bincount(qs,minlength=5)/256,dtype=torch.float32)
        def field():
            a=shared.distance_matrix(model(obs))
            return a[src[subset],dst[subset]],a[:5,5]
        # Loss uses *unnormalized* importance correction. The controller's inputs
        # normalize those weights locally to report a probability-weighted proxy.
        update(ctl,field,opt,costs[subset],nu,q)
        hits=(batch==2)
        log_hits.append(int(hits.sum()))
        scale.append(iw[hits].sum()/256)
        second.append((iw@iw)/256)
        if (i+1)%100==0:
            with torch.no_grad():
                a=shared.distance_matrix(model(obs)).numpy()
                series.append(np.r_[a[d.src,d.dst],a[:,5]])
    stability(model,opt)
    torch.save(dict(net=model.state_dict(),opt=opt.state_dict(),ctl=asdict(ctl)),folder/'model.pt')
    np.savez_compressed(folder/'trace.npz',series=series,hits=log_hits,mass=scale,second=second)
    save(folder/'controller.json',ctl.history)
    x=series[-1]
    info=dict(seed=seed,mode=mode,initial=init,sha256=digest(folder/'model.pt'),
              steps=ctl.steps,batch=256,rare_batches=int(np.count_nonzero(log_hits)),
              rare_draws=sum(log_hits),mass=np.mean(scale),second=np.mean(second),
              p=ctl.history[-1]['p'],K=ctl.history[-1]['K'],gap=x[-3]-x[-5],rare_edge=x[2],
              seconds=time.monotonic()-start)
    save(folder/'end.json',info)
    print(mode,seed,'batches',info['rare_batches'],'p/K',round(info['p']),int(info['K']),
          'gap',round(float(info['gap']),3))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('mode',choices=('iid','price','fresh','rms'))
    a=cli.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    for seed in range(5):
        trial(seed,a.mode)
