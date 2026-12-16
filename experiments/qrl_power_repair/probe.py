"""Mechanism audits. Evaluation probes are never used to train any agent."""
import argparse
import hashlib

from .assess import (OUT,restore,save,read,np,jax,jnp, references, ACTIONS, BANK, cases)
from experiments.feasible_readout_audit.decisions import STARTS


def matrix(t):
    return np.concatenate([np.asarray(a).ravel() for a in jax.tree_util.tree_leaves(t)])


def opt_audit(agent):
    nu = matrix(agent.network.opt_state[0].nu['modules_value'])
    return dict(total=len(nu),inf=int(np.isinf(nu).sum()),nan=int(np.isnan(nu).sum()),
                zero=int((nu==0).sum()),q50_finite=float(np.median(nu[np.isfinite(nu)])))


@jax.jit
def candidate_scores(agent,s,g,a,y):
    value = agent.network.select('value')
    _,x,z = value(s,g,info=True)
    x_pred = x + agent.network.select('dynamics')(jnp.concatenate([x,a],axis=-1))
    return value(y,g),value(x_pred,z,is_phi=True)


@jax.jit
def raw_actions(agent,s,g):
    return agent.network.select('actor')(s,g).mode()


def probe(name,step):
    agent,meta,log = restore(name,step)
    dest=OUT/name/f's{step:05d}'
    audit_agent(agent,meta,log,dest,name,step)


def audit_agent(agent,meta,log,dest,name,step):
    """Same read-only diagnostics for new checkpoints and archived official agents."""
    dest.mkdir(parents=True,exist_ok=True)
    nu=opt_audit(agent)
    with np.load(STARTS) as bank:
        s,g,a,y = [bank[k].astype('f') for k in ('source','goals','actions','successors')]
        a,y=a[:,:121],y[:,:121]
        np.testing.assert_allclose(a[0],ACTIONS,atol=1e-6)
    _,_,ref,i,j,sign,mask=references()
    # All three choices are scored with the same reference. Discretize actor only in this audit.
    raw=np.asarray(raw_actions(agent,s,g))
    chosen=np.square(np.clip(raw,-1,1)[:,None]-a).sum(-1).argmin(1)
    def score_choice(action):
        loss=ref[np.arange(len(s)),action]-ref.min(1)
        return dict(hit=(loss==0).mean(),excess=loss.mean(),by_task=loss.reshape(5,50).mean(1))
    def score_table(scores):
        delta=(scores[:,i]-scores[:,j])*sign
        stats=score_choice(scores.argmin(1))
        stats['spread']=np.ptp(scores,axis=1).mean()
        for k,b in mask.items():
            stats[k]=dict(reverse=(delta[b]<-1e-4).mean(),tie=(abs(delta[b])<=1e-4).mean())
        return stats
    data = [np.repeat(x,121,axis=0) for x in (s,g)]+[x.reshape(-1,2) for x in (a,y)]
    values = [candidate_scores(agent, *(x[k:k+500] for x in data)) for k in range(0,len(data[0]),500)]
    real,latent=[np.concatenate(v).reshape(250,121) for v in zip(*values)]
    actor=score_choice(chosen)
    actor.update(sat=(abs(raw)>=1).mean(),max_abs=abs(raw).max(),mean_abs=abs(raw).mean(),
        latent_worse_than_no_action=(latent[np.arange(250),chosen]>latent[:,60]+1e-4).mean(),
        real_worse_than_no_action=(real[np.arange(250),chosen]>real[:,60]+1e-4).mean())
    # Are predicted action differences correct, ignoring offsets shared by the candidates?
    cx,cz=[x-x.mean(1,keepdims=True) for x in (real,latent)]
    cos=np.sum(cx*cz,axis=1)/np.maximum(1e-12,np.linalg.norm(cx,axis=1)*np.linalg.norm(cz,axis=1))
    alignment=dict(cos=cos.mean(),per_task=cos.reshape(5,50).mean(1),negative=(cos<0).mean(),
                   centered_relative_error=np.linalg.norm(cx-cz)/np.linalg.norm(cx))
    # A reproducible independent sample from the log for edge and absolute-distance statistics.
    ids=np.random.default_rng(7531).choice(log.ids,16384,replace=False)
    goals=np.random.default_rng(7532).choice(log.ids,len(ids),replace=False)
    pixels=[]
    def dist(state,target):
        return agent.network.select('value')(state,target)
    distances=jax.jit(dist)
    for ii,jj in zip(np.split(ids,32),np.split(goals,32)):
        pixels.append((distances(log.obs[ii],log.obs[ii+1]),distances(log.obs[ii],log.obs[jj])))
    e,du=[np.concatenate(v).astype(float) for v in zip(*pixels)]
    local=dict(mean_D=du.mean(),edge=e.mean(),p99=np.percentile(e,99),max_e=e.max(),
               above1=(e>1).mean(),risk=np.maximum(e-1,0).dot(np.maximum(e-1,0))/len(e))
    for p in [8,32]:
        prices=e**(p-1)
        local[f'ess{p}']=prices.sum()**2/(prices@prices+1e-50)
        local[f'largest_share{p}']=prices.max()/max(1.e-50,prices.sum())
    result=dict(name=name,step=step,model=meta['final'],adam=nu,log=local,
                real=score_table(real),latent=score_table(latent),actor=actor,alignment=alignment)
    if (dest/'candidate_values.npz').is_file():
        with np.load(dest/'candidate_values.npz') as z:
            np.testing.assert_allclose(real,z['values'],atol=2.e-4,rtol=2.e-5)
    save(dest/'audit.json',result)
    np.savez_compressed(dest/'actions.npz',real=real,latent=latent,raw=raw,chosen=chosen,cos=cos)
    print(name,step,'nu',nu,'mean_D',round(float(du.mean()),3),'hits',
          *(round(float(result[k]['hit']),3) for k in ('real','latent','actor')),
          'cos',round(float(alignment['cos']),3),'sat',round(float(actor['sat']),3),flush=True)


def initial():
    from .train import Log
    log=Log('pointmaze')
    np.random.seed(0)
    agent=log.initial('qrl',0)
    h=hashlib.sha256()
    batches=[log.gather(log.draw(h)) for _ in range(128)]
    s=np.array([b['observations'] for b in batches])
    y=np.array([b['next_observations'] for b in batches])
    f=jax.jit(lambda x,z:agent.network.select('value')(x,z))
    e=np.array([f(a,b) for a,b in zip(s,y)],dtype=float)
    true=np.linalg.norm(s-y,axis=-1)
    radius=np.linalg.norm(s,axis=-1)
    top=e>np.quantile(e,.999)
    r=dict(first=dict(edge=e[0].max(),s=s[0,e[0].argmax()],y=y[0,e[0].argmax()],
           price32=e[0].max()**31,price8=e[0].max()**7),n=e.size,
           median_radius=np.median(radius),top_median_radius=np.median(radius[top]),
           median_delta=np.median(true),top_median_delta=np.median(true[top]),
           top_radius_under_one=(radius[top]<1).mean(),top_cut=e[top].min(),
           med_max_edge=np.median(e.max(1)))
    for name,prices in [('p8',e**7),('p32',e**31),('cap32',np.minimum(256,e**31))]:
        r[name]=dict(mean_top_share=np.mean(prices.max(1)/prices.sum(1)),
            batch_max_price=np.percentile(prices.max(1),[5,50,95,100]))
    save(OUT/'initial.json',r)
    print('initial',r,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('pairs',nargs='+')
    for pair in p.parse_args().pairs:
        if pair=='initial':
            initial()
        else:
            k,t=pair.split('/')
            probe(k,int(t))
