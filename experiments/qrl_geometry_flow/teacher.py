"""Read-only diagnostics of geometry, local tail recursion, and teacher transfer."""
from .shared import *
from .decompose import inputs
from experiments.qrl_projected.models import Residual,LAM

def lower(z):
    n=z.shape[-1]
    w=np.clip(.1*n-np.arange(n),0.,1.)/(.1*n)
    order=np.argsort(z,axis=-1)
    def average(a):return np.sum(w*np.take_along_axis(a,order,axis=-1),axis=-1)
    return average(z),average

def diff(a):return np.asarray(a[:,0]-a[:,1],float)
def eval_seed(seed):
    saved=np.load(DIAG/'separate.npz')
    p,m=load(base(seed))
    x,g,ids=inputs(m)
    y=(saved['all_y'][:,1:].astype('f')-m['mu'])/m['sd']
    norm=lambda a:(a.astype('f')-m['mu'])/m['sd']
    h=load(directory(seed)/'residual.npz')[0]
    def estimate(x,g):
        d=critic(p['distance'],x,g)
        q,v=Residual().apply({'params':h},x,g)
        return [np.asarray(u,dtype=float) for u in (d,q,v)]
    dx,q,r=estimate(x,g)
    dy,_,ry=estimate(y,np.broadcast_to(g[:,:,None],y.shape))
    b=1+dy-dx[...,None]
    bg,bl=b[...,:121],b[...,121:]
    def winners(path):
        d=load(path)[0]['distance']
        embed=lambda a:np.asarray(Encoder().apply({'params':d},a)).reshape(len(ids),2,3,16)
        f=embed(x)-embed(g)
        return np.concatenate([np.zeros_like(f[...,:1]),f],axis=-1).argmax(-1)
    before=winners(base(seed))
    after=winners(directory(seed)/'wide3_checked/critic.npz')
    xy=x*m['sd']+m['mu']
    rows=np.arange(len(ids))
    info=dict(ids=ids,seed=np.full_like(ids,seed),origin=diff(dx),before=before,after=after,
        dx=diff(xy)[:,0],dy=diff(xy)[:,1],sx=saved['s'][:,0],
        D=saved['ref'][rows,1,saved['b']]-saved['ref'][rows,1,saved['good']],
        active=(before[:,0]==before[:,1]).all(1),stable=(before==after).all((1,2)),
        min_grid=diff(bg.min(2)),tail_grid=diff(lower(bg)[0]),tail_logs=diff(lower(bl)[0]))
    step,_=lower(bl)
    info['small']=dx.min(1)
    for k,lam in enumerate(LAM):
        y_r=ry[...,k]
        z=bl+lam*y_r[...,121:]
        c,avg=lower(z)
        grid,_=lower(bg+lam*y_r[...,:121])
        u=q[...,k]
        estimate_tail=u-10*np.maximum(u[...,None]-z,0.).mean(2)
        for name,a in dict(teacher=r[...,k],recursive=c-step,c=c,grid=grid,fit=r[...,k]-c,
              immediate=avg(bl),inherited=avg(lam*y_r[...,121:]),threshold=estimate_tail-c,
              valuefit=r[...,k]-estimate_tail,target=np.maximum(1.,dx+r[...,k]),gap_q=u).items():
            info[f'{name}{k}']=diff(a)
        np.testing.assert_allclose(info[f'teacher{k}'],info[f'immediate{k}']+info[f'inherited{k}']+info[f'fit{k}'],atol=1e-7)
    for name in ['wide3_checked','raw3','absolute3','pair3']:
        model=load(directory(seed)/name/'critic.npz')[0]['distance']
        info[name]=diff(np.asarray(critic(model,x,g)))
    for name in ('interventions','erase'):
        hfile=np.load(folder(seed)/(name+'.npz'))
        for k in hfile:
            if k not in ('start','counts','ids','accepted'):
                info[k]=hfile[k][-1].astype(float)
    effect=np.load(folder(seed)/'effects.npz')
    for k,key in enumerate(read(folder(seed)/'effects.json')['blocks']):
        info['effect_'+key]=effect['delta'][:,k].sum(0)
    return info

def summary(a):
    m=a['origin']
    task=a['ids']//50+1
    report={}
    interventions=['wide3_checked','raw3','absolute3','pair3','edge','edge_copy','absolute_only',
                   'pair_only','both_no_edge','abs_remote','abs_reverse','wide_erase']
    for key,use in [('all',task>0),('t3',task==3),('t4',task==4),('t3_wrong',(task==3)&(m<-.01)),
            ('t4_wrong',(task==4)&(m<-.01)),('t4_rest',(task==4)&(m>=-.01))]:
        table={'n':use.sum(),'unique_cases':len(np.unique(a['ids'][use])),'unique_dxy':np.unique(np.round(np.stack([a['dx'],a['dy']],1)[use],3),axis=0,return_counts=True),
               'seeds':[int(((a['seed']==k)&use).sum()) for k in range(3)]}
        for k,w in a.items():
            if k in ('ids','seed','after','before'):continue
            v=w[use].astype(float)
            if k in interventions:v-=m[use]
            table[k]=dict(mean=v.mean(),median=np.median(v),lo=v.min(),hi=v.max(),up=(v>.01).sum(),down=(v<-.01).sum())
        for k in ['origin','target0','target1','target2','target3']+interventions:
            v=a[k][use]
            base_err=np.abs(m[use]-a['D'][use])
            e=np.abs(v-a['D'][use])
            table[k].update(mae=e.mean(),improved=(e<base_err-.01).sum(),worse=(e>base_err+.01).sum(),neg=(v<-.01).sum(),pos=(v>.01).sum())
        report[key]=table
    return report

def main():
    by=[eval_seed(i) for i in range(3)]
    a={k:np.concatenate([d[k] for d in by]) for k in by[0]}
    with np.load(OLD/'separate_scores.npz') as prior:
        np.testing.assert_allclose(a['origin'],prior['anchor'],atol=1e-4)
        np.testing.assert_allclose(a['target3'],prior['target3'],atol=1e-4)
    np.savez_compressed(OUT/'decomposition.npz',**a)
    out=summary(a)
    write(OUT/'decomposition.json',out)
    for name,row in out['t4_wrong'].items():
        if isinstance(row,dict):print(name,*[round(float(row[k]),4) for k in ('mean','lo','hi','up','down')])
if __name__=='__main__':main()
