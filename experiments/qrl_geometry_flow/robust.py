"""Accuracy conditional on the same held-out state and paired resampling of rollout changes."""
from .shared import *
from .score import root
from experiments.feasible_readout_audit.decisions import references
from .decompose import inputs
from experiments.qrl_projected.models import Residual

def comparisons():
    y,g,D,i,j,sign,masks=references()
    ans={}
    selected=np.arange(250)%50>=10
    result=[]
    for seed in range(3):
        p,m=load(base(seed))
        h,_=load(directory(seed)/'residual.npz')
        z=lambda v:(v.astype('f')-m['mu'])/m['sd']
        x=z(y)
        goal=np.broadcast_to(z(g)[:,None],x.shape)
        d=np.asarray(critic(p['distance'],x,goal))
        r=np.asarray(correction(h,x,goal))
        pg=load(directory(seed)/'wide3_checked/critic.npz')[0]['distance']
        values={'anchor':d,'teacher16':np.maximum(1,d+r[...,2]),'teacher32':np.maximum(1,d+r[...,3]),
                'student':np.asarray(critic(pg,x,goal))}
        out={}
        for name,v in values.items():
            error=abs((v[:,i]-v[:,j])-(D[:,i]-D[:,j]))
            signed=(v[:,i]-v[:,j])*sign
            out[name]=dict(mae=error,reverse=signed< -1.e-4)
        result.append(out)
    for t in [0,1,2,3,4,5]:
        sel=selected if not t else selected&(np.arange(250)//50+1==t)
        mask=masks['all']&sel[:,None]
        record={'n':mask.sum()}
        for k in result[0]:
            err=np.stack([z[k]['mae'][mask] for z in result])
            diff=err-np.stack([z['anchor']['mae'][mask] for z in result])
            rev=np.stack([z[k]['reverse'][mask] for z in result])
            record[k]=dict(mae=err.mean(),reverse=rev.mean(),better=(diff<-.01).mean(),worse=(diff>.01).mean())
        ans[str(t)]=record
        print(t,*[(k,round(record[k]['mae'],3),round(record[k]['reverse'],3)) for k in result[0]])
    write(OUT/'accuracy.json',ans)

def bootstrap():
    rng=np.random.default_rng(3014)
    n=20000
    seeds=rng.integers(0,6,size=(n,6))
    cases=(np.arange(5)[None,:,None]*10+rng.integers(0,10,size=(n,5,10))).reshape(n,50)
    def successes(name):
        return np.array([[int(r['success']) for r in read(root(i,name)/'rollout.json')['rows']] for i in range(6)])
    out={}
    for k in ['log8','lin8']:
        for base_key in ['qrl_iid','qrlfast_iid']:
            diff=successes(k)-successes(base_key)
            bootstrap_means=diff[seeds[:,:,None],cases[:,None,:]].mean((1,2))
            a=dict(by_seed=diff.sum(1),by_task=diff.reshape(6,5,10).sum((0,2)),mean=diff.mean(),
                n=n,interval=np.quantile(bootstrap_means,[.025,.975]))
            out[k+'-'+base_key]=a
            print(k,base_key,a)
    write(OUT/'bootstrap.json',out)

def replicas():
    results={}
    for seed in range(3):
        for name in ['qrl_iid','qrlfast_iid']:
            a,b=root(seed,name),folder(seed)/name
            assert read(a/'summary.json')['samples']==read(b/'summary.json')['samples']
            with np.load(a/'critic.npz') as h, np.load(b/'critic.npz') as j:
                assert set(h.files)==set(j.files)
                for k in h.files:np.testing.assert_array_equal(h[k],j[k])
                results[f'{seed}/{name}']=dict(equal=True,arrays=len(h.files),checksum=sha(b/'critic.npz'))
    write(OUT/'replicas.json',results)
    print('Reproduced',len(results))
if __name__=='__main__':
    comparisons()
    bootstrap()
    replicas()
