"""Frozen second structural comparison; logged superflow constraints."""
import argparse, hashlib, json, sys, time
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.gap_stochastic import core,train
from experiments.local_complementarity.run import LoggedComplementarity


class LoggedSuperflow(LoggedComplementarity):
    def __init__(self,*args):
        super().__init__(*args)
        self.features=np.eye(self.goal+1)[:,:self.goal]
        self.changes=self.features[self.src]-self.features[self.dst]
        self.rho=(self.goal+1)*self.costs.max()
        self.dual=np.zeros(self.goal)
        self.step=0

    def gradients(self,x,rows,queries,u):
        n=len(rows);f=np.r_[x[self.nd:],0.];v=np.r_[x[self.values],0.]
        A=self.costs+v[self.dst]-v[self.src]
        positive=np.maximum(A,0);w=self.nlog*f[rows]
        h=np.maximum(x[self.edges[rows]]-self.costs[rows],0)
        R=float(np.mean(h*h));S=float(np.mean(w*positive[rows]))
        H=np.mean(w[:,None]*self.changes[rows]-self.features[queries],axis=0)
        gd=np.zeros(self.nd)
        np.add.at(gd,self.edges[rows],2*h/n)
        vg=np.zeros(self.goal+1);active=w*(A[rows]>0)/n
        np.add.at(vg,self.src[rows],-active);np.add.at(vg,self.dst[rows],active)
        gd[self.values]+=vg[:self.goal]
        counts=np.bincount(rows,minlength=self.nlog)/n
        gf=self.nlog*counts*(positive-self.changes@u)
        return S+R-float(u@H),np.r_[gd,gf[:-1]],-H,R

    def __call__(self,x,rows,queries,method,*,lam,beta):
        assert method=='log_superflow' and lam==1 and beta==1
        loss,gradient,du,_=self.gradients(x,rows,queries,self.dual)
        self.dual=np.clip(self.dual+train.rate(self.step)*du,0,self.rho)
        self.step+=1
        return loss,gradient,_


def preflight(model,mu):
    x=core.initial()+np.r_[np.linspace(.02,.13,30),np.linspace(-.02,.02,6)]
    u=np.linspace(.1,.3,model.goal);packed=np.r_[x,u]
    rows=np.array([0,1,1,4,5,6]);queries=np.array([0,2,0,4,3,1])
    _,gx,gu,_=model.gradients(x,rows,queries,u)
    numerical=np.zeros_like(packed)
    for k in range(len(packed)):
        plus=packed.copy();minus=packed.copy();plus[k]+=1e-6;minus[k]-=1e-6
        numerical[k]=(model.gradients(plus[:36],rows,queries,plus[36:])[0]-model.gradients(minus[:36],rows,queries,minus[36:])[0])/2e-6
    fd=float(np.max(abs(numerical-np.r_[gx,gu])));assert fd<1e-7
    expected=0.;ep=np.zeros_like(x);ed=np.zeros_like(u)
    for e in range(model.nlog):
        for q,mass in enumerate(mu):
            ll,gg,dd,_=model.gradients(x,np.array([e]),np.array([q]),u)
            expected+=mass/model.nlog*ll;ep+=mass/model.nlog*gg;ed+=mass/model.nlog*dd
    f=np.r_[x[30:],0.];v=np.r_[x[model.values],0.]
    A=model.costs+v[model.dst]-v[model.src];h=np.maximum(x[model.edges]-model.costs,0)
    r=model.changes.T@f-mu
    target=float(f@np.maximum(A,0)+h@h/model.nlog-u@r)
    err=max(abs(target-expected),float(np.max(abs(ed+r))))
    assert err<1e-12
    return dict(finite_difference_error=fd,expectation_error=err)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('output',type=Path);args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    protocol=Path(__file__).with_name('SUPERFLOW_PROTOCOL.md')
    (args.output/'PROTOCOL.md').write_bytes(protocol.read_bytes())
    config=dict(train.CONFIG,objective='S + R with one-sided source constraints',rho=float(core.N*core.COST.max()),dual_lr_multiplier=1.,primary_checkpoint='last update',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),protocol_sha256=hashlib.sha256(protocol.read_bytes()).hexdigest(),environment_calls=0)
    (args.output/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    old=json.loads((ROOT/'results/gap_stochastic_20261108/manifest.json').read_text())
    start=time.perf_counter();deadline=start+config['wall_seconds'];runs={}
    for name,mu in core.QUERIES.items():
        model=LoggedSuperflow(core.SRC,core.DST,core.COST,core.INDEX,core.GOAL)
        checks=preflight(model,mu)
        arrays,meta=train.run(mu,'log_superflow','stochastic',deadline,sampler=model)
        assert arrays['step'][-1]==config['steps']
        assert meta['sampling_sha256']==old['runs'][f'stochastic__{name}__unbiased']['sampling_sha256']
        np.savez_compressed(args.output/f'{name}.npz',**arrays,final_dual=model.dual)
        runs[name]=(mu,model,arrays,meta,checks)
        print(name,meta['elapsed_seconds'],flush=True)
    from experiments.gap_stochastic.evaluate import metrics,oracle
    results={}
    for name,(mu,model,arrays,meta,checks) in runs.items():
        truth,_,cost=oracle(mu);history=[]
        for step,x in zip(arrays['step'],arrays['x']):
            record=metrics(x,mu,'log_superflow',truth,cost)
            _,_,S=model.exact_for_audit(x,mu)
            r=np.array(record['residual'])[:core.GOAL]
            eps=float(np.max(np.maximum(-r,0)/mu))
            K=np.sqrt((core.N-1)/core.P.min())
            bound=None if eps>=1 else float(S/(1-eps)+K*np.sqrt(record['risk']))
            source_bound=None if bound is None else bound/mu[0]
            decision=bool(record['policy']['proper'] and record['policy']['source_cost']<=3.025 and record['policy_regret']<=.005)
            certified=bool(decision and eps<=.05 and source_bound is not None and source_bound<=.025)
            record.update(step=int(step),local_complementarity=S,relative_source_deficit=eps,query_regret_bound=bound,source_regret_bound=source_bound,decision_pass=decision,certified_pass=certified,exact_penalty_objective=S+record['risk']+model.rho*float(np.maximum(-r,0).sum()))
            history.append(record)
        results[name]=dict(final=history[-1],history=history,training=meta,preflight=checks,final_dual=model.dual.tolist())
        print(json.dumps(dict(case=name,**{k:history[-1][k] for k in ('gap','risk','residual_linf','relative_source_deficit','local_complementarity','source_regret_bound','joint_pass','decision_pass','certified_pass')},source_cost=history[-1]['policy']['source_cost']),ensure_ascii=False),flush=True)
    (args.output/'results.json').write_text(json.dumps(dict(config=config,results=results,total_seconds=time.perf_counter()-start),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
