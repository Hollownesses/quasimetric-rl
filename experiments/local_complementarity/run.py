"""One frozen log-only table comparison: local complementarity + original risks."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.gap_stochastic import core, train


class LoggedComplementarity:
    def __init__(self, sources, targets, costs, pair_index, goal):
        self.src, self.dst, self.costs = sources, targets, costs
        self.goal = goal
        self.nd = len(pair_index)
        self.nlog = len(costs)
        self.features = np.eye(goal+1)-np.eye(goal+1)[goal]
        self.changes = self.features[sources]-self.features[targets]
        self.edges = np.array([pair_index[s,t] for s,t in zip(sources,targets)])
        self.values = np.array([pair_index[s,goal] for s in range(goal)])
        assert sources[-1] == goal and np.all(sources[:-1] != goal)

    def __call__(self, x, rows, queries, method, *, lam, beta):
        assert method == 'log_complementarity'
        n = len(rows)
        assert n >= 2
        f = np.r_[x[self.nd:], 0.]
        values = np.r_[x[self.values], 0.]
        advantages = self.costs + values[self.dst] - values[self.src]
        positive = np.maximum(advantages,0)
        weights = self.nlog*f[rows]
        local = float(np.mean(weights*positive[rows]))
        h = np.maximum(x[self.edges[rows]]-self.costs[rows],0)
        risk = float(np.mean(h*h))
        gd = np.zeros(self.nd)
        np.add.at(gd, self.edges[rows], 2*lam*h/n)
        value_gradient = np.zeros(self.goal+1)
        active_weights = weights*(advantages[rows] > 0)/n
        np.add.at(value_gradient, self.src[rows], -active_weights)
        np.add.at(value_gradient, self.dst[rows], active_weights)
        gd[self.values] += value_gradient[:self.goal]
        counts = np.bincount(rows,minlength=self.nlog).astype(float)
        gf = counts/n*self.nlog*positive

        H = weights[:,None]*self.changes[rows]-self.features[queries]
        total = H.sum(axis=0)
        den = n*(n-1)
        conservation = float((total@total-np.sum(H*H))/den)
        own = np.sum(self.changes[rows]*H,axis=1)*self.nlog
        gf += 2*beta*(counts*self.nlog*(self.changes@total)
                      -np.bincount(rows,weights=own,minlength=self.nlog))/den
        return local+lam*risk+beta*conservation, np.r_[gd,gf[:-1]], risk

    def exact_for_audit(self, x, mu):
        f = np.r_[x[self.nd:],0.]
        values = np.r_[x[self.values],0.]
        a = self.costs+values[self.dst]-values[self.src]
        r = self.changes.T@f - mu@self.features[:self.goal]
        h = np.maximum(x[self.edges]-self.costs,0)
        gd = np.zeros(self.nd)
        np.add.at(gd,self.edges,2*h/self.nlog)
        vg = np.zeros(self.goal+1)
        np.add.at(vg,self.src,-f*(a>0))
        np.add.at(vg,self.dst,f*(a>0))
        gd[self.values] += vg[:self.goal]
        gf = np.maximum(a,0)+2*(self.changes@r)
        S = float(f@np.maximum(a,0))
        risk = float(h@h/self.nlog)
        return S+risk+float(r@r),np.r_[gd,gf[:-1]],S


def preflight(model, mu):
    x=core.initial()+np.r_[np.linspace(.02,.13,30),np.linspace(-.02,.02,6)]
    rows=np.array([0,1,1,4,5,6]);queries=np.array([0,2,0,4,3,1])
    _,gradient,_=model(x,rows,queries,'log_complementarity',lam=1.,beta=1.)
    numerical=np.zeros_like(x)
    for k in range(len(x)):
        plus=x.copy();minus=x.copy();plus[k]+=1e-6;minus[k]-=1e-6
        numerical[k]=(model(plus,rows,queries,'log_complementarity',lam=1.,beta=1.)[0]
                     -model(minus,rows,queries,'log_complementarity',lam=1.,beta=1.)[0])/2e-6
    fd=float(np.max(abs(numerical-gradient)))
    assert fd < 1e-7
    expected_loss=0.;expected_gradient=np.zeros_like(x)
    atoms=[(e,q,mu[q]/model.nlog) for e in range(model.nlog) for q in range(model.goal)]
    for e,q,p in atoms:
        for ee,qq,pp in atoms:
            ll,gg,_=model(x,np.array([e,ee]),np.array([q,qq]),'log_complementarity',lam=1.,beta=1.)
            expected_loss += p*pp*ll
            expected_gradient += p*pp*gg
    reference,rg,_=model.exact_for_audit(x,mu)
    err=max(abs(expected_loss-reference),float(np.max(abs(expected_gradient-rg))))
    assert err < 1e-11
    return dict(finite_difference_error=fd,exact_expectation_error=err)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    protocol=Path(__file__).with_name('PROTOCOL.md')
    (args.output/'PROTOCOL.md').write_bytes(protocol.read_bytes())
    config=dict(train.CONFIG,objective='S + lambda R + beta ||r||^2',
                primary_checkpoint='last update',environment_calls=0,
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                protocol_sha256=hashlib.sha256(protocol.read_bytes()).hexdigest())
    (args.output/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    baseline=json.loads((ROOT/'results/gap_stochastic_20261108/manifest.json').read_text())
    start=time.perf_counter();deadline=start+config['wall_seconds']
    runs={}
    for name,mu in core.QUERIES.items():
        model=LoggedComplementarity(core.SRC,core.DST,core.COST,core.INDEX,core.GOAL)
        checks=preflight(model,mu)
        arrays,meta=train.run(mu,'log_complementarity','stochastic',deadline,sampler=model)
        assert int(arrays['step'][-1])==config['steps']
        assert meta['sampling_sha256']==baseline['runs'][f'stochastic__{name}__unbiased']['sampling_sha256']
        np.savez_compressed(args.output/f'{name}.npz',**arrays)
        runs[name]=(mu,model,arrays,meta,checks)
        print(name,meta['elapsed_seconds'],flush=True)

    # All scoring references become available only after both runs complete.
    from experiments.gap_stochastic.evaluate import metrics,oracle
    results={}
    for name,(mu,model,arrays,meta,checks) in runs.items():
        truth,_,optimal_cost=oracle(mu)
        history=[]
        for step,x in zip(arrays['step'],arrays['x']):
            record=metrics(x,mu,'log_complementarity',truth,optimal_cost)
            objective,_,S=model.exact_for_audit(x,mu)
            residual=np.array(record['residual'])[:core.GOAL]
            deficit=float(np.max(np.maximum(-residual,0)/mu))
            K=float(np.sqrt((core.N-1)/core.P.min()))
            bound=None if deficit>=1 else S/(1-deficit)+K*np.sqrt(record['risk'])
            record.update(step=int(step),local_complementarity=S,new_objective=objective,
                          relative_source_deficit=deficit,query_regret_bound=bound,
                          source_regret_bound=None if bound is None else bound/mu[0])
            history.append(record)
        results[name]=dict(final=history[-1],history=history,training=meta,preflight=checks)
        print(json.dumps(dict(case=name,**{k:history[-1][k] for k in ('gap','risk','residual_linf','local_complementarity','relative_source_deficit','joint_pass')},source_cost=history[-1]['policy']['source_cost']),ensure_ascii=False),flush=True)
    (args.output/'results.json').write_text(json.dumps(dict(config=config,results=results,total_seconds=time.perf_counter()-start),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
