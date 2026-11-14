"""Post-training audit of both frozen candidates and refined source certificates."""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.gap_stochastic import core
from experiments.gap_stochastic.evaluate import metrics, oracle, policy_evaluation, policy_from_flow


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    assert not args.output.exists()
    z=np.r_[-np.ones(3),np.ones(3)]
    records={}
    for name,mu in core.QUERIES.items():
        folder=ROOT/'results/local_superflow_20261113'
        stored=json.loads((folder/'results.json').read_text())['results'][name]
        with np.load(folder/f'{name}.npz') as data:
            x=data['x'][-1]
        d=core.distance_matrix(x);f=x[30:]
        truth,_,cost=oracle(mu)
        current=metrics(x,mu,'audit',truth,cost)
        for key in ('gap','risk','residual_linf','pure_loss'):
            assert abs(current[key]-stored['final'][key])<1e-12
        v=d[:,core.GOAL]
        A=core.COST[:6]+v[core.DST[:6]]-v[core.SRC[:6]]
        S=float(f@np.maximum(A,0))
        r=np.array(current['residual'])[:core.GOAL]
        epsilon=float(np.max(np.maximum(-r,0)/mu))
        assert epsilon<1
        executed=np.array(current['policy']['executed_flow'])
        dominance_error=float(np.max(np.maximum((1-epsilon)*executed-f,0)))
        assert dominance_error<1e-12
        K=float(np.sqrt((core.N-1)/core.P.min()))
        bounds=[];decomposition_errors=[]
        for state in range(core.GOAL):
            injection=np.eye(core.GOAL)[state]
            policy=policy_evaluation(policy_from_flow(f),injection)
            occupancy=np.array(policy['executed_flow'])
            js=policy['state_cost'][state]
            assert mu[state]>0
            assert np.max((1-epsilon)*mu[state]*occupancy-f)<1e-12
            telescope=float(occupancy@A)
            decomposition_errors.append(abs(js-v[state]-telescope))
            assert abs(js-v[state]-telescope)<1e-12
            local_upper=S/((1-epsilon)*mu[state])
            assert js-v[state]<=local_upper+1e-12
            assert v[state]-truth[state,core.GOAL]<=K*np.sqrt(current['risk'])+1e-12
            upper=local_upper+K*np.sqrt(current['risk'])
            assert js-truth[state,core.GOAL]<=upper+1e-12
            bounds.append(float(upper))
        old=ROOT/'results/offline_saddle_audit_20261113/source/run'/f'{name}.npz'
        with np.load(old) as data: oldx=data['x'][-1]
        oldv=np.r_[oldx[core.QUERY],0.]
        oldA=core.COST[:6]+oldv[core.DST[:6]]-oldv[core.SRC[:6]]
        repaired_derivative=float(z@np.maximum(oldA,0))
        assert repaired_derivative>0
        oldgap=core.population(oldx,mu)[2]['gap']
        # Audit the frozen script/protocol hashes, not just their labels.
        config=json.loads((folder/'config.json').read_text())
        assert hashlib.sha256((ROOT/'experiments/local_complementarity/superflow.py').read_bytes()).hexdigest()==config['source_sha256']
        assert hashlib.sha256((ROOT/'experiments/local_complementarity/SUPERFLOW_PROTOCOL.md').read_bytes()).hexdigest()==config['protocol_sha256']
        records[name]=dict(source_cost=current['policy']['source_cost'],cheap_probability=current['policy']['cheap_probability'],
                           S=S,R=current['risk'],epsilon=epsilon,flow_mass=float(f.sum()),
                           original_joint_pass=current['joint_pass'],
                           preregistered_loose_certificate_pass=stored['final']['certified_pass'],
                           preregistered_loose_source_bound=stored['final']['source_regret_bound'],
                           posthoc_refined_source_bounds=bounds,
                           posthoc_refined_source_certificate_pass=bool(bounds[0]<=.025),
                           posthoc_wrong_branch_probability_upper=bounds[0]/.25,
                           occupancy_domination_error=dominance_error,
                           telescope_max_error=max(decomposition_errors),
                           old_point_squared_gap_route_derivative=2*oldgap*.25,
                           old_point_local_complementarity_route_derivative=repaired_derivative,
                           training_seconds=stored['training']['elapsed_seconds'],
                           sampling_sha256=stored['training']['sampling_sha256'])
    out=dict(training_updates_in_this_audit=0,environment_calls=0,
             note='Refined per-source theorem was derived after training; preregistered outcomes unchanged.',
             cases=records)
    args.output.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    for name,r in records.items():print(name,json.dumps(r))


if __name__=='__main__':main()
