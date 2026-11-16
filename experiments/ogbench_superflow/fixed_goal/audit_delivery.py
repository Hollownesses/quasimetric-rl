"""Post-run independent artifact audit; no training, model calls or simulator."""
import argparse
import csv
import hashlib
import json
import pickle
from pathlib import Path
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from experiments.native_margin.shared import sha,write


def audit(out):
    start=time.monotonic()
    frozen=json.loads((out/'frozen.json').read_text());raw=Path(frozen['raw'])
    result=json.loads((out/'evaluation.json').read_text())
    training=json.loads((out/'training_complete.json').read_text())
    pre=json.loads((out/'precheck.json').read_text())
    for file,digest in {**frozen['sources'],**frozen['previous_sources']}.items():
        assert sha(ROOT/file)==digest,file
    assert sha(Path(frozen['previous_run'])/'report.md')==frozen['previous_report_sha256']
    for file,digest in frozen['inputs'].items():assert sha(raw/file)==digest,file
    assert sha(out/'reference_flow.npz')==frozen['reference_sha256']
    for file,key in [('query_distribution.npz','query_sha256'),('cases.json','cases_sha256'),('heldout.npz','heldout_sha256')]:
        assert sha(out/file)==frozen[key]
    with np.load(raw/'experiments/ogbench_official_qrl/data/pointmaze-medium-navigate-v0.npz') as d:
        obs=d['observations'];term=d['terminals'];act=d['actions']
    valid=np.flatnonzero(~term)
    with np.load(out/'query_distribution.npz') as q:
        src=q['source_rows'];goal=q['goal'];mus={g:q['mu_'+g] for g in ('A','B')}
    inside=np.linalg.norm(obs-goal,axis=1)<=1
    with np.load(out/'reference_flow.npz') as ref:
        hits=ref['arrival_rows'];np.testing.assert_array_equal(ref['source_rows'],src)
        np.testing.assert_array_equal(ref['valid_rows'],valid)
        terminal_prefix=np.r_[0,np.cumsum(term)]
        goal_prefix=np.r_[0,np.cumsum(inside)]
        assert np.all(inside[hits]) and np.all((hits-src>0)&(hits-src<=256))
        assert np.all(terminal_prefix[hits]-terminal_prefix[src]==0)
        assert np.all(goal_prefix[hits]-goal_prefix[src]==0)
        assert np.all(np.linalg.norm(obs[src]-[4.,8.],axis=1)>1e-6)
        states,inverse=np.unique(obs,axis=0,return_inverse=True)
        _,alias=np.unique(np.c_[obs[valid],act[valid]],axis=0,return_inverse=True)
        aliases=np.argsort(alias,kind='stable');equal=np.diff(alias[aliases])==0
        live=np.linalg.norm(states-goal,axis=1)>1
        entry=(~inside[valid])&inside[valid+1]
        certificates={}
        for g in ('A','B'):
            mu=mus[g];assert abs(mu.sum()-1)<1e-12
            demand=np.zeros(len(states));np.add.at(demand,inverse[src],mu)
            w=ref['w_'+g];flow=w/len(valid)
            assert np.all(w>=0) and np.isfinite(w).all()
            assert np.all(np.diff(w[aliases])[equal]==0)
            net=np.zeros(len(states));np.add.at(net,inverse[valid],flow);np.add.at(net,inverse[valid+1],-flow)
            assert np.abs((demand-net)[live]).sum()<1e-10
            assert abs(flow[entry].sum()-1)<1e-10
            assert abs(w.mean()-mu@(hits-src))<1e-10
            key='superflow_'+g;r=result['arms'][key];full=r['full_log']
            with np.load(out/key/'full_log_flow.npz') as d:
                np.testing.assert_array_equal(d['states'],states)
                np.testing.assert_array_equal(d['valid_rows'],valid)
                np.testing.assert_allclose(d['query'],demand,rtol=0,atol=1e-14)
                w=d['w'].astype(np.float64);flow=w/len(valid)
                net=np.zeros(len(states));np.add.at(net,inverse[valid],flow);np.add.at(net,inverse[valid+1],-flow)
                np.testing.assert_allclose(d['net'],net,rtol=0,atol=1e-14)
            deficit=np.maximum(demand-net,0)*live
            assert abs(deficit.sum()-full['total_deficit'])<1e-10
            assert abs(deficit[demand>0].sum()-full['source_deficit'])<1e-10
            absorbed=flow[entry].sum()
            assert abs(absorbed-full['absorption_mass'])<1e-12
            assert np.all(w[inside[valid]]==0)
            # Independently recompute the all-input upper bound from saved weights.
            with (out/key/'flow_dual.pkl').open('rb') as f:aux=pickle.load(f)
            p=aux['w'];k=np.asarray(p['Dense_2']['kernel'],np.float64)[:,0]
            gamma=np.asarray(p['LayerNorm_1']['scale'],np.float64)
            beta=np.asarray(p['LayerNorm_1']['bias'],np.float64)
            a=k*gamma;center=float(p['Dense_2']['bias'][0])+k@beta
            radius=np.sqrt(len(k))*np.linalg.norm(a-a.mean())
            upper=float(np.logaddexp(0,center+radius))
            assert abs(upper-full['network_bound']['output_upper'])<1e-12
            assert w.max()<upper
            raw=np.log(np.expm1(w[w>0]));alignment=(raw-center)/radius
            assert np.all(alignment>=-1-1e-5) and np.all(alignment<=1+1e-5)
            q=pre['goal_entry_probability'];max_absorption=q*upper
            assert max_absorption<.95 and absorbed<=max_absorption
            assert deficit.sum()>=1-max_absorption-1e-12
            certificates[g]=dict(density_upper=upper,necessary_density=1/q,
                 maximum_absorption_under_current_parameters=max_absorption,
                 minimum_full_deficit_under_current_parameters=1-max_absorption,
                 flow_last_normalized_projection_quantiles=np.quantile(alignment,[0,.5,1]).tolist(),
                 data_feasible_objective_d_zero=pre['groups'][g]['mean_logged_continuation_length'],
                 zero_flow_full_box_objective=1000.)
    cases=json.loads((out/'cases.json').read_text());original=json.loads((Path(frozen['previous_run'])/'cases.json').read_text())
    assert cases==[c for c in original if c['cohort']=='query']
    lookup={c['name']:c for c in cases}
    episodes=list(csv.DictReader((out/'episodes.csv').open()));assert len(episodes)==76
    steps=0
    for e in episodes:
        c=lookup[e['case']]
        with np.load(out/e['arm']/'rollouts'/(e['case']+'.npz')) as d:
            np.testing.assert_allclose(d['observations'][0],c['observation'],rtol=0,atol=1e-10)
            np.testing.assert_array_equal(d['goal'],c['goal'])
            assert len(d['actions'])==int(e['steps']) and len(d['observations'])==len(d['actions'])+1
            assert np.isfinite(d['observations']).all() and np.isfinite(d['actions']).all()
            assert np.max(abs(d['actions']))<=1
            assert bool(np.linalg.norm(d['observations'][-1]-d['goal'])<=1)==(e['success']=='True')
            steps+=len(d['actions'])
    logs=list(csv.DictReader((out/'training.csv').open()));assert len(logs)==512*4
    for key,record in training['checkpoints'].items():
        assert sorted(int(r['step']) for r in logs if r['arm']==key)==list(range(1,513))
        assert sha(out/key/f'params_{record["step"]}.pkl')==record['agent_sha256']
        if 'aux_sha256' in record:assert sha(out/key/'flow_dual.pkl')==record['aux_sha256']
    out_record=dict(passed=True,read_only=True,post_training_audit=True,
         audited_script_sha256=sha(Path(__file__)),trajectories=76,environment_steps=steps,
         reference_paths_and_state_balance_verified=True,functional_density_aliases_verified=True,
         full_log_deficits_independently_recomputed=True,original_cases_exact=True,
         frozen_sources_and_artifact_hashes_verified=True,certificates=certificates,
         seconds=time.monotonic()-start)
    write(out/'delivery_audit.json',out_record)
    print(json.dumps(out_record,ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path)
    audit(p.parse_args().output.resolve())
