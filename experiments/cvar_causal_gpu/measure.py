"""GPU endpoint, same fixed PointMaze bank and rollout code as the source runs."""
import fcntl
import sys
from train_causal import (HERE,SOURCE,START,JOBS,base,ref,jax,np,snap,read,put,setup,
                          recover,status,model_hash,digest,BANK,state_of_sampler)
from assessment import policy_rollouts, task3_field


def matched(rows,original):
    assert len(rows)==len(original)==50
    for x,y in zip(rows,original):
        assert x['case']==y['case']
    return dict(kept=sum(r['success'] and o['success'] for r,o in zip(rows,original)),
                gained=sum(r['success'] and not o['success'] for r,o in zip(rows,original)),
                lost=sum(not r['success'] and o['success'] for r,o in zip(rows,original)))


def main(job):
    root=HERE/'runs'/job
    log,template,panel,_,ident,_,end,_ = setup(job)
    assert read(root/'config.json')['identity']==ident
    agent,rec=recover(snap(root,end),template,panel,ident)
    status(root,'evaluating',end)
    out=root/'evaluations'/f'step_{end:07d}'
    joint=policy_rollouts(agent,out/'joint',50)
    geometry=task3_field(agent,rec['scale'])
    put(out/'task3_geometry.json',geometry)
    rows=read(out/'joint/episodes.json')
    assert rows['identity']['bank']==digest(BANK)
    cases=read(BANK)['cases']
    assert [r['case'] for r in rows['rows']]==[r['name'] for r in cases]
    t3=rows['rows'][100:150]
    actions=[]
    for row in t3:
        with np.load(out/'joint/task3'/(row['case']+'.npz')) as trace:
            actions.append(float(trace['actions'][0,0]))
    result=dict(step=end,tree=rec['tree'],joint=joint,bank=digest(BANK),
                task3=dict(right=sum(a>0 for a in actions),x_median=float(np.median(actions)),
                           strict=geometry['strict_descent'],median_gate=geometry['median_gate_gap_ratio']))
    if not job.startswith('I'):
        before=read(SOURCE/'evaluations/step_0100000/joint/episodes.json')
        assert before['identity']['bank']==digest(BANK)
        result['task3'].update(matched(t3,before['rows'][100:150]))
        if job=='A':
            old=read(SOURCE/'evaluations/step_0200000/joint/episodes.json')
            result['history'] = dict(tree=rec['tree']==read(snap(SOURCE,end)/'state.json')['tree'],
                identical_outcomes=sum(x['success']==y['success'] for x,y in zip(rows['rows'],old['rows'])),
                identical_lengths=sum(x['steps']==y['steps'] for x,y in zip(rows['rows'],old['rows'])))
    assert model_hash(agent)==rec['tree']
    put(out/'summary.json',result)
    put(root/'endpoint.json',result)
    status(root,'complete',end,by_task=joint['by_task'],task3=result['task3'])


if __name__=='__main__':
    job=sys.argv[1]
    assert job in JOBS
    with (HERE/'runs'/job/'writer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main(job)
