"""Read-only checkpoint probes, on CPU while GPU trains. Headline endpoints use measure.py."""
from train_causal import (HERE,SOURCE,START,PREV,ref,base,JOBS,digest,read,put,tree_hash,np,jax,fs,
                          snap,BANK,model_hash)
import time
import sys
import json
import fcntl
from assessment import policy_rollouts, rollout, ogbench, ENV
from experiments.ar_qrl.train import distances
from experiments.ar_qrl_cvar.risk import calibrated,tail_weights

ALL = read(BANK)['cases']
T3 = ALL[100:150]
ORIG = read(SOURCE/'evaluations/step_0100000/joint/episodes.json')
assert ORIG['identity']['bank']==digest(BANK)
WAS = {x['case'] for x in ORIG['rows'][100:150] if x['success']}
assert len(WAS)==23


def fetch(template,source,step):
    p=snap(source,step)
    rec=read(p/'state.json')
    raw=p/'agent.msgpack'
    assert digest(raw)==rec['files']['agent.msgpack']
    a=jax.device_put(fs.from_bytes(template,raw.read_bytes()))
    assert model_hash(a)==rec['tree'] and int(a.network.opt_state[0].count)==step
    return a,rec


def t3_eval(agent):
    env=ogbench.make_env_and_datasets(ENV,env_only=True)
    rows=[]
    try:
        keys=jax.random.split(jax.random.PRNGKey(0),1000)
        def actor(x,g,i):
            return agent.sample_actions(np.asarray(x),np.asarray(g),seed=keys[i],temperature=0.)
        for c in T3:
            row,tr=rollout(env,c,actor=actor)
            row.update(case=c['name'],first=tr['actions'][0].tolist())
            rows.append(row)
    finally:
        env.close()
    return rows


def diagnostic(agent,rec,log,ix,goals,frozen_y):
    s=np.asarray([c['observation'] for c in T3],'f')
    g=np.asarray([c['goal'] for c in T3],'f')
    dx=np.array([.2,0],dtype='f')
    def dist(x,y):
        return np.asarray(distances(agent,x,y),dtype=float)
    margin=rec['scale']*(dist(s-dx,g)-dist(s+dx,g))
    y=dist(log.obs[ix],log.obs[ix+1])
    far=dist(log.obs[ix],log.obs[goals])
    pushes=[];risks=[];anchor_risks=[];overlap=[]
    for i in range(0,len(y),1024):
        sl=slice(i,i+1024)
        a,u,q,_=calibrated(y[sl])
        loss=np.maximum(y[sl]*rec['scale']-1.,0.)**2
        pushes.append(float(100*np.logaddexp(0.,5.-a*far[sl]/100).mean()))
        risks.append(float(q@loss))
        if frozen_y is not None:
            anchor=tail_weights(frozen_y[sl])
            anchor_risks.append(float(anchor@loss))
            overlap.append(float(np.minimum(q,anchor).sum()))
    return dict(median_margin=float(np.median(margin)),critic_right=int((margin>0).sum()),
                common_push=float(np.mean(pushes)),tail=float(np.mean(risks)),
                anchor_risk=float(np.mean(anchor_risks)) if anchor_risks else None,
                overlap=float(np.mean(overlap)) if overlap else None)


def main(job):
    assert jax.default_backend()=='cpu'
    root=HERE/'runs'/job
    dest=root/'probe_cpu'
    log=base.Log('pointmaze')
    cross=job.startswith('I')
    log.h['batch_size']=256 if cross else 1024
    template=base.create(log,1,'ar') if cross else ref.initial(log,'cvar1024',1)
    rand=np.random.default_rng(20261215)
    ix=rand.choice(log.ids,4096,replace=False)
    goals=rand.choice(log.ids,4096,replace=True)
    frozen_y=None
    if not cross:
        seed,_=fetch(template,SOURCE,START)
        frozen_y=np.asarray(distances(seed,log.obs[ix],log.obs[ix+1]),float)
    steps=[10000,30000,50000] if cross else list(range(100000,200001,5000))
    for step in steps:
        f=dest/f'{step:07d}.json'
        if f.exists():
            continue
        src=SOURCE if step==START else root
        while not (snap(src,step)/'state.json').exists():
            if (root/'failure.json').exists() or (root/'start.exit').exists():
                raise RuntimeError(('training stopped early',job,step))
            time.sleep(6)
        agent,r=fetch(template,src,step)
        if step!=START:
            assert r['identity']==read(root/'config.json')['identity']
        info=diagnostic(agent,r,log,ix,goals,frozen_y)
        if cross:
            out=dest/'evaluations'/f'step_{step:07d}'
            score=policy_rollouts(agent,out,50)
            info['hits']=score['by_task']
            rows=read(out/'episodes.json')['rows'][100:150]
            for row in rows:
                with np.load(out/'task3'/(row['case']+'.npz')) as tr:
                    row['first']=tr['actions'][0].tolist()
        else:
            rows=t3_eval(agent)
        assert [x['case'] for x in rows]==[c['name'] for c in T3]
        won={r['case'] for r in rows if r['success']}
        info.update(step=step,tree=r['tree'],t3=len(won),actor_right=sum(r['first'][0]>0 for r in rows),
                    kept=len(WAS&won),gained=len(won-WAS),lost=len(WAS-won),bank=digest(BANK))
        print(job,json.dumps(info),flush=True)
        put(f,dict(info,rows=rows))


if __name__=='__main__':
    job=sys.argv[1]
    assert job in JOBS
    with (HERE/'runs'/job/'probe.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main(job)
