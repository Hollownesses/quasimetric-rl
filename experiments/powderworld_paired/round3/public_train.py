"""Full-log QRL and exact-hinge policy training in lockstep on official OGBench batches."""
import csv
import fcntl
from hashlib import sha256
from importlib.metadata import version
import io
import json
import os
import time

from agents.qrl import QRLAgent, get_config
from flax import serialization
import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
import ogbench
import optax
from utils.datasets import Dataset, GCDataset

from fixture import digest
from full_data import hinge_penalty
from round2 import atomic_bytes, read, save_json
from training import tree_digest

NAMES=('QRL','B')


class HingeAgent(QRLAgent):
    def value_loss(self,batch,grad_params):
        value=self.network.select('value')
        dn=value(batch['observations'],batch['value_goals'],params=grad_params)
        de=value(batch['observations'],batch['next_observations'],params=grad_params)
        push=(100*jax.nn.softplus(5-dn/100)).mean()
        local=hinge_penalty(de,batch['inverse_q'],self.config['kappa'])
        return push+local,dict(total_loss=push+local,d_neg_loss=push,d_pos_loss=local,
                               d_neg_mean=dn.mean(),d_pos_mean=de.mean(),active=(de>1).mean())


class Sampler:
    """Run the actual GCDataset on integer observation indices, then gather compact pixel records."""
    def __init__(self,path,config):
        data=path/'data'
        self.obs=np.load(data/'observations.npy',mmap_mode='r')
        a=np.load(data/'actions.npy',mmap_mode='r')
        raw=np.load(data/'terminals.npy',mmap_mode='r')
        valids=(1.-raw).astype(np.float32)
        terminals=np.minimum(raw+np.r_[raw[1:],1.],1.).astype(np.float32)
        records=Dataset.create(observations=np.arange(len(raw),dtype=np.int32),actions=a.astype(np.int32,copy=False),
                               valids=valids,terminals=terminals)
        self.gc=GCDataset(records,config)
        with np.load(data/'edge_index.npz') as f:
            self.record_edge=f['record_edge']
            counts=f['counts']
        self.inv=(int(counts.sum())/counts.astype(np.float64)).astype(np.float32)
        np.testing.assert_array_equal(self.gc.dataset.valid_idxs,np.flatnonzero(self.record_edge>=0))

    def sample(self,n):
        idx=self.gc.sample(n)
        src=idx['observations']
        ids=self.record_edge[src]
        if (ids<0).any() or not np.array_equal(src+1,idx['next_observations']):
            raise ValueError('Invalid empirical edge sampled')
        fields=('observations','next_observations','value_goals','actor_goals')
        batch={k:self.obs[idx[k]] for k in fields}
        batch.update(actions=idx['actions'],inverse_q=self.inv[ids])
        signature=digest(*(idx[k] for k in fields),idx['actions'],ids)
        return batch,signature


def setup(path,cfg):
    h=get_config().to_dict()
    for k in ('batch_size','lr','encoder','quasimetric_type','actor_loss','discrete','alpha','eps'):
        h[k]=cfg[k]
    if cfg['rho']!=0 or cfg['kappa']!=2:
        raise ValueError('Round 3 specifies exact hinge with kappa=2 and rho=0')
    sampler=Sampler(path,h)
    np.random.seed(cfg['sampling_seed'])
    ex,_=sampler.sample(1)
    env=gym.make('powderworld-easy-v0')
    try:
        ex_action=np.full_like(ex['actions'],env.action_space.n-1)
    finally:
        env.close()
    agents={name:cls.create(cfg['training_seed'],ex['observations'],ex_action,h if name=='QRL' else {**h,'kappa':cfg['kappa']})
            for name,cls in zip(NAMES,(QRLAgent,HingeAgent))}
    init=[(tree_digest(a.network.params),tree_digest(a.network.opt_state)) for a in agents.values()]
    assert init[0]==init[1]
    audit=read(path/'edge_audit.json')
    from runtime import PIN
    spec=dict(settings=cfg,agent_defaults=h,init_sha256=init[0][0],adam_init_sha256=init[0][1],
              archive_sha256=audit['archive_sha256'],index_sha256=audit['index_sha256'],
              ogbench_commit=(PIN/'OFFICIAL_COMMIT').read_text().strip(),
              packages={k:version(k) for k in ('jax','jaxlib','flax','optax','numpy','gymnasium')},device=str(jax.devices()[0]))
    ident=sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
    manifest=path/'manifest.json'
    spec=json.loads(json.dumps(dict(**spec,experiment_sha256=ident)))
    if manifest.exists() and read(manifest)!=spec:
        raise ValueError('Full training initialization/configuration changed')
    if not manifest.exists():
        save_json(manifest,spec)
    return sampler,agents,ident


def packed(agents,cursor,ident,chain,elapsed,*,critic_encoding='original'):
    alg,keys,pos,normal,cached=np.random.get_state()
    return serialization.msgpack_serialize(dict(cursor=cursor,identity=ident,chain=chain,elapsed=elapsed,
        critic_encoding=critic_encoding,
        sampler_rng=dict(alg=alg,keys=keys,pos=pos,normal=normal,cached=cached),
        agents={s:serialization.to_state_dict(jax.device_get(a)) for s,a in agents.items()}))


def restore(blob,templates,ident):
    return restore_state(serialization.msgpack_restore(blob),templates,ident)


def restore_state(st,templates,ident):
    if st['identity']!=ident:
        raise ValueError('Checkpoint input or optimizer identity mismatch')
    agents={s:jax.device_put(serialization.from_state_dict(a,st['agents'][s])) for s,a in templates.items()}
    for a in agents.values():
        assert int(a.network.opt_state[0].count)==st['cursor'] and int(a.network.step)==st['cursor']+1
    r=st['sampler_rng']
    np.random.set_state((r['alg'],r['keys'],r['pos'],r['normal'],r['cached']))
    return agents,st['cursor'],st['chain'],st['elapsed']


def one_pair(agents,batch):
    data=jax.device_put(batch)
    info={}
    for name in NAMES:
        agents[name],metrics=agents[name].update(data)
        info[name]={k:float(v) for k,v in jax.device_get(metrics).items()}
        if not np.isfinite(list(info[name].values())).all():
            raise FloatingPointError(f'Non-finite {name} update: {info[name]}')
    return info


@jax.jit
def probe(agent,batch):
    """Separate local/push critic gradients and raw-distance AWR statistics at fixed weights."""
    params=agent.network.params
    value=agent.network.select('value')
    src,nxt,vg,ag=[batch[k] for k in ('observations','next_observations','value_goals','actor_goals')]
    def local(p):
        d=value(src,nxt,params=p)
        if isinstance(agent,HingeAgent):
            return hinge_penalty(d,batch['inverse_q'],agent.config['kappa'])
        return agent.network.select('lam')()*jnp.mean(jax.nn.relu(d-1)**2)
    def push(p):
        return jnp.mean(100*jax.nn.softplus(5-value(src,vg,params=p)/100))
    d=value(src,nxt)
    adv=value(src,ag)-value(nxt,ag)
    w=jnp.exp(jnp.minimum(agent.config['alpha']*adv,jnp.log(100.)))
    gl=jax.grad(local)(params)
    gp=jax.grad(push)(params)
    gv=jax.tree_util.tree_map(jnp.add,gl,gp)
    return dict(local_penalty=local(params),softplus=push(params),active_fraction=(d>1).mean(),
                squared_risk=jnp.mean(jax.nn.relu(d-1)**2),edge_mean=d.mean(),
                local_grad_norm=optax.global_norm(gl),push_grad_norm=optax.global_norm(gp),
                critic_grad_norm=optax.global_norm(gv),adv_mean=adv.mean(),adv_min=adv.min(),adv_max=adv.max(),
                awr_weight_mean=w.mean(),awr_saturated=(agent.config['alpha']*adv>=jnp.log(100.)).mean())


def audit_probes(agents,sampler,cfg,n=4):
    state=np.random.get_state()
    np.random.seed(381729)
    try:
        result={s:[] for s in NAMES}
        for _ in range(n):
            batch,_=sampler.sample(cfg['batch_size'])
            data=jax.device_put(batch)
            for s in NAMES:
                m={k:float(v) for k,v in jax.device_get(probe(agents[s],data)).items()}
                if not np.isfinite(list(m.values())).all():
                    raise ValueError('Nonfinite critic/AWR audit')
                result[s].append(m)
        return result
    finally:
        np.random.set_state(state)


def episode_seeds(cfg,task,number):
    return tuple(int(v) for v in np.random.SeedSequence([cfg['evaluation_seed'],task,number]).generate_state(2))


def episode(agent,cfg,task,number):
    env_seed,policy_seed=episode_seeds(cfg,task,number)
    np.random.seed(env_seed)
    env=ogbench.make_env_and_datasets(cfg['dataset'],env_only=True)
    try:
        ob,info=env.reset(seed=env_seed,options={'task_id':task})
        goal=info['goal']
        first,goal_hash=digest(ob),digest(goal)
        rng=jax.random.PRNGKey(policy_seed)
        trace=sha256()
        for steps in range(1,env.spec.max_episode_steps+1):
            rng,key=jax.random.split(rng)
            action=int(agent.sample_actions(ob,goal,seed=key,temperature=cfg['eval_temperature']))
            ob,_,terminated,truncated,info=env.step(action)
            trace.update(bytes([action]))
            if terminated or truncated:
                return dict(task=task,task_name=env.unwrapped.task_infos[task-1]['task_name'],episode=number,
                            env_seed=env_seed,policy_seed=policy_seed,initial_sha256=first,goal_sha256=goal_hash,
                            actions_sha256=trace.hexdigest(),success=int(info['success']),steps=steps,
                            terminated=bool(terminated),truncated=bool(truncated))
        raise ValueError('Native environment failed to terminate or truncate')
    finally:
        env.close()


def write_csv(path,rows):
    buff=io.StringIO()
    w=csv.DictWriter(buff,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    atomic_bytes(path,buff.getvalue().encode())


def evaluate(path,agents,sampler,cfg,step):
    folder=path/'evaluation'/str(step)
    folder.mkdir(parents=True,exist_ok=True)
    n=50 if step==cfg['future_updates'] else cfg['eval_episodes']
    # The simulator uses global NumPy. Preserve the training MT stream across all episodes.
    saved=np.random.get_state()
    rows=[]
    try:
        for t in range(1,6):
            for i in range(1,n+1):
                pair=[]
                for s in NAMES:
                    fn=folder/f'{t}_{i:02d}_{s}.json'
                    if not fn.exists():
                        save_json(fn,dict(method=s,step=step,**episode(agents[s],cfg,t,i)))
                    pair.append(read(fn))
                for k in ('env_seed','policy_seed','initial_sha256','goal_sha256','task','episode'):
                    assert pair[0][k]==pair[1][k]
                rows.extend(pair)
    finally:
        np.random.set_state(saved)
    tasks=[]
    for t in range(1,6):
        rate={s:np.mean([r['success'] for r in rows if r['task']==t and r['method']==s]).item() for s in NAMES}
        tasks.append(dict(task=t,episodes_per_method=n,**rate,B_minus_QRL=rate['B']-rate['QRL']))
    write_csv(folder/'episodes.csv',rows)
    write_csv(folder/'tasks.csv',tasks)
    rate={s:float(np.mean([r[s] for r in tasks])) for s in NAMES}
    if rate['B']<rate['QRL']:
        save_json(folder/'critic_awr_audit.json',dict(edge_index=read(path/'edge_audit.json')['index_sha256'],
                   batches=audit_probes(agents,sampler,cfg,n=16)))
    save_json(folder/'paired.json',dict(step=step,episodes_per_task=n,**rate,B_minus_QRL=rate['B']-rate['QRL'],
                                        b_meets_target=rate['B']>=rate['QRL']))


def smoke(path,cfg):
    sampler,agents,ident=setup(path,cfg)
    start=time.monotonic()
    times=[]
    chain='0'*64
    for k in range(1,5):
        t=time.monotonic()
        batch,signature=sampler.sample(cfg['batch_size'])
        info=one_pair(agents,batch)
        times.append(time.monotonic()-t)
        chain=sha256(bytes.fromhex(chain)+bytes.fromhex(signature)).hexdigest()
    saved=packed(agents,4,ident,chain,sum(times))
    batch,sign=sampler.sample(cfg['batch_size'])
    once=dict(agents)
    expected=one_pair(once,batch)
    restored,k,chain2,_=restore(saved,agents,ident)
    replay,sign2=sampler.sample(cfg['batch_size'])
    actual=one_pair(restored,replay)
    assert k==4 and chain==chain2 and sign==sign2 and actual==expected
    assert all(tree_digest(once[s].network.params)==tree_digest(restored[s].network.params)
               and tree_digest(once[s].network.opt_state)==tree_digest(restored[s].network.opt_state) for s in NAMES)
    probes=audit_probes(restored,sampler,cfg,n=1)
    rng=np.random.get_state()
    try:
        rollout={s:episode(restored[s],cfg,1,1) for s in NAMES}
    finally:
        np.random.set_state(rng)
    assert all(rollout['QRL'][k]==rollout['B'][k] for k in ('env_seed','initial_sha256','goal_sha256'))
    save_json(path/'smoke.json',dict(paired_step_seconds=times,warm_pair_seconds=float(np.mean(times[1:])),
             total_seconds=time.monotonic()-start,batch_size=cfg['batch_size'],checkpoint_resume_matches=True,
             metrics=info,probes=probes,smoke_rollouts=rollout))
    print('Full-batch smoke and native rollouts passed',times,flush=True)


def train(path,cfg,target,*,critic_encoding=None,expect_cursor=None):
    sampler,agents,ident=setup(path,cfg)
    folder=path/'checkpoints'
    folder.mkdir(exist_ok=True)
    latest=folder/'latest.msgpack'
    cursor,chain,elapsed=0,'0'*64,0.
    blob=None
    saved_encoding='original'
    if latest.exists():
        blob=latest.read_bytes()
        state=serialization.msgpack_restore(blob)
        agents,cursor,chain,elapsed=restore_state(state,agents,ident)
        saved_encoding=state.get('critic_encoding','original')
        del state
    if expect_cursor is not None and cursor!=expect_cursor:
        raise ValueError(f'Expected common checkpoint {expect_cursor}, found {cursor}')
    encoding=critic_encoding or saved_encoding
    if encoding not in ('original','shared'):
        raise ValueError(f'Unknown critic encoding {encoding}')
    if encoding=='shared':
        from shared_encoding import with_shared_encoding
        agents=with_shared_encoding(agents)
    def save(k):
        atomic_bytes(latest,packed(agents,k,ident,chain,elapsed,critic_encoding=encoding))
        if k in {cfg['speed_at'],*cfg['evaluate_at'],cfg['future_updates']}:
            named=folder/f'step_{k:06d}.msgpack'
            if not named.exists():
                os.link(latest,named)
    if cursor>target:
        raise ValueError('Target is below the saved cursor')
    trial_ticks=set()
    if encoding!=saved_encoding:
        if blob is None:
            raise ValueError('Critic encoding switches start at a common checkpoint')
        checkpoint_hash=sha256(blob).hexdigest()
        backup=folder/f'before_{encoding}_{cursor:06d}.msgpack'
        if backup.exists() and sha256(backup.read_bytes()).hexdigest()!=checkpoint_hash:
            backup=backup.with_stem(backup.stem+'_'+checkpoint_hash[:12])
        if not backup.exists():
            os.link(latest,backup)
        history=path/'encoding_switches'
        history.mkdir(exist_ok=True)
        switch_info=dict(cursor=cursor,previous=saved_encoding,current=encoding,backup=backup.name,
                         checkpoint_sha256=checkpoint_hash,batch_chain_sha256=chain,started_unix=time.time())
        save_json(history/f'{cursor:06d}-{saved_encoding}-to-{encoding}.json',switch_info)
        save(cursor)
        # Keep closely spaced rollback points while measuring the new implementation.
        trial_ticks={k for k in range(cursor+1,cursor+151) if k%50==0}
        print(f'Switched critic encoding to {encoding} at common checkpoint {cursor}, backup {backup.name}',flush=True)
    elif blob is not None:
        print(f'Restored {encoding} critic encoding at common checkpoint {cursor}',flush=True)
    del blob
    checkpoints={*cfg['evaluate_at'],cfg['future_updates']}
    if cursor in checkpoints and not (path/'evaluation'/str(cursor)/'paired.json').exists():
        save(cursor)
        evaluate(path,agents,sampler,cfg,cursor)
    prev_elapsed=elapsed
    prev=cursor
    for k in range(cursor+1,target+1):
        t=time.monotonic()
        batch,sig=sampler.sample(cfg['batch_size'])
        info=one_pair(agents,batch)
        chain=sha256(bytes.fromhex(chain)+bytes.fromhex(sig)).hexdigest()
        elapsed+=time.monotonic()-t
        if k in (1,8,16,32,64,128) or k%50==0 or k==target:
            block_seconds=(elapsed-prev_elapsed)/(k-prev)
            entry=dict(cursor=k,target=target,train_seconds=elapsed,seconds_per_pair=block_seconds,
                       interval_start=prev,estimated_hours_remaining=(target-k)*block_seconds/3600,
                       batch_chain_sha256=chain,metrics=info,pid=os.getpid(),last_update_unix=time.time(),
                       critic_encoding=encoding)
            save_json(path/'status.json',entry)
            # A checkpoint is published atomically before a milestone evaluation starts.
            if k in (8,32,128) or k in trial_ticks or k%cfg['checkpoint_every']==0 or k==target:
                save(k)
                tick=path/'timings'
                tick.mkdir(exist_ok=True)
                save_json(tick/f'{k:06d}.json',entry)
            if k==cfg['speed_at']:
                at_nine=read(path/'timings'/f"{k-cfg['checkpoint_every']:06d}.json")
                dt=elapsed-at_nine['train_seconds']
                save_json(path/'speed_10000.json',dict(start=at_nine['cursor'],end=k,seconds=dt,
                          paired_updates_per_second=(k-at_nine['cursor'])/dt,elapsed_training_seconds=elapsed))
            if k in checkpoints:
                evaluate(path,agents,sampler,cfg,k)
            prev,prev_elapsed=k,elapsed
            print(f'{k}/{target} paired updates, {block_seconds:.3f}s/pair',flush=True)
    print(f'Both policies reached {target}.',flush=True)


def dispatch(args,out,settings):
    path=out/'public'
    cfg=settings['public']
    if args.command=='public-status':
        print(json.dumps(read(path/'status.json'),indent=2))
        return
    if args.command=='public-smoke':
        smoke(path,cfg)
        return
    if args.command=='public-eval':
        k=args.target or cfg['updates']
        checkpoint=args.checkpoint or path/'checkpoints'/f'step_{k:06d}.msgpack'
        blob=checkpoint.read_bytes()
        sampler,templates,ident=setup(path,cfg)
        agents,cursor,_,_=restore(blob,templates,ident)
        if cursor!=k:
            raise ValueError(f'Expected evaluation checkpoint {k}, found {cursor}')
        evaluate(path,agents,sampler,cfg,k)
        return
    target=args.target or cfg['updates']
    if not 0<target<=cfg['future_updates']:
        raise ValueError('Training target must be within the frozen benchmark budget')
    with (path/'.train.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (path/'smoke.json').exists():
            smoke(path,cfg)
        train(path,cfg,target,critic_encoding=args.critic_encoding,expect_cursor=args.expect_cursor)
