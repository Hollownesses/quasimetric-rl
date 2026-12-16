"""Original PointMaze actor and fixed bank. No evaluation draw enters training."""
from kernel import actor, rollout, ogbench, read, np, digest, audit_agent, BANK, tree_hash
from state import put, sampler, restore


def evaluate(agent,log,record,run,stopping,smoke=False):
    n=record['steps']
    dest=run/('smoke' if smoke else 'evaluations')/f'step_{n:07d}'
    dest.mkdir(exist_ok=True,parents=True)
    signature=dict(model=record['final'],bank=digest(BANK),step=n,smoke=smoke,temperature=0)
    assert tree_hash(agent.network.params)==signature['model']
    if (dest/'summary.json').exists():
        old=read(dest/'summary.json')
        assert old['signature']==signature
        return old
    backup=sampler()
    env=None
    try:
        cases=read(BANK)['cases']
        assert len(cases)==250
        if smoke:
            cases=cases[::50]
        partial=dest/'episodes.json'
        data=read(partial) if partial.exists() else dict(signature=signature,rows=[])
        rows=data['rows']
        assert data['signature']==signature and [r['case'] for r in rows]==[c['name'] for c in cases[:len(rows)]]
        act=actor(agent)
        env=ogbench.make_env_and_datasets('pointmaze-medium-navigate-v0',env_only=True)
        for c in cases[len(rows):]:
            row,trace=rollout(env,c,actor=act)
            a=trace['actions']
            row.update(task=c['task'],case=c['name'],action_abs=float(abs(a).mean()),
                       fraction_saturated=float((abs(a)>.999).mean()),tail_mean=a[-100:].mean(0))
            rows.append(row)
            if len(rows)%10==0 or len(rows)==len(cases) or stopping():
                put(partial,data)
            if stopping():
                raise InterruptedError('Resumable evaluation interrupted')
        tasks=[sum(r['success'] for r in rows if r['task']==t) for t in range(1,6)]
        stuck=sum(not r['success'] and r['max_last100_displacement']<.01 for r in rows)
        result=dict(rows=rows,successes=sum(tasks),tasks=tasks,stuck=stuck,
                    steps=float(np.mean([r['steps'] for r in rows])),bank=signature['bank'],model=record['final'])
        put(dest/('smoke.json' if smoke else 'all250.json'),result)
        assert len(rows)==len(cases)
        audit_agent(agent,record,log,dest,record['name'],n)
        diag=read(dest/'audit.json')
        assert diag['model']==record['final'] and diag['adam']['inf']==0 and diag['adam']['nan']==0
        score=dict(signature=signature,method=record['name'],step=n,episodes=len(rows),successes=sum(tasks),
                   rate=sum(tasks)/len(rows),tasks=tasks,mean_steps=result['steps'],stuck=stuck,
                   reversal=diag['real']['all']['reverse'],wall_reversal=diag['real']['wall']['reverse'],
                   actor_hit=diag['actor']['hit'],risk=diag['log']['risk'],batches=record['batches'])
        put(dest/'summary.json',score)
        print('evaluation',score,flush=True)
        return score
    finally:
        if env is not None:
            env.close()
        restore(backup)
