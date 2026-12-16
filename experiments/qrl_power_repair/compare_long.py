"""Score the 5k lift32 milestones, matching only equally trained archived QRL models."""
import csv
import fcntl
import json
import os
import time
from .train import ROOT, OUT, Log, QRLAgent, digest, tree_hash, read, save, jax
from .assess import BANK, actor, episodes, restore
from .probe import audit_agent
from experiments.neural_feasible_readout.evaluate import QRL_ARCHIVE
from utils.flax_utils import restore_agent

LIFT=OUT/'lift32'
RUN=LIFT/'long100k'
# Use the local checkpoint archive from the fixed-bank 10k comparison.
# The other checkout also contains cloud-only placeholders for three epochs.
ARCHIVE=QRL_ARCHIVE
PREVIOUS=ROOT/'results/neural_feasible_readout_20261211_runs/pointmaze'
STEPS=range(10000,100001,5000)
STATUS=RUN/'evaluation_status.json'


def status(phase,step,**kwargs):
    save(STATUS,dict(pid=os.getpid(),phase=phase,step=step,target=100000,**kwargs))


def previous_evaluation(model_sha,bank_sha):
    # The archived 10k model has already been replayed on this very bank.
    assert read(PREVIOUS/'original_qrl_10k_reuse.json')['sha256']==model_sha
    bank=read(PREVIOUS/'evaluation_bank.json')
    assert bank['sha256']==bank_sha and bank['temperature']==0
    result=read(PREVIOUS/'evaluation/original_qrl_10k/summary.json')
    rows=[dict(r,case=r['name']) for r in result['records']]
    tasks=[sum(r['success'] for r in rows if r['task']==i) for i in range(1,6)]
    stuck=sum(not r['success'] and r['max_last100_displacement']<.01 for r in rows)
    return dict(rows=rows,tasks=tasks,successes=sum(tasks),steps=result['mean_steps'],
                stuck=stuck,bank=bank_sha,source='existing fixed-bank replay')


def score(step,kind,template,log,bank,bank_sha,archive_sha):
    key=f's{step:05d}'
    is_old=kind=='official'
    dest=(RUN/'official' if is_old else LIFT)/key
    dest.mkdir(parents=True,exist_ok=True)
    if is_old:
        path=ARCHIVE/f'params_{step}.pkl'
        assert digest(path)==archive_sha
        a=jax.device_put(restore_agent(template,str(ARCHIVE),step))
        meta=dict(final=tree_hash(a.network.params),checkpoint=str(path),sha256=archive_sha,
                  steps=step,seed=0,batch_size=1024,training_updates_here=0)
        save(dest/'model.json',meta)
    else:
        a,meta,_=restore('lift32',step)
        assert meta['config']['batch_size']==256 and meta['seed']==0
        assert read(dest/'adam.json')['total']==0
    assert int(a.network.opt_state[0].count)==step
    result_path=dest/'all250.json'
    if not result_path.exists():
        if is_old and step==10000:
            result=previous_evaluation(archive_sha,bank_sha)
        else:
            result=episodes(actor(a),bank)
        save(result_path,dict(**result,model=meta['final']))
    out=read(result_path)
    assert out['model']==meta['final'] and out['bank']==bank_sha
    assert [r['case'] for r in out['rows']]==[r['name'] for r in bank]
    assert sum(r['success'] for r in out['rows'])==out['successes']==sum(out['tasks'])
    if not (dest/'audit.json').is_file():
        audit_agent(a,meta,log,dest,kind,step)
    audit=read(dest/'audit.json')
    assert audit['model']==meta['final'] and audit['step']==step
    values=dict(successes=out['successes'],rate=out['successes']/250,steps=out['steps'],
                stuck=out['stuck'],critic_hit=audit['real']['hit'],actor_hit=audit['actor']['hit'],
                reversal=audit['real']['all']['reverse'],wall_reversal=audit['real']['wall']['reverse'],
                mean_distance=audit['log']['mean_D'],edge_risk=audit['log']['risk'],
                **{f'task{i}':v for i,v in enumerate(out['tasks'],1)})
    print(kind,step,out['successes'],'/250',out['tasks'],flush=True)
    return values,out['rows']


def publish(records):
    file=RUN/'comparison.csv'
    tmp=file.with_suffix('.partial')
    with tmp.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    tmp.replace(file)
    lines=['# PointMaze 固定初态对比','',
           '种子 0，每组 250 回合，五个任务各 50 回合，温度为零。lift32 每批 256，历史官方 QRL 每批 1,024。'
           '同一步数的采样总量不同。空缺表示历史归档没有保存该步的模型。','',
           '| 更新步数 | lift32 成功 | 原 QRL 成功 | lift32 任务 3 | 原 QRL 任务 3 | 新增成功 | 新增失败 |',
           '|---:|---:|---:|---:|---:|---:|---:|']
    for r in records:
        pair=r['paired']
        hist=f"{r['qrl_successes']}/250" if pair else '—'
        task=f"{r['qrl_task3']}/50" if pair else '—'
        lines.append(f"| {r['step']:,} | {r['lift32_successes']}/250 | {hist} | {r['lift32_task3']}/50 | "
                     f"{task} | {r['gained'] if pair else '—'} | {r['lost'] if pair else '—'} |")
    lines+=['','[完整指标及逐检查点的反序率](comparison.csv) · [评估进度](evaluation_status.json)']
    temp=RUN/'comparison.md.part'
    temp.write_text('\n'.join(lines)+'\n')
    temp.replace(RUN/'comparison.md')


def run():
    status('checking_archive',10000)
    bank=read(BANK)['cases']
    bank_sha=digest(BANK)
    assert len(bank)==250 and len({r['name'] for r in bank})==250
    assert [r['task'] for r in bank]==[t for t in range(1,6) for _ in range(50)]
    log=Log('pointmaze')
    flags=read(ARCHIVE/'flags.json')
    cfg=dict(log.h,batch_size=1024)
    assert flags['agent']==json.loads(json.dumps(cfg))
    assert flags['seed']==0 and flags['env_name']=='pointmaze-medium-navigate-v0'
    assert log.data_sha==read(LIFT/'s10000/model.json')['data_sha']
    paths={s:ARCHIVE/f'params_{s}.pkl' for s in STEPS}
    checksums={s:digest(p) for s,p in paths.items() if p.exists()}
    assert all(s in checksums for s in range(10000,100001,10000))
    template=QRLAgent.create(0,log.obs[:1],log.actions[:1].copy(),cfg)
    save(RUN/'protocol.json',dict(bank=bank_sha,official_directory=str(ARCHIVE),
         official_checkpoints=checksums,steps=list(STEPS),seed=0,temperature=0,episodes=250,
         lift_batch=256,qrl_batch=1024,official_updates_here=0,source_commit='29ddd492587ebb31aa7308e6ac8239c6f5949d04'))
    records=[]
    for step in STEPS:
        status('awaiting_checkpoint',step,completed=[r['step'] for r in records])
        folder=LIFT/f's{step:05d}'
        while not all((folder/file).is_file() for file in ('model.json','adam.json','raw.msgpack','state.msgpack')):
            time.sleep(15)
        status('evaluating_lift32',step)
        left,rows=score(step,'lift32',template,log,bank,bank_sha,None)
        paired=step in checksums
        right={}
        gained=lost=None
        if paired:
            status('evaluating_archived_qrl',step)
            right,others=score(step,'official',template,log,bank,bank_sha,checksums[step])
            gained=sum(a['success'] and not b['success'] for a,b in zip(rows,others))
            lost=sum(b['success'] and not a['success'] for a,b in zip(rows,others))
            assert gained-lost==left['successes']-right['successes']
        records.append(dict(step=step,paired=paired,lift32_batch=256,qrl_batch=1024 if paired else None,
            gained=gained,lost=lost,**{'lift32_'+k:v for k,v in left.items()},
            **{'qrl_'+k:right.get(k) for k in left}))
        publish(records)
    status('completed',100000,completed=[r['step'] for r in records])


if __name__=='__main__':
    RUN.mkdir(exist_ok=True,parents=True)
    with (RUN/'.evaluation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            run()
        except Exception as exc:
            status('failed',read(STATUS)['step'] if STATUS.exists() else 0,error=repr(exc))
            raise
