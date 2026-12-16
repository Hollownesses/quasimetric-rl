"""Launch independent, resumable PointMaze workers and collect paired terminal evaluations."""
import csv
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

from experiments.qrl_budget_transfer.common import ROOT,read,save,digest

RUN=ROOT/'results/qrl_power_adaptive_20261214/pointmaze10k'
PRIOR=ROOT/'results/qrl_power_repair_20261213'
PILOT=RUN.parent/'pointmaze'
NEW=('damped','adaptive','fixed13','schedule')
ARCHIVED=('lift32','qrl')
TARGET=10000
MILESTONES=(1000,3000,5000,7500,10000)
MODULE='experiments.qrl_power_adaptive.pointmaze10k'


def source(name):
    return (PRIOR if name in ARCHIVED else RUN)/name/'s10000'


def paired(name,ref,baseline):
    folder=source(name)
    m=read(folder/'model.json')
    a=read(folder/'audit.json')
    r=read(folder/'all250.json')
    assert m['steps']==TARGET and m['seed']==0 and m['config']['batch_size']==256
    assert m['initial']==(ref['raw_initial'] if name=='qrl' else ref['initial'])
    for key in ('data_sha','config','batches'):
        assert m[key]==ref[key],key
    assert r['model']==a['model']==m['final'] and r['bank']==baseline['bank']
    assert len(r['rows'])==250 and [x['case'] for x in r['rows']]==[x['case'] for x in baseline['rows']]
    assert len({x['case'] for x in r['rows']})==250
    assert sum(bool(x['success']) for x in r['rows'])==r['successes']==sum(r['tasks'])
    assert read(folder/'adam.json')['total']==0
    return r,dict(name=name,phase='reused' if name in ARCHIVED else 'completed',step=TARGET,
                  successes=r['successes'],rate=r['successes']/250,steps=r['steps'],stuck=r['stuck'],
                  reversal=a['real']['all']['reverse'],wall_reversal=a['real']['wall']['reverse'],
                  actor_hit=a['actor']['hit'],risk=a['log']['risk'],
                  **{f'task{i}':z for i,z in enumerate(r['tasks'],1)})


def refresh():
    RUN.mkdir(exist_ok=True,parents=True)
    with (RUN/'compare.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        ref=read(source('lift32')/'model.json')
        base=read(source('lift32')/'all250.json')
        rows={}
        data={}
        for name in (*NEW,*ARCHIVED):
            progress=RUN/name/'progress.json'
            state=read(progress) if progress.exists() else {}
            if name in ARCHIVED or state.get('phase')=='completed':
                data[name],rows[name]=paired(name,ref,base)
            else:
                rows[name]=dict(name=name,phase=state.get('phase','pending'),step=state.get('step',0))
        pairs=[]
        for left in data:
            for right in data:
                if left==right:
                    continue
                x,y=data[left],data[right]
                gained=sum(a['success'] and not b['success'] for a,b in zip(x['rows'],y['rows']))
                lost=sum(b['success'] and not a['success'] for a,b in zip(x['rows'],y['rows']))
                pairs.append(dict(left=left,right=right,gained=gained,lost=lost,
                                  delta_percentage_points=(gained-lost)*100/250))
        lines=['# PointMaze 一万步对照','',
               '同一训练种子 0，每批 256 条，固定初态 250 个，每个任务 50 个。训练中行按进度更新，评估完成后显示末点结果。','',
               '| 方法 | 状态 | 更新步数 | 成功数 | 成功率 | 各任务成功数 |',
               '|---|---|---:|---:|---:|---|']
        for n,r in rows.items():
            detail='— | — | —'
            if n in data:
                detail=f"{r['successes']}/250 | {r['rate']:.1%} | "+' / '.join(map(str,data[n]['tasks']))
            lines.append(f"| {n} | {r['phase']} | {r['step']:,} | {detail} |")
        lines+=['','## 配对增减','',
                '相同初态下，左侧模型相对右侧模型新增与丢失的成功回合数。','',
                '| 左 | 右 | 新增 | 丢失 | 成功率差（百分点） |','|---|---|---:|---:|---:|']
        for p in pairs:
            if p['left'] in ('damped','adaptive') and not (p['left']=='adaptive' and p['right']=='damped'):
                lines.append('| {left} | {right} | {gained} | {lost} | {delta_percentage_points:+.1f} |'.format(**p))
        lines+=['','[逐项指标](comparison.csv) · [全部配对](pairs.json) · [实验设计](README.md)']
        save(RUN/'pairs.json',pairs)
        fields=['name','phase','step','successes','rate','steps','stuck','reversal',
                'wall_reversal','actor_hit','risk',*[f'task{i}' for i in range(1,6)]]
        with (RUN/'comparison.csv.tmp').open('w',newline='') as f:
            writer=csv.DictWriter(f,fields)
            writer.writeheader()
            writer.writerows(rows.values())
        (RUN/'comparison.csv.tmp').replace(RUN/'comparison.csv')
        (RUN/'comparison.md.tmp').write_text('\n'.join(lines)+'\n')
        (RUN/'comparison.md.tmp').replace(RUN/'comparison.md')


def preflight():
    ref=read(source('lift32')/'model.json')
    for name in ARCHIVED:
        f=source(name)
        assert digest(f/'state.msgpack')==read(f/'model.json')['sha256']
    f=PILOT/'s01000'
    old=read(f/'model.json')
    assert old['steps']==1000 and old['initial']==ref['initial'] and old['config']==ref['config']
    assert old['batches']==read(PRIOR/'lift32/s01000/model.json')['batches']
    assert old['raw_sha']==digest(f/'raw.msgpack')
    assert old['source']==digest(Path(__file__).with_name('pointmaze.py'))
    assert old['controller_sha']==digest(Path(__file__).with_name('controller.py'))
    assert read(f/'controller.json')['steps']==1000
    assert read(f/'adam.json')['total']==0
    plan=dict(environment='pointmaze-medium-navigate-v0',steps=TARGET,seed=0,batch_size=256,
              data=ref['data_sha'],config=ref['config'],batches=ref['batches'],pilot=old['final'],
              effective_initial=ref['initial'],raw_initial=ref['raw_initial'],
              bank=read(source('lift32')/'all250.json')['bank'],temperature=0,episodes=250,
              preset='t=1..10000, p=2+11*min((t-1)/999,1), K=2**(p-1)',
              fixed13=dict(p=13,K=4096),archived={n:str(source(n).relative_to(ROOT)) for n in ARCHIVED},
              new=list(NEW),milestones=list(MILESTONES))
    dest=RUN/'protocol.json'
    if dest.exists():
        assert read(dest)==plan
    else:
        save(dest,plan)
    refresh()


def active(pid):
    try:
        os.kill(pid,0)
        return True
    except ProcessLookupError:
        return False


def launch():
    RUN.mkdir(exist_ok=True,parents=True)
    with (RUN/'launch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        preflight()
        env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',JAX_PLATFORMS='cpu',OMP_NUM_THREADS='1',
                 VECLIB_MAXIMUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MPLCONFIGDIR='/private/tmp/qrl_projected_mpl')
        for name in NEW:
            folder=RUN/name
            folder.mkdir(exist_ok=True)
            path=folder/'process.json'
            if (folder/'progress.json').exists() and read(folder/'progress.json')['phase']=='completed':
                continue
            if path.exists() and active(read(path)['pid']):
                print(name,'already running',read(path)['pid'])
                continue
            command=[sys.executable,'-B','-u','-m',MODULE,name]
            with (folder/'train.log').open('ab') as log:
                job=subprocess.Popen(command,env=env,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,
                                     stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
            save(path,dict(pid=job.pid,cmd=command,started=time.time()))
            print(name,job.pid,flush=True)


if __name__=='__main__':
    action=sys.argv[1] if len(sys.argv)>1 else 'status'
    if action=='launch':
        launch()
    elif action=='check':
        preflight()
    elif action=='status':
        refresh()
        print((RUN/'comparison.md').read_text())
    else:
        raise SystemExit('choose check, launch or status')
