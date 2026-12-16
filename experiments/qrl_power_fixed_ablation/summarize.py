"""Audit the complete 2x2 experiment using the shared draws and original test bank."""
import hashlib
import json
import struct
from pathlib import Path
from statistics import mean

HERE=Path(__file__).resolve().parent
ROOT=HERE/'run'
NAMES=('adam','pc','guard','both')
POINTS=(10000,30000,50000,100000)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checkpoint(n):
    return ROOT/'checkpoints'/f'step_{n:07d}'


def dynamics(t):
    out={}
    for name in NAMES:
        u=[j['arms'][name] for j in t]
        out[name]={k:(sum(row[k] for row in u) if k.endswith('_nonpositive')
                      else mean(row[k] for row in u))
                   for k in u[0]}
    return out


def score(n,bank,ref):
    meta=read(checkpoint(n)/'model.json')
    data={}
    cases={}
    for name in NAMES:
        path=ROOT/name/'evaluations'/f'step_{n:07d}'
        s=read(path/'summary.json')
        e=read(path/'all250.json')
        assert s['signature']==dict(bank=ref,model=meta['models'][name]['final'],step=n,
                                    temperature=0,smoke=False)
        assert s['batches']==meta['batches'] and s['method']==name
        rows=e['rows']
        assert e['bank']==ref and e['model']==meta['models'][name]['final']
        assert len(rows)==s['episodes']==len(bank)==250
        assert all((r['case'],r['task'])==(c['name'],c['task']) for r,c in zip(rows,bank))
        assert s['tasks']==[sum(r['success'] for r in rows if r['task']==j) for j in range(1,6)]
        assert s['successes']==sum(s['tasks']) and s['rate']==s['successes']/250
        cases[name]=[bool(x['success']) for x in rows]
        d={k:s[k] for k in ('tasks','rate','successes','stuck','risk','reversal','wall_reversal',
                            'actor_hit','mean_steps')}
        d['stuck_by_task']=[sum(r['task']==j and not r['success'] and
                                r['max_last100_displacement']<.01 for r in rows) for j in range(1,6)]
        assert d['stuck']==sum(d['stuck_by_task'])
        d['won_vs_adam']=sum(a and not b for a,b in zip(cases[name],cases['adam']))
        d['lost_vs_adam']=sum(b and not a for a,b in zip(cases[name],cases['adam']))
        data[name]=d
    a,p,g,b=[data[k]['successes'] for k in NAMES]
    effects=dict(pc_off_guard=(p-a)*.4,pc_on_guard=(b-g)*.4,
                 guard_off_pc=(g-a)*.4,guard_on_pc=(b-p)*.4,
                 pc_mean=(p-a+b-g)*.2,guard_mean=(g-a+b-p)*.2,interaction=(b-g-p+a)*.4)
    return dict(step=n,arms=data,effects_pp=effects)


def collect():
    ident=read(ROOT/'config.json')
    assert read(ROOT/'replay.json')['exact']
    assert ident['arms']==dict(adam=[False,False],pc=[True,False],
                               guard=[False,True],both=[True,True])
    for name,h in ident['scripts'].items():
        assert sha(HERE/name)==h,name
    cfg=read(HERE/'schedule.json')
    assert sha(HERE/'schedule.f32')==cfg['digest']==ident['schedule']
    bank=read(HERE/'bundle/paired_cases.json')['cases']
    assert sha(HERE/'bundle/paired_cases.json')==ident['bank']
    sched=list(struct.iter_unpack('<ff',(HERE/'schedule.f32').read_bytes()))
    assert len(sched)==100000 and ident['seed']==13 and ident['batch']==256
    trace=read(checkpoint(100000)/'trace.json')
    assert [j['step'] for j in trace]==list(range(100,100001,100))
    for i,r in enumerate(trace):
        window=sched[100*i:100*i+100]
        assert abs(1+mean(k[0] for k in window)-r['mean_p']) < 1e-6
        assert window[-1][1]==r['K']
    for row in cfg['audits']:
        n=row['step']
        item=read(checkpoint(n)/'model.json')
        assert item['identity']==ident and item['batches']==row['batches']==trace[n//100-1]['batches']
        assert all(x['batches']==item['batches'] for x in item['models'].values())
    assert len(cfg['audits'])==21 and read(ROOT/'trained.json')['final_state_checked']
    scores=[score(n,bank,ident['bank']) for n in POINTS]
    assert all((ROOT/f'{k}.exit').read_text().strip()=='0' for k in ['train','score'])
    return dict(config=ident,matched_draw_checks=21,replayed_step=3001,
                schedule_mean_p=cfg['mean_p'],scores=scores,optimizer=dynamics(trace),
                last10k=dynamics(trace[-100:]))


if __name__=='__main__':
    print(json.dumps(collect(),allow_nan=False))
