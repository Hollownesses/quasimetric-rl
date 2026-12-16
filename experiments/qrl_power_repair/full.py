"""Pair all episode outcomes and export a task-level comparison."""
from .collect import OUT,BASE,METHODS,read,collect,writecsv,np
import os
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/qrl_projected_mpl')
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, font_manager as fm
from pathlib import Path
import hashlib
import json


def check_archive():
    directory=BASE/'neural_feasible_readout_20261211_runs/pointmaze'
    model=read(directory/'original_qrl_10k_reuse.json')
    old=Path(model['checkpoint'])
    assert hashlib.sha256(old.read_bytes()).hexdigest()==model['sha256']
    back=read(old.parent/'flags.json')['agent']
    new=read(OUT/'qrl/s10000/model.json')['config']
    diff={k:[back.get(k),new.get(k)] for k in set(back)|set(new) if back.get(k)!=new.get(k)}
    assert diff=={'batch_size':[1024,256]}
    bank=read(directory/'evaluation_bank.json')['sha256']
    assert bank==read(OUT/'qrl/s10000/all250.json')['bank']
    prior=read(directory/'evaluation/original_qrl_10k/summary.json')
    early=read(BASE/'qrl_budget_transfer_20261213/pointmaze/seed0/qrl/result.json')
    rerun=read(OUT/'qrl/s01000/model.json')
    assert all(early[k]==rerun[k] for k in ('data_sha','initial','batches','final','config'))
    (OUT/'historical.json').write_text(json.dumps(dict(bank=bank,old_model_sha=model['sha256'],
        config_differences_old_new=diff,old_success=prior['overall_success'],old_tasks=prior['tasks'],
        early_qrl_reproduced=True),indent=2)+'\n')


def summarize():
    main=collect()
    d={m:read(OUT/m/'s10000/all250.json') for m in METHODS}
    rows={}
    table=[]
    for m in METHODS:
        item=d[m]
        anchor=read(OUT/m/'s10000/evaluation.json')
        extra=read(OUT/m/'s10000/extended.json')
        assert item['model']==anchor['model']==extra['model']
        assert item['bank']==anchor['bank']==extra['bank']==d['qrl']['bank']
        assert len(item['rows'])==250 and len({r['case'] for r in item['rows']})==250
        assert [r['case'] for r in item['rows']]==[r['case'] for r in d['qrl']['rows']]
        assert np.array_equal(np.asarray(item['tasks']),np.asarray(anchor['tasks'])+extra['tasks'])
        assert [r['task'] for r in item['rows']]==np.repeat(np.arange(1,6),50).tolist()
        rows[m]=np.array([r['success'] for r in item['rows']],bool)
        assert rows[m].sum()==item['successes']
        p=[r for r in main if r['method']==m and r['step']==10000][0]
        base=rows['qrl']
        record=dict(method=m,episodes=250,success=item['successes'],rate=item['successes']/250,
          first50=anchor['successes'],extra200=extra['successes'],
          **{f'task{i+1}':k for i,k in enumerate(item['tasks'])},
          won=(rows[m]&~base).sum(),lost=(~rows[m]&base).sum(),
          mean_steps=item['steps'],stuck=item['stuck'],hit=p['best'],reverse=p['all_reverse'],
          wall_reverse=p['wall_reverse'],other_reverse=p['other_reverse'],adam_nonfinite=p['adam_nonfinite'])
        table.append(record)
    writecsv(OUT/'full.csv',table)
    writecsv(OUT/'full_episodes.csv',[dict(case=r['case'],task=r['task'],**{m:int(rows[m][i]) for m in METHODS})
                          for i,r in enumerate(d['qrl']['rows'])])
    return table


def draw(table):
    for path in ('/System/Library/Fonts/STHeiti Medium.ttc','/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'):
        if Path(path).is_file():
            plt.rcParams['font.family']=fm.FontProperties(fname=path).get_name()
            break
    dark='#162d40'
    mid='#50687b'
    names={'qrl':'原始 QRL','log8':'原方案 p=8','log32':'原方案 p=32',
           'logcap32':'限制边价格','cap32':'限制边价格 + 原推远',
           'loglift32':'仅调整输入参数化','lift32':'三项共同调整'}
    fig,ax=plt.subplots(figsize=(12.6,5.6))
    fig.patch.set_facecolor('white')
    ax.set_axis_off()
    ax.set_xlim(0,1)
    ax.set_ylim(0,1)
    fig.subplots_adjust(top=.98,bottom=.01,left=.02,right=.98)
    ax.text(.015,.923,'PointMaze  ·  同预算 10,000 步的任务成功数',color=dark,fontsize=19)
    ax.text(.015,.855,'每项 50 个固定初态，种子 0。方格数字为成功数，颜色越深表示成功越多。右侧汇总全部 250 个回合。',color=mid,fontsize=11.5)
    ax.text(.015,.767,'训练版本',color=mid,fontsize=11.3)
    xs=.286+np.arange(5)*.087
    for j,x in enumerate(xs):
        ax.text(x,.767,f'任务 {j+1}',ha='center',color=mid,fontsize=11.3)
    ax.text(.733,.767,'总成功率',color=mid,fontsize=11.3)
    for i,r in enumerate(table):
        key=r['method']
        y=.691-i*.088
        ax.text(.015,y,names[key],color=dark,va='center',fontsize=12)
        for j,x in enumerate(xs):
            val=r[f'task{j+1}']
            tint=val/50
            col=tuple(((1.-tint)*np.array([239,245,247])+tint*np.array([0,110,101]))/255)
            ax.add_patch(plt.Rectangle((x-.040,y-.039),.080,.078,color=col,linewidth=0))
            ax.text(x,y,str(val),ha='center',va='center',color='white' if tint>.63 else dark,fontsize=12)
        ax.add_patch(plt.Rectangle((.732,y-.018),.16,.036,color='#eef3f5',linewidth=0))
        ax.add_patch(plt.Rectangle((.732,y-.018),.16*r['rate'],.036,color='#2e577f' if i==0 else '#168275',linewidth=0))
        ax.text(.906,y,f"{100*r['rate']:.1f}%",color=dark,va='center',fontsize=12)
    ax.text(.015,.045,'除前两行外，幂次均为 32。三项调整包括输入重参数化、限制边价格和恢复原 QRL 推远。',color=mid,fontsize=10)
    fig.savefig(OUT/'all250.png',dpi=165,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    check_archive()
    draw(summarize())
