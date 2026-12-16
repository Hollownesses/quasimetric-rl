"""PointMaze comparison figure generated solely from saved measurements."""
import os
os.environ.setdefault("MPLCONFIGDIR","/private/tmp/qrl_projected_mpl")
from .collect import OUT, read, collect, Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, font_manager as fm
from matplotlib.ticker import PercentFormatter


def main():
    rows=collect()
    for font in ('/System/Library/Fonts/STHeiti Medium.ttc','/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'):
        if Path(font).is_file():
            plt.rcParams['font.family']=fm.FontProperties(fname=font).get_name()
            break
    dark='#152e45'
    muted='#536981'
    colors={'qrl':'#274d82','log8':'#747f8b','log32':'#b04728','logcap32':'#9763ad','cap32':'#007766'}
    labels={'qrl':'原 QRL','log8':'原方案 p=8','log32':'直接改为 p=32',
            'logcap32':'限价 + 对数推远','cap32':'限价 + 原 QRL 推远'}
    plt.rcParams.update({'axes.unicode_minus':False,'font.size':11,'text.color':dark,
                         'axes.labelcolor':dark,'xtick.color':muted,'ytick.color':dark})
    fig,(panel,adam)=plt.subplots(1,2,figsize=(13,5.7),gridspec_kw={'width_ratios':[1.6,1.]})
    fig.subplots_adjust(left=.068,right=.968,top=.75,bottom=.245,wspace=.25)
    fig.text(.033,.907,'PointMaze  ·  策略成功数与 Adam 二阶矩溢出',fontsize=19)
    fig.text(.033,.827,'种子 0，批量 256，同一组初态。每次评估含 5 个任务，每个任务 10 回合。',fontsize=11.5,color=muted)
    for ax in (panel,adam):
        ax.set_axisbelow(True)
        ax.set_xticks([1,3,5,7.5,10],['1k','3k','5k','7.5k','10k'])
        ax.tick_params(length=0,pad=6)
        ax.grid(axis='y',color='#dae3ec',lw=.8)
        ax.set_xlim(.4,10.7)
        for s in ax.spines.values():
            s.set_visible(False)
    panel.set_ylabel('成功回合数')
    panel.set_ylim(-2,51)
    panel.set_yticks([0,10,20,30,40,50])
    adam.set_ylim(-.04,1.)
    adam.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    adam.set_ylabel('critic 中二阶矩溢出的参数比例')
    for key in colors:
        sub=[r for r in rows if r['method']==key]
        if not sub:
            continue
        x=[r['step']/1000 for r in sub]
        y=[r['success'] for r in sub]
        panel.plot(x,y,color=colors[key],marker='o',lw=2.1,ms=6,ls='none' if key=='log8' else '-',
                   label=labels[key],zorder=3 if key!='log8' else 5)
        if key=='log32':
            frac=[r['adam_nonfinite']/792577 for r in sub]
            adam.fill_between(x,frac,color='#f7e3db',alpha=.88)
            adam.plot(x,frac,color=colors[key],marker='o',lw=2.1)
            for a,b in zip(x,frac):
                adam.text(a,b+.04,f'{b:.1%}',ha='center',fontsize=10,color=colors[key])
        if key=='cap32':
            assert all(r['adam_nonfinite']==0 for r in sub)
            adam.plot(x,[0.]*len(x),color=colors[key],marker='o',lw=2.1)
    adam.text(1,.08,'两种限价版本均为 0%',color=colors['cap32'],fontsize=11)
    panel.legend(frameon=False,ncol=5,loc='upper left',bbox_to_anchor=(0.025,.163),bbox_transform=fig.transFigure,
                 borderaxespad=0.,columnspacing=1.5,handletextpad=.5)
    fig.text(.035,.042,'横轴为 Adam 更新次数。p=8 仅绘制已保存的 1k 和 10k 评估。连线只连接已测检查点。',color=muted,fontsize=10)
    fig.savefig(OUT/'pointmaze.png',dpi=165,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    main()
