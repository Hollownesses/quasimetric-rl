"""Policy outcomes and optimization traces, using only paired final results."""
from . import OUT
from .audit import run_path
from experiments.ar_qrl.common import read,np
from experiments.ar_qrl.figures import F,ink,teal,orange,soft,plt
from matplotlib.lines import Line2D

NAMES = {"pointmaze":"PointMaze","powderworld":"Powderworld"}
COLORS = {"ar":teal,"fixed":orange}


def figures(recs):
    fig,axes = plt.subplots(1,2,figsize=(12.5,4.9))
    fig.subplots_adjust(left=.107,right=.95,bottom=.21,top=.69,wspace=.37)
    fig.text(.043,.89,"同一校准池上的策略对照",fontsize=21,fontproperties=F)
    fig.text(.043,.798,"每项任务 10 个配对回合。条长表示成功次数，AR 与固定组的唯一区别是局部约束的权重。",fontsize=11,color=soft,fontproperties=F)
    for ax,rec in zip(axes,recs):
        y = np.arange(5)
        for m,delta in (("ar",-.18),("fixed",.18)):
            data = rec["scores"][m]
            counts = data["by_task"]
            ax.barh(y+delta,counts,color=COLORS[m],height=.29)
            for x,z in zip(counts,y+delta):
                ax.text(x+.11,z,str(x),va="center",ha="left",color=COLORS[m],fontsize=10)
        ax.set_xlim(-.1,10.9)
        ax.set_xticks(range(0,11,2))
        ax.set_yticks(y,["任务 "+str(i+1) for i in y],fontproperties=F)
        ax.invert_yaxis()
        ax.grid(axis="x",color="#e0e7e8")
        ax.set_title(NAMES[rec["env"]],loc="left",fontsize=14,pad=9)
        pair = rec["pairs"]["fixed"]
        ax.set_title(f'新增 {pair["gained"]}    丢失 {pair["lost"]}',loc="right",fontproperties=F,fontsize=11,pad=10,color=soft)
    for x,m,name in ((.12,"ar","自适应加权"),(.34,"fixed","固定权重")):
        fig.add_artist(Line2D([x,x+.025],[.08,.08],transform=fig.transFigure,lw=6,color=COLORS[m]))
        fig.text(x+.035,.08,name,va="center",fontsize=11,fontproperties=F)
    fig.text(.6,.079,"3000 次 Adam 更新    |    每环境一个训练种子",fontproperties=F,fontsize=10,va="center",color=soft)
    fig.savefig(OUT/"paired.png",dpi=145)
    plt.close(fig)
    fig,axes = plt.subplots(2,2,figsize=(12.5,7.1),sharex=True)
    fig.subplots_adjust(top=.77,left=.105,right=.955,bottom=.14,hspace=.21,wspace=.26)
    fig.text(.043,.918,"校准尺度与局部梯度的有效样本量",fontproperties=F,fontsize=21)
    fig.text(.043,.857,"每点为最多 50 步均值。浅色范围表示这一段中尺度的最小值和最大值。",fontproperties=F,fontsize=11,color=soft)
    for x,m,n in ((.68,"ar","自适应加权"),(.84,"fixed","固定权重")):
        fig.add_artist(Line2D([x,x+.02],[.87,.87],transform=fig.transFigure,lw=4,color=COLORS[m]))
        fig.text(x+.029,.87,n,va="center",fontproperties=F,fontsize=11)
    for j,rec in enumerate(recs):
        env = rec["env"]
        top,bot = axes[:,j]
        top.set_title(NAMES[env],fontsize=13,loc="left")
        top.set_ylabel("校准尺度",fontproperties=F,fontsize=11)
        bot.set_ylabel("有效样本量",fontproperties=F,fontsize=11)
        for m in ("fixed","ar"):
            trace = read(run_path(OUT,env,m)/"checkpoint.json")["history"]
            trace = [p for p in trace if p["step"]>50]
            x = np.array([p["step"] for p in trace])
            lo,hi = np.array([p["scale_range"] for p in trace]).T
            top.fill_between(x,lo,hi,alpha=.13,color=COLORS[m])
            for ax,key in ((top,"value/scale"),(bot,"pull_ess")):
                ax.plot(x,[p["metrics"][key] for p in trace],lw=1.7,color=COLORS[m])
                ax.set_xlim(0,3000)
                ax.grid(axis="y",color="#e0e7e8")
        for ax in (top,bot):
            ax.set_ylim(0,1.05*ax.dataLim.ymax)
    fig.text(.043,.044,"横轴为训练步数。有效样本量按 1 / Σ r² 计算，r 是样本池中按权重乘违反量归一化后的概率。",fontproperties=F,fontsize=10,color=soft)
    fig.savefig(OUT/"training.png",dpi=145)
    plt.close(fig)
