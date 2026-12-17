"""Plots of held-out outcomes and mechanism tests. No training decisions from charts."""
from . import OUT
from .summarize import NAMES, OLD
from experiments.ar_qrl.figures import plt,F,ink,soft,np,read
from matplotlib.ticker import PercentFormatter

C={"qrl":"#647383","fixed":"#1D639F","ar":"#CF7134","cvar":"#008375"}


def style(ax):
    ax.set_facecolor("#f8fafb")
    ax.grid(axis="y",color="#DDE5EC",linewidth=.7)
    ax.tick_params(labelsize=10,pad=5)


def graph():
    fig,(left,right)=plt.subplots(1,2,figsize=(12.5,4.9))
    fig.subplots_adjust(left=.08,right=.96,bottom=.2,top=.71,wspace=.23)
    fig.text(.045,.895,"流量估计误差与长路径分支选择",fontsize=20,fontproperties=F)
    fig.text(.045,.818,"左图每 100 步重算一次精确流量。右图来自 3 个神经网络初始化，分差为正时选择成本更低的分支。",fontsize=11,color=soft,fontproperties=F)
    for ax in (left,right):
        style(ax)
    for k,name,c in [("rare","六节点稀有边","#87538D"),("long","256 节点长路径",C["ar"])]:
        trace=read(OUT/"graphs"/k/"ar/end.json")["trace"]
        left.plot([x["step"] for x in trace],[x["tv"] for x in trace],lw=1.8,label=name,color=c)
    left.set_yscale("log")
    left.set_ylim(1.e-7,1.)
    left.legend(frameon=False,loc="center right",prop=F)
    left.set_title("旧 AR 的流量估计偏差（总变差距离）",fontproperties=F,fontsize=13,pad=10,loc="left")
    left.set_xlabel("训练步数",fontproperties=F)
    left.set_xticks([0,3000,6000,9000,12000,15000])
    x=np.arange(3)
    for i,m in enumerate(("ar","cvar")):
        d=[]
        for seed in [2001,2004,2005]:
            path="long" if seed==2001 else f"replicas/{seed}"
            root=OUT if m=="cvar" else OLD
            d.append(read(root/"graphs"/path/m/"end.json")["margin"])
        xx=x+(.18 if i else -.18)
        right.bar(xx,d,width=.32,label=NAMES[m],color=C[m])
        for a,b in zip(xx,d):
            right.text(a,b+.008,f"{b:.3f}",ha="center",color=ink,fontsize=10)
    right.set_title("长路径末点动作分差",fontproperties=F,fontsize=13,pad=10,loc="left")
    right.legend(frameon=False,loc="upper left",prop=F)
    right.set_xticks(x,["2001","2004","2005"])
    right.set_xlabel("初始化种子",fontproperties=F)
    right.set_ylim(0,.5)
    fig.text(.045,.038,"固定权重组三个分差均为负。两种加权方法的末点分差均为正，真实动作成本差为 2。",fontproperties=F,fontsize=10,color=soft)
    fig.savefig(OUT/"graphs.png",dpi=145)
    plt.close(fig)


def pointmaze():
    d=read(OUT/"audit_10000.json")["groups"]
    fig,axs=plt.subplots(1,3,figsize=(13.,5.4))
    fig.subplots_adjust(left=.119,right=.964,bottom=.24,top=.68,wspace=.4)
    fig.text(.044,.889,"PointMaze 同一起点上的闭环表现与动作排序",fontproperties=F,fontsize=20)
    fig.text(.044,.801,"每组训练 1 万步，使用同一训练种子。策略执行 250 个真实回合，候选诊断单独使用每个初态的 121 个动作。",fontproperties=F,fontsize=11,color=soft)
    for i,(ax,heading,values) in enumerate(zip(axs,("策略成功率","绕墙动作反序率","执行策略的候选命中率"),
            ([d[m]["overall"]["successes"]/250 for m in NAMES],
             [d[m]["real"]["wall"] for m in NAMES],[d[m]["actor"]["hit"] for m in NAMES]))):
        style(ax)
        ax.grid(False)
        ax.grid(axis="x",color="#DDE5EC",lw=.65)
        ax.set_title(heading,fontproperties=F,fontsize=13,loc="left",pad=11)
        y=np.arange(4)
        ax.barh(y,values,height=.5,color=list(C.values()))
        ax.set_yticks(y,list(NAMES.values()) if i==0 else [""]*4,fontproperties=F)
        ax.invert_yaxis()
        ax.set_xlim(0,1.08)
        ax.set_xticks([0,.25,.5,.75,1])
        ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        for j,x in enumerate(values):
            ax.text(x+.017,j,f"{100*x:.1f}%",ha="left",va="center",fontsize=10,color=ink)
    fig.text(.044,.095,"中图越低越好，其余两图越高越好。候选命中率按与连续动作最近的离散候选计分。",fontproperties=F,fontsize=10,color=soft)
    fig.savefig(OUT/"pointmaze.png",dpi=140)
    plt.close(fig)


if __name__=="__main__":
    graph()
    if (OUT/"audit_10000.json").exists():
        pointmaze()
