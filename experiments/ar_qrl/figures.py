"""Summary panels use the recorded evaluation episodes, never checkpoint selection."""
from .common import np, read, OUT
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.colors import LinearSegmentedColormap

F = FontProperties(fname="/System/Library/Fonts/STHeiti Medium.ttc")
ink,soft,teal,orange = "#172e42","#526a7c","#057969","#b05b22"
labels = ("QRL","L4","固定权重校准","AR-QRL")
modes = ("qrl","l4","fixed","ar")
plt.rcParams.update({"figure.facecolor":"#f8fafb","text.color":ink,"axes.labelcolor":ink,
    "axes.edgecolor":"#d2dfe5","axes.spines.right":False,"axes.spines.top":False,
    "axes.spines.left":False,"axes.spines.bottom":False,"axes.axisbelow":True,
    "xtick.color":soft,"ytick.color":soft,"xtick.major.size":0,"ytick.major.size":0})


def graph_plot():
    fig,ax = plt.subplots(figsize=(11.5,5.2))
    fig.subplots_adjust(left=.077,right=.87,top=.76,bottom=.195)
    fig.text(.05,.89,"长路径上的动作分差",fontsize=21,fontproperties=F)
    fig.text(.05,.812,"256 个状态，3 个初始化。细线为单次训练，粗线为均值。分差大于 0 时选择 127 步的短路。",fontsize=11,fontproperties=F,color=soft)
    for mode,col,name in (("ar",teal,"AR-QRL"),("fixed",orange,"固定权重校准")):
        vals = []
        for seed in (2001,2004,2005):
            root = OUT/"graphs"
            folder = root/"long" if seed==2001 else root/"replicas"/str(seed)
            r = read(folder/mode/"end.json")["trace"]
            x,y = np.array([(z["step"],z["calibrated"]) for z in r]).T
            vals.append(y)
            ax.plot(x,y,color=col,lw=.75,alpha=.38)
        avg = np.mean(vals,axis=0)
        ax.plot(x,avg,lw=2,color=col)
        ax.text(15200,avg[-1],name+"\n%+.3f"%avg[-1],va="center",fontproperties=F,color=col,fontsize=11)
    ax.axhline(0,color=soft,lw=.95)
    ax.axhline(2,color=soft,lw=.9,ls="--")
    ax.text(15200,2,"真实分差 +2",va="center",color=soft,fontproperties=F)
    ax.set_xlim(0,15000)
    ax.set_ylim(min(-2.3,ax.get_ylim()[0]),2.36)
    ax.set_xticks(np.arange(0,15001,2500))
    ax.grid(axis="y",color="#dae5e8")
    fig.text(.05,.055,"横轴为 Adam 更新步数。纵轴为校正统一尺度后的长路首步评分减短路首步评分。",fontproperties=F,fontsize=10,color=soft)
    fig.savefig(OUT/"long.png",dpi=150)
    plt.close(fig)


def policy_plot(verified):
    fig,axes = plt.subplots(1,2,figsize=(12.5,4.65))
    fig.subplots_adjust(left=.125,right=.94,bottom=.23,top=.66,wspace=.44)
    fig.text(.043,.883,"3000 步后各任务成功次数",fontsize=21,fontproperties=F)
    fig.text(.043,.796,"每格 10 个配对回合，右侧为总数。两种环境各使用一个训练种子，颜色深浅表示成功次数。",fontproperties=F,fontsize=11,color=soft)
    cmap = LinearSegmentedColormap.from_list("freq",["#eaf0f2","#8ed4c4",teal])
    for ax,env,n in zip(axes,verified["environments"],("PointMaze","Powderworld")):
        table = env["scores"]
        xs = np.asarray([table[m]["tasks"] for m in modes])
        ax.imshow(xs,vmin=0,vmax=10,cmap=cmap,aspect="auto")
        ax.set_title(n,loc="left",fontsize=14,color=ink,pad=10)
        ax.set_xticks(range(5),["任务 "+str(t+1) for t in range(5)],fontproperties=F)
        ax.set_yticks(range(4),labels,fontproperties=F)
        ax.get_yticklabels()[-1].set_color(teal)
        for i,row in enumerate(xs):
            for j,x in enumerate(row):
                ax.text(j,i,str(x),fontsize=12,color=ink if x<8 else "white",ha="center",va="center")
            ax.text(4.63,i,str(sum(row))+"/50",ha="left",va="center",fontsize=11,
                    color=teal if i==3 else ink,fontweight="bold" if i==3 else "normal")
    fig.text(.043,.068,"PointMaze 使用连续动作 DDPG+BC，Powderworld 使用离散 AWR。固定权重校准组与 AR-QRL 共享尺度优化和回放结构。",fontproperties=F,fontsize=10,color=soft)
    fig.savefig(OUT/"policies.png",dpi=150)
    plt.close(fig)

