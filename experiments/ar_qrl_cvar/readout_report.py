"""Task 4 overlay and the complete secondary paired evaluation."""
from . import OUT
from .summarize import NAMES, pairs
from .figures import C
from experiments.ar_qrl.figures import plt,F,ink,soft,np,read
from experiments.ar_qrl.common import save
from matplotlib.patches import Rectangle
import argparse


def map_plot():
    root=OUT/"task4"
    map_data=read(root/"map.json")
    d=read(root/"cvar/result.json")
    cases=[r["direct"]["case"] for r in d["rows"]]
    assert len(cases)==50
    fig,axes=plt.subplots(1,2,figsize=(11.5,6.4))
    fig.subplots_adjust(left=.052,right=.948,bottom=.15,top=.74,wspace=.08)
    fig.text(.049,.907,"同一个修正版检查点，任务 4 的两种执行方式",fontproperties=F,fontsize=20)
    fig.text(.049,.838,"浅线显示全部 50 个真实回合，深线显示第一个初态。圆点为起点，星号为目标，叉号为失败终点。",color=soft,fontproperties=F,fontsize=11)
    for ax,k,title,col in zip(axes,("actor","direct"),("原生连续策略","用潜在模型逐步选动作"),("#B24131","#008375")):
        ax.set_aspect("equal")
        ax.set_facecolor("white")
        for x,y,sx,sy in map_data["walls"]:
            ax.add_patch(Rectangle((x-sx,y-sy),2*sx,2*sy,facecolor="#D9E2EA",edgecolor="none"))
        for i,c in enumerate(cases):
            with np.load(root/"cvar"/(c+".npz")) as z:
                trace=z[k]
                if i==0:
                    first=trace
                    goal=z["goal"]
            ax.plot(*trace.T,color=col,lw=1.,alpha=.11)
        ax.plot(*first.T,color=col,lw=2.15,zorder=4)
        ax.scatter(*goal,s=215,marker="*",c="#D9950B",edgecolors="#9B6905",zorder=6)
        ax.scatter(*first[0],s=75,c="#17374E",edgecolors="white",zorder=6)
        if k=="actor":
            ax.scatter(*first[-1],s=80,c=col,marker="x",linewidths=2.4,zorder=7)
        ax.set_xlim(-3.4,23.4)
        ax.set_ylim(-3.4,23.4)
        ax.set_xticks([]);ax.set_yticks([])
        ax.set_title(title+"    "+str(d[k]["successes"])+"/50",fontsize=14,color=col,fontproperties=F,pad=10)
    fig.text(.05,.062,"右图对 121 个离散动作调用学到的动力学和距离网络。没有使用真实环境后继做选择，额外推理成本高于左图。",fontproperties=F,color=soft,fontsize=10.4)
    fig.savefig(OUT/"task4.png",dpi=150)
    plt.close(fig)


def actor_comparison():
    extra=read(OUT/"actor_only/summary.json")
    history=read(OUT/"task4/trace.json")
    fig,axes=plt.subplots(1,2,figsize=(12,5.2),gridspec_kw={"width_ratios":[1,1.75]})
    fig.subplots_adjust(left=.083,right=.954,bottom=.235,top=.675,wspace=.155)
    fig.text(.045,.887,"任务 4 起点的策略横向动作",fontproperties=F,fontsize=20)
    fig.text(.045,.79,"在 50 个固定初态上取裁剪后动作均值。正值表示向右。右图保持各自的距离网络和动力学不变。",fontproperties=F,color=soft,fontsize=11)
    for ax in axes:
        ax.set_facecolor("#f8fafb")
        ax.set_ylim(-1.05,1.05)
        ax.grid(axis="y",color="#DDE5EC",linewidth=.7)
        ax.axhline(0,color="#82919C",lw=.8)
        ax.set_yticks([-1.,-.5,0.,.5,1.])
    axes[1].set_yticklabels([])
    axes[0].set_xticks([9500,9750,10000])
    axes[0].set_title("联合训练末段的三个快照",fontproperties=F,fontsize=13,pad=11,loc="left")
    axes[1].set_title("额外训练策略的步数",fontproperties=F,fontsize=13,pad=11,loc="left")
    for m in ("fixed","ar","cvar","qrl"):
        if m!="qrl":
            h=history[m][-3:]
            axes[0].plot([r["step"] for r in h],[r["actor_mean"][0] for r in h],color=C[m],
                         lw=1.9,ms=5,marker="o",linestyle="--" if m=="ar" else "-")
        h=extra[m]["fit"]["task4_mean_x"]
        if m!="qrl":
            assert abs(h[0]-history[m][-1]["actor_mean"][0])<1e-5
        axes[1].plot(np.arange(len(h))*100,h,color=C[m],lw=2,marker="o",ms=4,label=NAMES[m])
    axes[1].legend(loc="lower right",ncol=2,prop=F,frameon=False)
    fig.text(.045,.07,"原始 QRL 在 9500 和 9750 步没有留存同组快照。右图每 100 步记录一次，不依据中途表现挑选模型。",fontproperties=F,color=soft,fontsize=10)
    fig.savefig(OUT/"actor.png",dpi=145)
    plt.close(fig)
    table=["# 额外 1000 步原生 actor 对照","","本检验在万步主结果之后追加。四组保持各自万步距离网络和动力学参数不变，复用各自的 Adam 状态，使用后续同一段 1000 批离线数据。仍按原生连续策略评估。", "",
           "|方法|原 10000 步|额外 1000 步后|五任务成功数|新增 / 丢失|平均步数|",
           "|---|---:|---:|---|---:|---:|"]
    for m,name in NAMES.items():
        before=read(OUT/"evaluation/seed0/s10000"/m/"evaluation.json")
        after=read(OUT/"actor_only"/m/"episodes.json")
        assert before["signature"]["model"]==after["fit"]["original"]
        assert before["signature"]["bank"]==after["fit"]["bank"]
        assert after["paired"]==pairs(after["rows"],before["rows"])
        z=after["score"]
        delta=after["paired"]
        table.append(f'|[{name}](actor_only/{m}/episodes.json)|{before["overall"]["successes"]}/250|'
                     f'{z["successes"]}/250|{" / ".join(map(str,z["by_task"]))}|'
                     f'{len(delta["gain"])} / {len(delta["loss"])}|{z["avg_steps"]:.2f}|')
    table+=["","![训练末段及追加更新的横向动作](actor.png)","",
            "该干预同时延长了策略优化时间并停止目标漂移，两种作用尚未分离。每条曲线只对应单个训练种子。"]
    (OUT/"actor.md").write_text("\n".join(table)+"\n")


def summarize():
    info={}
    pairs_between={}
    direction=read(OUT/"task4/direction.json")
    methods=list(NAMES)
    methods.sort(key=lambda m:m!="cvar")
    other=None
    table=["# 冻结检查点后的执行对照","",
        "在观察到任务 4 的失败后追加本诊断。模型和训练样本不变，直接评估版本逐步用学到的潜在动力学预测 121 个动作的后继，按到目标的准度量最小值选动作。评分未使用真实后继或参考成本，单步推理开销高于 actor。每个方法均复用相同初态库，执行方式在每个回合内保持不变。","",
        "|方法|原 actor|逐步选动作|逐步选动作的任务 1 至 5|相对自身 actor 新增 / 丢失|逐步选动作平均步数|",
        "|---|---:|---:|---|---:|---:|"]
    for m in methods:
        root=OUT/"latent"/m
        full=read(root/"all250.json")
        part=read(root/"all50.json")
        actor=read(OUT/"evaluation/seed0/s10000"/m/"evaluation.json")
        ar=actor["rows"]
        direct=full["rows"]
        assert full["signature"]==part["signature"]==actor["signature"]
        assert full["signature"]["model"]==direction[m]["model"]
        assert part["rows"]==[r for i,r in enumerate(direct) if i%50<10]
        assert len(ar)==len(direct)==250 and [a["case"] for a in ar]==[r["case"] for r in direct]
        t4=read(OUT/"task4"/m/"result.json")
        assert [x["actor"] for x in t4["rows"]]==ar[150:200]
        assert [x["direct"] for x in t4["rows"]]==direct[150:200]
        delta=pairs(direct,ar)
        if m=="cvar":
            other=direct
        else:
            pairs_between[m]=pairs(other,direct)
        info[m]=dict(signature=full["signature"],actor=actor["overall"],direct=full["results"],
                     first50=part["results"],within=delta,direction=direction[m])
    for m,name in NAMES.items():
        x=info[m]
        a,b,p=x["actor"],x["direct"],x["within"]
        table.append(f'|[{name}](latent/{m}/all250.json)|{a["successes"]}/250|{b["successes"]}/250|'
                     f'{" / ".join(map(str,b["by_task"]))}|{len(p["gain"])} / {len(p["loss"])}|{b["avg_steps"]:.2f}|')
    table += ["","## 任务 4 的首步方向","",
        "|方法|actor 横向分量均值|actor 向右|直接选向右|DDPG 对横向原始动作导数为正|actor 向左且导数为正|",
        "|---|---:|---:|---:|---:|---:|"]
    for m,name in NAMES.items():
        r=direction[m]
        table.append(f'|{name}|{r["actor_mean"][0]:+.3f}|{r["actor_positive"]}|{r["direct_positive"]}|'
                     f'{r["positive_ddpg_x"]}|{r["wrong_sign"]}|')
    table+=["","每个计数的分母是 50。导数在末点对负预测距离求取，保留动作裁剪，忽略不影响符号的正归一化常数。它不包含行为克隆项，也不等于全批 actor 参数梯度。","",
        "![两种执行方式的实际轨迹](task4.png)"]
    save(OUT/"readout_audit.json",dict(groups=info,cvar_vs_other=pairs_between))
    (OUT/"readout.md").write_text("\n".join(table)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--map-only",action="store_true")
    args=p.parse_args()
    map_plot()
    if not args.map_only:
        if (OUT/"actor_only/summary.json").exists():
            actor_comparison()
        summarize()
