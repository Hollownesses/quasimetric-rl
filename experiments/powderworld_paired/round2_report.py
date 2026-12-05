"""Readout, matched-budget comparisons and independent verification of the 33/19 runs."""
import csv
from hashlib import sha256
import io
import json

import jax
import numpy as np

from fixture import digest
from round2 import (METHODS, atomic_bytes, decode, gradient_check, groups, independent_scale, inputs, read,
                    read_inputs, risk_stats, save_json)
from training import endpoint, initialize, probabilities, tree_digest


NAMES = dict(squared="原平方松弛 + 线性推远", budget="达预算平方", max="最大值法", A="方案 A", B="方案 B")
CASES = dict(shifted="换画布位置", extended="延长公共后缀", delayed="延迟汇合", switch_column="重画后换列", play="官方 play")


def pref(gap,tol):
    return "tie" if abs(gap)<=tol else ("A" if gap>0 else "B")


def csv_bytes(rows):
    buf=io.StringIO()
    w=csv.DictWriter(buf,fieldnames=rows[0],lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode()


def stats_at(stepfile, method, graph, p, cfg):
    with np.load(stepfile) as ep:
        raw,d,denom,lam,probs,meta = (ep[k] for k in ("raw","delivered","denominator","lam","actor_probs","metadata"))
    info = json.loads(str(meta))
    if not all(np.isfinite(a).all() for a in (raw,d,denom,lam,probs)):
        raise ValueError(f"Nonfinite readout {stepfile}")
    src,_,dst=graph.edges.T
    ed=raw[src,dst].astype(np.float64)
    x=np.maximum(ed-1,0)
    scales=dict(squared=1.,max=1/(1+x.max()),A=1/(1+np.linalg.norm(x)),B=1.)
    mul=independent_scale(ed,p,cfg["squared_budget"]) if method=="budget" else scales[method]
    np.testing.assert_allclose(1./denom,mul,rtol=3e-6)
    np.testing.assert_allclose(d,raw*mul,rtol=4e-6,atol=2e-6)
    np.testing.assert_allclose(np.diag(d),0,atol=1e-5)
    np.testing.assert_allclose(probs.sum(axis=-1),1,atol=2e-6)
    stats=risk_stats(raw,d,graph.edges,p,denom,lam)
    if method=="budget":
        np.testing.assert_allclose(stats["delivered_risk"],cfg["squared_budget"],atol=1e-6)
    return d.astype(np.float64),stats,info


def collect(out, manifest):
    spec,cfg = manifest["design"],manifest["settings"]
    tables={k:[] for k in ("custom_forks","custom_long_metrics","custom_long_pairs","official_play","risk_scale_curve","edge_counts")}
    for case in manifest["cases"]:
        graph,weights,_,_,truth=read_inputs(out/case)
        for freq,w in weights.items():
            p,ap=probabilities(graph,w)
            for i,(s,a,t) in enumerate(graph.edges):
                tables["edge_counts"].append(dict(layout=case,frequency=freq,edge=i,source=s,action=a,successor=t,
                    group=graph.groups[i],raw_count_or_weight=int(w[i]),critic_weight=p[i],awr_weight=ap[i]))
        for method,freq in groups(case,spec):
            path=out/case/"runs"/f"{method}_{freq}"
            p,_=probabilities(graph,weights[freq])
            hist=read(path/"curve.json") if (path/"curve.json").is_file() else {}
            key=dict(layout=case,method=method,frequency=freq)
            for cursor,stat in sorted(hist.items(),key=lambda kv:int(kv[0])):
                if not np.isfinite(list(stat.values())).all():
                    raise ValueError(f"Invalid curve {key} {cursor}")
                if method=="budget" and abs(stat["delivered_risk"]-cfg["squared_budget"])>1e-6:
                    raise ValueError(f"Incorrect delivered risk {key} {cursor}")
                tables["risk_scale_curve"].append(dict(**key,step=int(cursor),**stat))
            for step in spec["readout_steps"]:
                stepfile=path/f"step_{step:04d}.npz"
                if not stepfile.is_file():
                    continue
                d,stats,info=stats_at(stepfile,method,graph,p,cfg)
                if info["cursor"]!=step or info["init_sha256"]!=manifest["init_sha256"]:
                    raise ValueError(f"Wrong cursor or initialization in {stepfile}")
                for k,v in stats.items():
                    np.testing.assert_allclose(v,hist[str(step)][k],rtol=1e-7,atol=1e-8)
                base=dict(**key,step=step)
                mean=stats["delivered_edge_mean"]
                if mean<=0:
                    raise ValueError("Cannot mean-align a zero delivered edge field")
                marginal=stats["delivered_weighted_edge_mean"]
                si=truth["successors"]
                if case=="play":
                    g=truth["goals"]["long"]
                    da,db=d[si,g["node"]]
                    ta,tb=g["remaining"]
                    ga,gb=da/mean,db/mean
                    tables["official_play"].append(dict(**base,true_a=ta,true_b=tb,d_a=da,d_b=db,
                        error_a=da-ta,error_b=db-tb,abs_error_a=abs(da-ta),abs_error_b=abs(db-tb),
                        mean_abs_error=(abs(da-ta)+abs(db-tb))/2,b_minus_a=db-da,abs_gap=abs(db-da),
                        preference=pref(db-da,cfg["tie_tolerance_steps"]),aligned_d_a=ga,aligned_d_b=gb,
                        aligned_error_a=ga-ta,aligned_error_b=gb-tb,aligned_abs_error_a=abs(ga-ta),
                        aligned_abs_error_b=abs(gb-tb),aligned_mae=(abs(ga-ta)+abs(gb-tb))/2,
                        aligned_b_minus_a=gb-ga,aligned_abs_gap=abs(gb-ga),
                        p_aligned_mae=(abs(da/marginal-ta)+abs(db/marginal-tb))/2,**stats))
                    continue
                for horizon,goal in truth["goals"].items():
                    da,db,dr=d[si,goal["node"]]
                    ref=goal["remaining"]
                    ra,rb=dr-da,dr-db
                    ea,eb=ra-(ref[2]-ref[0]),rb-(ref[2]-ref[1])
                    row=dict(**base,horizon=horizon,true_a=ref[0],true_b=ref[1],true_redraw=ref[2],
                        d_a=da,d_b=db,d_redraw=dr,b_minus_a=db-da,abs_gap=abs(db-da),
                        preference=pref(db-da,cfg["tie_tolerance_steps"]),redraw_minus_a=ra,redraw_minus_b=rb,
                        redraw_a_error=ea,redraw_b_error=eb,redraw_a_abs_error=abs(ea),redraw_b_abs_error=abs(eb),
                        mean_redraw_abs_error=(abs(ea)+abs(eb))/2,correct_redraw=min(ra,rb)>0,
                        strict_redraw_at_tolerance=min(ra,rb)>cfg["tie_tolerance_steps"])
                    tables["custom_forks"].append(row)
                    if horizon=="long":
                        long_fork=row
                src,dst,ref=np.asarray(truth["long_pairs"]).T
                val=d[src,dst]
                err=np.abs(val-ref)
                aligned=np.abs(val/mean-ref)
                for s,g,t,v,e,ae in zip(src,dst,ref,val,err,aligned):
                    tables["custom_long_pairs"].append(dict(**base,src=s,goal=g,truth=t,distance=v,abs_error=e,
                                                           aligned_distance=v/mean,aligned_abs_error=ae))
                tables["custom_long_metrics"].append(dict(**long_fork,pairs=len(val),long_mae=err.mean(),
                    aligned_long_mae=aligned.mean(),p_aligned_long_mae=np.abs(val/marginal-ref).mean(),**stats))
    return tables


def comparisons(spec,tables):
    pairs,comparisons,gates=[],[],[]
    rows=tables["custom_long_metrics"]
    cache={(r["layout"],r["method"],r["frequency"],r["step"],r["horizon"]):r for r in tables["custom_forks"]}
    for case in spec["layouts"]:
        for step in spec["readout_steps"]:
            for method in METHODS:
                for h in ("short","middle","long"):
                    a=cache.get((case,method,"a",step,h))
                    b=cache.get((case,method,"b",step,h))
                    if a is None:
                        continue
                    before=a["preference"]
                    after=b["preference"] if b else ""
                    pairs.append(dict(layout=case,method=method,step=step,horizon=h,mirrors_trained=2 if b else 1,
                        a_frequent_gap=a["b_minus_a"],b_frequent_gap=b["b_minus_a"] if b else "",
                        a_frequent_abs_gap=a["abs_gap"],b_frequent_abs_gap=b["abs_gap"] if b else "",
                        signed_change=b["b_minus_a"]-a["b_minus_a"] if b else "",
                        a_frequent_pref=before,b_frequent_pref=after,
                        strict_flip=({before,after}=={"A","B"}) if b else "",
                        tie_transition=((before=="tie")!=(after=="tie")) if b else ""))
            arm=[r for r in rows if r["layout"]==case and r["step"]==step]
            B=[r for r in arm if r["method"]=="B"]
            budgets=[r for r in arm if r["method"]=="budget"]
            squared=[r for r in arm if r["method"]=="squared"]
            if len(B)!=1 or len(budgets)!=2:
                continue
            b=B[0]
            row=dict(layout=case,step=step,b_correct_redraw=b["correct_redraw"],
                     b_strict_redraw_at_tolerance=b["strict_redraw_at_tolerance"])
            for metric,tag in (("long_mae","distance"),("aligned_long_mae","aligned_distance"),("mean_redraw_abs_error","redraw")):
                bm=b[metric]
                mean=float(np.mean([r[metric] for r in budgets]))
                gain=mean-bm
                sq=float(np.mean([r[metric] for r in squared])) if squared else None
                row.update({f"b_{tag}":bm,f"budget_a_{tag}":budgets[0][metric],f"budget_b_{tag}":budgets[1][metric],
                            f"budget_mean_{tag}":mean,f"budget_minus_b_{tag}":gain,
                            f"reduction_vs_budget_{tag}":gain/mean if mean>0 else "",
                            f"squared_mean_{tag}":sq if sq is not None else "",
                            f"retained_fraction_{tag}":gain/(sq-bm) if sq is not None and sq>bm else ""})
            row["b_beats_both_mirrors"]=all(b["long_mae"]<r["long_mae"] for r in budgets)
            comparisons.append(row)
    for step in spec["readout_steps"]:
        rr=[r for r in comparisons if r["step"]==step]
        if len(rr)!=len(spec["layouts"]):
            continue
        wins=sum(r["budget_minus_b_distance"]>0 for r in rr)
        both=sum(r["b_beats_both_mirrors"] for r in rr)
        order=sum(r["b_correct_redraw"] for r in rr)
        play={r["method"]:r for r in tables["official_play"] if r["step"]==step}
        gates.append(dict(step=step,layouts=len(rr),b_mae_wins_vs_mirror_mean=int(wins),b_mae_wins_vs_both=int(both),
            correct_redraw_layouts=int(order),strict_redraw_at_tolerance=int(sum(r["b_strict_redraw_at_tolerance"] for r in rr)),
            promote=bool(wins>=spec["promotion_min_layouts"] and order==len(rr)),
            promote_if_both_mirrors_required=bool(both>=spec["promotion_min_layouts"] and order==len(rr)),
            play_b_smaller_abs_gap=bool(play["B"]["abs_gap"]<play["budget"]["abs_gap"]),
            play_b_smaller_distance_mae=bool(play["B"]["mean_abs_error"]<play["budget"]["mean_abs_error"]),
            play_b_smaller_aligned_mae=bool(play["B"]["aligned_mae"]<play["budget"]["aligned_mae"])))
    return dict(custom_flips=pairs,paired_advantage=comparisons,promotion=gates)


def plot_curves(rows,spec,fmt="svg"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, LogLocator
    plt.rcParams["svg.hashsalt"]="powderworld-round-2"
    fig, axes=plt.subplots(5,3,figsize=(12.5,12.0),sharex=True,constrained_layout=True)
    colors=dict(squared="#7c3418",budget="#245e9c",max="#8c62a4",A="#d59d18",B="#00826b")
    scales=[r["delivery_multiplier"] for r in rows]
    risk_limits=[max(.05,max(r[field] for r in rows))*1.3 for field in ("raw_risk","delivered_risk")]
    for i,case in enumerate([*spec["layouts"],"play"]):
        for method,freq in groups(case,spec):
            rr=[r for r in rows if r["layout"]==case and r["method"]==method and r["frequency"]==freq]
            for j,field in enumerate(("raw_risk","delivered_risk","delivery_multiplier")):
                ax=axes[i,j]
                ax.plot([r["step"] for r in rr],[r[field] for r in rr],color=colors[method],
                        linestyle="--" if freq=="b" else "-",linewidth=1.3,alpha=.9)
        axes[i,0].set_ylabel(case.replace("_"," ").title())
        for j,ax in enumerate(axes[i]):
            ax.grid(alpha=.22)
            if j<2:
                ax.set_yscale("symlog",linthresh=1e-5,linscale=.4)
                ax.set_ylim(-2e-6,risk_limits[j])
                ax.axhline(.05,color=".35",ls=":",lw=.85)
            else:
                ax.set_ylim(min(scales)/1.2,max(scales)*1.2)
                ax.set_yscale("log")
                ax.yaxis.set_major_locator(LogLocator(base=10,subs=(1.,2.,5.)))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda value, position: f"{value:g}"))
            ax.axvline(2048,color=".6",ls=":",lw=.8)
    for ax,title in zip(axes[0],("Weighted raw squared risk","Weighted delivered squared risk","Raw-to-delivered multiplier")):
        ax.set_title(title,fontsize=11)
    for ax in axes[-1]:
        ax.set_xlabel("Adam updates")
        ax.set_xticks([0,768,2048,3072,4096])
    legends=[Line2D([0],[0],color=colors[k],label=v) for k,v in dict(squared="Dual squared",budget="Budget squared",max="Max",A="A",B="B").items()]
    legends+=[Line2D([0],[0],color="black",ls="--",label="B frequent"),Line2D([0],[0],color=".4",ls=":",label="Risk budget 0.05")]
    fig.legend(handles=legends,loc="outside upper center",ncol=7,frameon=False,fontsize=9)
    stream=io.BytesIO()
    fig.savefig(stream,format=fmt,metadata={"Date":None} if fmt=="svg" else {},dpi=110)
    plt.close(fig)
    return stream.getvalue()


def report(manifest,tables,out):
    cfg,spec=manifest["settings"],manifest["design"]
    gate=tables["promotion"][-1]
    step=gate["step"]
    rows=tables["custom_long_metrics"]
    comp=tables["paired_advantage"]
    def average(rr,field):
        return float(np.mean([r[field] for r in rr]))
    result="达到" if gate["promote"] else "未达到"
    play={r["method"]:r for r in tables["official_play"] if r["step"]==step}
    b,bs=play["B"],play["budget"]
    def relative(left,right):
        if left==right:
            return "相等"
        return "更小" if left<right else "更大"
    choices={"tie":"并列","A":"偏好 A","B":"偏好 B"}
    play_preference = (f"两者均判为{choices[b['preference']]}。" if b["preference"]==bs["preference"] else
                       f"两者分别判为{choices[b['preference']]}和{choices[bs['preference']]}。")
    lines=["# Powderworld-easy 第二轮配对实验", "",
           f"训练种子 0，B 与达预算平方的最新共同读数为 {step:,} 步。方案 B 相对达预算平方的两镜像平均值，在 "
           f"{gate['b_mae_wins_vs_mirror_mean']}/4 个自定义布局获得更低的交付长程 MAE，在 "
           f"{gate['correct_redraw_layouts']}/4 个布局将重画排在两个补画之后。该步数的读数{result}多种子晋级门槛。"
           f"若要求同时胜过两套平方镜像，距离胜场为 {gate['b_mae_wins_vs_both']}/4。", "",
           f"官方 play 第 358 回合的两个后继到目标都需要 24 步。自然计数下，B 与达预算平方的绝对等成本分差分别为 "
           f"{b['abs_gap']:.3f}、{bs['abs_gap']:.3f} 步，两后继的平均绝对距离误差分别为 "
           f"{b['mean_abs_error']:.3f}、{bs['mean_abs_error']:.3f} 步。"
           f"B 的距离误差{relative(b['mean_abs_error'],bs['mean_abs_error'])}，等成本绝对分差{relative(b['abs_gap'],bs['abs_gap'])}。"
           f"{play_preference}"
           f"单步均值对齐后，B 和达预算平方的两侧 MAE 为 {b['aligned_mae']:.3f}、{bs['aligned_mae']:.3f} 步。", "",
           "## 四个自定义布局", "",
           "| 布局与重放记录 | 像素状态 | 原生动作边 | 相反顺序汇合所需笔数 | 长程真实剩余步数（补 A / 补 B / 重画） |",
           "|---|---:|---:|---:|---:|"]
    for case in spec["layouts"]:
        truth=read(out/case/"replay.json")
        counts=manifest["cases"][case]
        costs=" / ".join(map(str,truth["goals"]["long"]["remaining"]))
        lines.append(f"| [{CASES[case]}]({case}/replay.json) | {counts['states']} | {counts['edges']} | "
                     f"{truth['merge_after_native_steps']//3} | {costs} |")
    alt=read(out/"switch_column/replay.json")["alternate_redraw_continuation"]
    lines+=["", f"换列布局的额外路线在重画后先补 [1,4]，从重画后继再走 {alt['steps']} 步到终点，"
            "整段续程绕开了原来选 y 的分叉。", "",
           "长程 MAE 在同图全部可达、两端均等待选材料且真实距离至少 18 步的不同有序点对上等权计算。"
           "单步均值对齐将交付距离除以它在该图所有不同原生边上的算术均值，使平均单步距离为 1。"
           "全局倍率在分子、分母中相消。对齐只用于读数。所有距离、分差和误差均以原生步计。", "",
           "| 布局 | 长程点对 | B 交付 MAE | 达预算平方 A 高频 / B 高频 | B 对齐 MAE | 达预算平方对齐 MAE（镜像平均） | 平方平均 MAE 减 B |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for c in [r for r in comp if r["step"]==step]:
        case=c["layout"]
        lines.append(f"| {CASES[case]} | {manifest['cases'][case]['long_pairs']} | {c['b_distance']:.3f} | "
                     f"{c['budget_a_distance']:.3f} / {c['budget_b_distance']:.3f} | {c['b_aligned_distance']:.3f} | "
                     f"{c['budget_mean_aligned_distance']:.3f} | {c['budget_minus_b_distance']:+.3f} |")
    latest=[r for r in comp if r["step"]==step]
    lines+=["", f"四图等权平均后，达预算平方减 B 的交付 MAE 差为 {average(latest,'budget_minus_b_distance'):+.3f} 步，"
            f"单步均值对齐后的差为 {average(latest,'budget_minus_b_aligned_distance'):+.3f} 步。", "",
            "评分为 1 加真实模拟器后继的预测距离，分差取补 B 减补 A。重画相对两种补画的真实差均为 +3。"
            "下表括号内为对 +3 的绝对误差。", "",
            "| 布局 | 方法与频率 | 补 B−补 A | 绝对分差 | 重画−补 A（误差） | 重画−补 B（误差） |",
            "|---|---|---:|---:|---:|---:|"]
    for r in (r for r in rows if r["step"]==step and r["method"] in ("budget","B")):
        name=NAMES[r["method"]]+("，"+r["frequency"].upper()+" 高频" if r["method"]=="budget" else "")
        lines.append(f"| {CASES[r['layout']]} | {name} | {r['b_minus_a']:+.3f} | {r['abs_gap']:.3f} | "
                     f"{r['redraw_minus_a']:+.3f}（{r['redraw_a_abs_error']:.3f}） | "
                     f"{r['redraw_minus_b']:+.3f}（{r['redraw_b_abs_error']:.3f}） |")
    b_ties=sum(r["preference"]=="tie" for r in rows if r["step"]==step and r["method"]=="B")
    budget_flips=sum(r["strict_flip"] for r in tables["custom_flips"] if
                     r["step"]==step and r["method"]=="budget" and r["horizon"]=="long")
    lines+=["", f"B 在 {b_ties}/4 个长程分叉上把两个等成本动作判为并列。"
            f"达预算平方在 {budget_flips}/4 个长程分叉上随频率交换出现严格翻转。"
            f"对真实 +3 动作差的四图平均绝对误差为 B {average(latest,'b_redraw'):.3f} 步、"
            f"达预算平方 {average(latest,'budget_mean_redraw'):.3f} 步。", "",
            "### 平方预算对优势幅度的影响", "",
            "先在布局内等权平均两套平方镜像，再对四个布局等权平均。动作差指标是重画相对两种补画的 +3 绝对误差均值。"
            "下表的优势取对应平方误差指标减 B，正值表示 B 误差更小。保留比例为达预算平方下的优势除以乘子平方下的优势，"
            "仅在相同步数且原优势为正时计算。原乘子平方最后一次读数为 2,048 步。", "",
            "| 更新 | 指标 | 原乘子平方 | 达预算平方 | B | 原优势 | 达预算后优势 | 保留比例 |",
            "|---:|---|---:|---:|---:|---:|---:|---:|"]
    for g in tables["promotion"]:
        rr=[r for r in comp if r["step"]==g["step"]]
        for field,label in (("distance","交付长程 MAE"),("redraw","重画差绝对误差")):
            new=average(rr,"budget_mean_"+field)
            bb=average(rr,"b_"+field)
            old=average(rr,"squared_mean_"+field) if rr[0]["squared_mean_"+field]!="" else None
            old_str=f"{old:.3f}" if old is not None else "—"
            gain=f"{old-bb:+.3f}" if old is not None else "—"
            retained=f"{(new-bb)/(old-bb):.1%}" if old is not None and old>bb else "—"
            lines.append(f"| {g['step']} | {label} | {old_str} | {new:.3f} | {bb:.3f} | {gain} | {new-bb:+.3f} | {retained} |")
    lines+=["", "### 各方法在四图上的读数", "",
            "| 更新 | 方法 | 平均交付长程 MAE | 平均对齐长程 MAE | 长程等成本绝对分差 | 重画差绝对误差 |",
            "|---:|---|---:|---:|---:|---:|"]
    for k in spec["readout_steps"]:
        for m in METHODS:
            rr=[r for r in rows if r["step"]==k and r["method"]==m]
            if rr:
                metrics=[average(rr,f) for f in ("long_mae","aligned_long_mae","abs_gap","mean_redraw_abs_error")]
                lines.append(f"| {k} | {NAMES[m]} | "+" | ".join(f"{v:.3f}" for v in metrics)+" |")
    lines+=["", f"绝对分差 ≤ {cfg['tie_tolerance_steps']} 计为并列。下表每个数字是四个布局中从严格 A 偏好变为严格 B 偏好或反向变化的布局数。"
            "进出并列单独计数。最大值法、A、B 在自定义图仅训练 A 高频一套，全边 critic 目标与路线权重独立，镜像翻转的实测比较限于双镜像训练的两种平方对照。", "",
            "| 更新 | 平方对照 | 短程翻转 / 4 | 中程翻转 / 4 | 长程翻转 / 4 | 长程进出并列 / 4 |",
            "|---:|---|---:|---:|---:|---:|"]
    for k in spec["readout_steps"]:
        for m in ("squared","budget"):
            rr=[r for r in tables["custom_flips"] if r["step"]==k and r["method"]==m and r["mirrors_trained"]==2]
            if rr:
                flips=[sum(r["strict_flip"] for r in rr if r["horizon"]==h) for h in ("short","middle","long")]
                tie=sum(r["tie_transition"] for r in rr if r["horizon"]=="long")
                lines.append(f"| {k} | {NAMES[m]} | {flips[0]} | {flips[1]} | {flips[2]} | {tie} |")
    lines+=["", "## 官方 play 的 24/24 分叉", "",
            "原始训练归档最后 819,200 字节包含 actions 与 terminals 两个完整成员。按 terminals 划出 1,000 个回合，从 1 编号。"
            "连续 plant 前缀中，空画布选好 plant 和 x=3 后，y=5 与 y=6 分别观察到 6 和 4 次。"
            "完整 A→B 见第 485 回合，B→A 见第 173、358 回合。第 358 回合前十笔中的第二次 [2,2] "
            "完整保留在图和计数中。分别从两个真实后继跳过这笔空转后，重放都用 24 步到达第十笔结束时的同一内部世界和画笔阶段。"
            "该图的训练权重为 33 条支持边各自的实际次数除以 582 次命中，其中空画布首次选 plant 的公共边占 483 次。"
            "每个后继仍缺 8 个画笔格，每格至少一笔，故这两条续程都达到环境下界。"
            "原始归档及完整计数可查。[官方训练归档](https://rail.eecs.berkeley.edu/datasets/ogbench/powderworld-easy-play-v0.npz) · [重放核验](play/replay.json) · [逐边计数](edge_counts.csv)", "",
            "误差取预测距离减 24，正值表示高估剩余步数。", "",
            "| 更新 | 方法 | A 对 24 的误差 | B 对 24 的误差 | B−A | 绝对分差 | 两侧 MAE | 对齐后 A / B 误差 | 对齐后 MAE |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in sorted(tables["official_play"],key=lambda r:(r["step"],METHODS.index(r["method"]))):
        lines.append(f"| {r['step']} | {NAMES[r['method']]} | {r['error_a']:+.3f} | {r['error_b']:+.3f} | "
                     f"{r['b_minus_a']:+.3f} | {r['abs_gap']:.3f} | {r['mean_abs_error']:.3f} | "
                     f"{r['aligned_error_a']:+.3f} / {r['aligned_error_b']:+.3f} | {r['aligned_mae']:.3f} |")
    curves=tables["risk_scale_curve"]
    exact=[r["delivered_risk"] for r in curves if r["method"]=="budget"]
    sq=[r["delivered_risk"] for r in curves if r["method"]=="squared" and r["step"]==2048]
    sm=read(out/"smoke.json")
    lines+=["", "## 风险、尺度与训练预算", "",
            f"达预算平方在所有已记录点的交付平方风险范围为 [{min(exact):.8f}, {max(exact):.8f}]。"
            f"乘子平方在 2,048 步的终点风险范围为 [{min(sq):.6f}, {max(sq):.6f}]。"
            f"曲线从初始化起每 {spec['curve_interval']} 步记录一次。两个风险面板分别把原始或交付距离代入 "
            "Σpₑ[max(dₑ−1,0)]²。右侧的 s 是从原始 IQE 到交付距离的倍率。虚线曲线为 B 高频，竖线标记 2,048 步。", "",
            "![五个图上的平方风险和尺度曲线](risk_scale.svg)", "",
            f"每一步都在当前全边集上解 Σpₑ[max(s dₑ−1,0)]²=0.05，并最大化 sΦ。"
            f"倍率用隐函数导数反传。烟测的损失梯度与独立双精度中心差分最大相差 "
            f"{sm['gradient']['max_abs_gradient_error']:.2e}，10 次像素更新的风险均在目标的 5×10⁻⁷ 内。"
            "烟测中从模型、Adam、游标恢复后连续 4 步的损失、参数和优化器状态逐位一致。", "",
            "同一图上所有组共用种子 0 的像素 IQE、离散 AWR、Adam、学习率 0.0003 和一份 4,096 步查询序列。"
            "每步线性推远使用 32 个均匀可达非对角查询和 32 个终点为最终画面的可达查询。"
            "AWR 使用交付距离，源状态与目标分布固定，出边内按频数归一化。"
            "频数进入原平方的局部风险与对偶更新、达预算平方的倍率和梯度，以及所有方法的条件 AWR 似然。"
            "最大值法、A、B 的 critic 仅使用不同边的支持。训练只读取像素、动作、单位边成本和可达查询。"
            "独立重放、BFS 与缺格下界提供评估真值。长程点对均在训练查询支持内。", "",
            "四个自定义布局各训练 7 组，play 训练 5 组。全部 33 组保存 768 和 2,048 步读数。"
            +("指定的 19 组从各自的 2,048 步检查点恢复并训练到 4,096 步。" if step==4096 else
              "本表为 2,048 步初始阶段读数。"),
            "每图的 replay.json 保存逐步动作、画面、内部世界和画笔阶段。每组目录下的 msgpack 保存模型、Adam 和下一批次游标，"
            "续训记录给出起点检查点的 SHA-256。多种子晋级按每图两套达预算平方的等权均值作比较，"
            "正确重画排序要求相对两种补画的分差均为正。门槛只评价四个自定义布局。", "",
            "[复跑入口与配置](../../experiments/powderworld_paired/ROUND2.md) · [冻结配置](round2_manifest.json) · "
            "[逐布局长程指标](custom_long_metrics.csv) · [所有动作分差](custom_forks.csv) · "
            "[逐布局镜像翻转](custom_flips.csv) · [配对优势](paired_advantage.csv) · [晋级判定](promotion.csv) · "
            "[官方 play 明细](official_play.csv) · [风险和尺度读数](risk_scale_curve.csv)", ""]
    if step==4096:
        lines+=["[检查点续接示例](shifted/runs/B_a/continuation.json) · [最终独立核验](verification.json)", ""]
    return "\n".join(lines).encode()


def summarize(out,check=False):
    manifest=read(out/"round2_manifest.json")
    tables=collect(out,manifest)
    def complete_readout(step):
        return (sum(r["step"]==step for r in tables["custom_long_metrics"]) +
                sum(r["step"]==step for r in tables["official_play"]))
    if complete_readout(2048)!=33:
        raise ValueError(f"Full 2,048-step comparison has {complete_readout(2048)}/33 endpoints. Individual readouts are in each run directory.")
    if complete_readout(4096)!=19:
        # An interim stage report must not compare averages on different subsets of layouts.
        tables={name:[r for r in rows if r.get("step",0)<=2048] for name,rows in tables.items()}
    tables.update(comparisons(manifest["design"],tables))
    files={k+".csv":csv_bytes(v) for k,v in tables.items()}
    files["report.md"]=report(manifest,tables,out)
    files["risk_scale.svg"]=plot_curves(tables["risk_scale_curve"],manifest["design"])
    for name,content in files.items():
        path=out/name
        if check:
            if path.read_bytes()!=content:
                raise ValueError(f"Saved report artifact differs: {name}")
        else:
            atomic_bytes(path,content)
    return tables


def verify(out):
    m=read(out/"round2_manifest.json")
    spec,cfg=m["design"],m["settings"]
    signature={k:v for k,v in m.items() if k!="run_sha256"}
    if sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()!=m["run_sha256"]:
        raise ValueError("Frozen manifest hash changed")
    cases=inputs(out,spec,cfg,None,verify=True)
    if json.loads(json.dumps(cases))!=m["cases"]:
        raise ValueError("Recreated graph, tape or weights differ")
    gradient = gradient_check(cfg["squared_budget"])
    counts={k:0 for k in spec["readout_steps"]}
    resumed=0
    for case in cases:
        graph,weights,queries,actor_goals,truth=read_inputs(out/case)
        template=initialize(graph,truth["action_count"],cfg)
        if tree_digest(template.network.params)!=m["init_sha256"] or tree_digest(template.network.opt_state)!=m["initial_adam_sha256"]:
            raise ValueError("Recreated initialization differs")
        assert graph.reach[queries[:,:,0],queries[:,:,1]].all() and graph.reach[graph.edges[:,2],actor_goals].all()
        if case != "play":
            traced = {}
            for route in ("a", "b"):
                log = truth["traces"][route]
                traced[route] = set(zip(log["nodes"][:-1], log["actions"], log["nodes"][1:]))
            for heavy, light in (("a","b"),("b","a")):
                exclusive = traced[heavy] - traced[light]
                other = traced[light] - traced[heavy]
                expected = [cfg["route_weights"]["frequent"] if tuple(e) in exclusive
                            else cfg["route_weights"]["rare"] if tuple(e) in other
                            else cfg["route_weights"]["common"] for e in graph.edges]
                np.testing.assert_array_equal(weights[heavy], expected)
            np.testing.assert_equal(weights["a"].sum(), weights["b"].sum())
        probes=np.array([g["node"] for g in truth["goals"].values()],np.int32)
        for method,freq in groups(case,spec):
            path=out/case/"runs"/f"{method}_{freq}"
            p,_=probabilities(graph,weights[freq])
            identity=digest(np.frombuffer(json.dumps([m["run_sha256"],case,method,freq],separators=(",",":")).encode(),np.uint8))
            target=4096 if method in spec["continuation"] else 2048
            hist=read(path/"curve.json")
            if set(map(int,hist))!=set(range(0,target+1,spec["curve_interval"])):
                raise ValueError(f"Incomplete risk trace {path}")
            for k in (n for n in spec["readout_steps"] if n<=target):
                blob=(path/f"step_{k:04d}.msgpack").read_bytes()
                agent=decode(blob,template,k,identity)
                actual=endpoint(agent,graph.pixels,graph.edges,p,METHODS.index(method),truth["start"],probes)
                with np.load(path/f"step_{k:04d}.npz") as ep:
                    for key,val in zip(("raw","delivered","denominator","lam","actor_probs"),actual):
                        np.testing.assert_array_equal(ep[key],val)
                    fields=json.loads(str(ep["metadata"]))
                    if (fields["identity"]!=identity or fields["params_sha256"]!=tree_digest(agent.network.params)
                            or fields["adam_sha256"]!=tree_digest(agent.network.opt_state)):
                        raise ValueError(f"Checkpoint readout mismatch {path} {k}")
                    if k==2048 and target==4096:
                        link=read(path/"continuation.json")
                        if not (link["from_cursor"]==link["first_batch_index"]==2048
                                and link["checkpoint_sha256"]==sha256(blob).hexdigest()
                                and link["restored_params_sha256"]==fields["params_sha256"]
                                and link["restored_adam_sha256"]==fields["adam_sha256"]
                                and link["tape_sha256"]==m["cases"][case]["tape_sha256"]):
                            raise ValueError("Continuation did not originate from the saved checkpoint")
                        resumed+=1
                counts[k]+=1
    if counts!={768:33,2048:33,4096:19} or resumed!=19:
        raise ValueError(f"Incomplete matrix {counts}, {resumed} continuations")
    tables=summarize(out,check=True)
    expected_rows = dict(custom_long_metrics=72, custom_forks=216, official_play=13, risk_scale_curve=865)
    for name, expected in expected_rows.items():
        if len(tables[name]) != expected:
            raise ValueError(f"{name} contains {len(tables[name])} rows, expected {expected}")
    risk_error = max(abs(r["delivered_risk"]-cfg["squared_budget"]) for r in tables["risk_scale_curve"]
                     if r["method"]=="budget")
    save_json(out/"verification.json",dict(checkpoints_reloaded=counts,verified_continuations=resumed,
              simulator_replays=5,official_prefixes=1000,table_rows={k:len(v) for k,v in tables.items()},
              independent_official_edge_counts_matched=33,max_budget_risk_residual=risk_error,
              max_smoke_gradient_error=gradient["max_abs_gradient_error"],
              run_sha256=m["run_sha256"],total_optimizer_updates=33*2048+19*2048))
    print(f"Verified {sum(counts.values())} model/Adam/cursor checkpoints, {resumed} continuations, five replays and all report artifacts.",flush=True)
