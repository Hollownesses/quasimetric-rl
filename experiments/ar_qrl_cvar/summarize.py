"""Verify the paired controls and export the tables from the unmodified result files."""
from . import ROOT, OUT, PANEL
from .risk import np
from experiments.ar_qrl.common import read,save,digest
import argparse

NAMES={"qrl":"原始 QRL","fixed":"同池固定","ar":"旧 AR","cvar":"当步 CVaR"}
OLD=ROOT/"results/ar_qrl_20261213"
LABELS={"u_heavy":"U 重权","v_heavy":"V 重权","uniform":"均匀边","rare":"稀有边","long":"长路径 2001"}


def pairs(A,B):
    assert [r["case"] for r in A]==[r["case"] for r in B]
    gain=[a["case"] for a,b in zip(A,B) if a["success"] and not b["success"]]
    loss=[a["case"] for a,b in zip(A,B) if b["success"] and not a["success"]]
    joint=[a["steps"]-b["steps"] for a,b in zip(A,B) if a["success"] and b["success"]]
    return dict(gain=gain,loss=loss,both=len(joint),neither=len(A)-len(gain)-len(loss)-len(joint),
                on_both=np.mean(joint) if joint else None,faster=sum(int(x<0) for x in joint),
                slower=sum(int(x>0) for x in joint),same=sum(int(x==0) for x in joint))


def graph_tables():
    oracle=read(OUT/"oracle.json")
    rows={}
    for name in list(LABELS)+[2004,2005]:
        sub="graphs/"+(name if isinstance(name,str) else "replicas/"+str(name))
        new=read(OUT/sub/"cvar/end.json")
        fixed,ar=[read(OLD/sub/m/"end.json") for m in ("fixed","ar")]
        assert new["initial"]==fixed["initial"]==ar["initial"]
        assert new["query_hash"]==ar["query_hash"]==fixed["query_hash"]
        assert abs(new["budget"]-new["own"])<1.e-8
        d=dict(fixed=fixed["margin"],ar=ar["margin"],cvar=new["margin"],truth=new["true_gap"],
               last20=sum(r["margin"]>0 for r in new["trace"][-20:]),
               mae=new["mae"],risk_fraction=new["r2"]/new["budget"])
        if isinstance(name,str):
            again=read(OUT/sub/"ar/end.json")
            assert abs(again["margin"]-ar["margin"])<2.e-6
            d["tv"]=[again["trace"][k]["tv"] for k in (0,9,-1)]
        rows[LABELS.get(name,"长路径 "+str(name))]=d
    save(OUT/"graph_summary.json",rows)
    lines=["# 图实验复核","","## 解析解","",
        "|任务|原平方|匹配新方法实际平方风险|当步 CVaR|充分条件所需上限|",
        "|---|---:|---:|---:|---:|"]
    for name,d in oracle.items():
        lines.append(f'|{LABELS[name]}|{d["fixed"]["margin"]:+.5f}|{d["matched"]["margin"]:+.5f}|'
                     f'{d["current"]["margin"]:+.5f}|{d["current"]["required"]:.3f}|')
    lines+=["","动作分差为另一分支成本减真实最优分支成本的模型估计，首步成本按原值计算。分差为正表示选对，零表示平局。阈值按最优流的最大相对占比计算。本次权重上限固定为 4。","","## 神经网络","",
            "|任务|固定权重|旧 AR|当步 CVaR|新方法最后 20 个记录选对次数|",
            "|---|---:|---:|---:|---:|"]
    for n,d in rows.items():
        lines.append(f'|{n}|{d["fixed"]:+.5f}|{d["ar"]:+.5f}|{d["cvar"]:+.5f}|{d["last20"]}|')
    lines+=["","每 100 步记录一次。分差来自训练末点，未挑选最佳检查点。","","## 旧 AR 的流量估计","",
            "|任务|第 100 步|第 1000 步|末点|","|---|---:|---:|---:|"]
    for n,d in rows.items():
        if "tv" in d:
            lines.append("|"+n+"|"+"|".join(f"{x:.5g}" for x in d["tv"])+"|")
    lines+=["","取当前权重重新求解理想内层流，对比其归一化成本流与网络按违反量构成的分布，列出总变差距离。数值越小，估计越接近该权重下的精确内层解。各时点比较的目标随权重变化。"]
    (OUT/"graph_tables.md").write_text("\n".join(lines)+"\n")
    return rows


def audit(n):
    root=OUT/"evaluation/seed0"/f"s{n:05d}"
    data={m:read(root/m/"evaluation.json") for m in NAMES}
    s=[a["signature"] for a in data.values()]
    for k in ("initial","data_sha","seed","steps","batches","bank"):
        assert len({x[k] for x in s})==1,k
    for k in ("panel","warm"):
        assert len({x[k] for x in s[1:]})==1 and s[1][k]
    assert len({d["source"] for d in data.values()})==1
    assert len({d["holdout"]["ids_sha"] for d in data.values()})==1
    for m,d in data.items():
        assert len(d["rows"])==(250 if n==10000 else 50)
        assert d["overall"]["successes"]==sum(x["success"] for x in d["rows"])
        assert d["adam"]["inf"]==d["adam"]["nan"]==0
        if m!="cvar":
            old=read((PANEL if m!="qrl" else OLD)/"pointmaze/seed0"/m/"step_03000/evaluation.json") if n==3000 else None
            if n==10000 and m!="qrl":
                old=read(PANEL/"pointmaze/seed0"/m/"step_10000/evaluation.json")
            if old:
                assert d["signature"]["model"]==old["model"]
                assert d["first50"]["successes"]==old["successes"]
        else:
            run=OUT/"pointmaze/seed0/cvar"/f"step_{n:05d}"
            meta=read(run/"result.json")
            assert digest(run/"state.msgpack")==meta["sha256"]
            assert meta["final"]==d["signature"]["model"]
            log=[x for x in read(run/"progress.json") if x["step"]>50]
            for old_name in ("ar","fixed"):
                ref=read(PANEL/"pointmaze/seed0"/old_name/f"step_{n:05d}"/"progress.json")
                assert [(x["step"],x["chain"]) for x in log]==[(x["step"],x["chain"]) for x in ref if x["step"]>50]
            assert sum(x["n"] for x in log)==n-50
            assert max(x["max_risk_error"] for x in log)<1.e-5
            def avg(k):
                return sum(x["n"]*x["metrics"][k] for x in log)/(n-50)
            d["train"]=dict(max_err=max(x["max_risk_error"] for x in log),
                 max_grad=max(x["max_grad"] for x in log),pull_ess=avg("pull_ess"),
                 exact=avg("exact"),fresh=avg("fresh_mass"),r2=avg("r2"),end_r2=log[-1]["metrics"]["r2"])
    comparisons={m:pairs(data["cvar"]["rows"],data[m]["rows"]) for m in ("fixed","ar","qrl")}
    diagnostics={m:read(root/m/"sensitivity.json") for m in ("ar","cvar")}
    assert diagnostics["ar"]["pool_sha"]==diagnostics["cvar"]["pool_sha"]
    for m,d in diagnostics.items():
        assert d["model"]==data[m]["signature"]["model"]
    summary=dict(steps=n,paired=True,pairs=comparisons,sensitivity=diagnostics,
                 groups={k:{name:v for name,v in x.items() if name!="rows"} for k,x in data.items()})
    save(OUT/f"audit_{n}.json",summary)
    print(n,{m:r["overall"]["successes"] for m,r in data.items()},flush=True)
    lines=[f"# PointMaze {n} 步配对结果","","|方法|固定 50 例成功|所有回合成功|任务 1 至 5|均值步数|停滞回合|",
            "|---|---:|---:|---|---:|---:|"]
    for m,r in data.items():
        z=r["overall"]
        lines.append(f'|[{NAMES[m]}](evaluation/seed0/s{n:05d}/{m}/evaluation.json)|{r["first50"]["successes"]}/50|'
          f'{z["successes"]}/{z["total"]}|{" / ".join(map(str,z["by_task"]))}|{z["avg_steps"]:.2f}|{z["stuck"]}|')
    lines+=["","每个初态只评估一次。超时按 1000 步计，未成功且末 100 个位置的最大坐标极差小于 0.01 记为停滞。","",
            "|方法|留出平方风险|留出最差四分之一均值|全部反序率|绕墙反序率|真实后继首选命中|预测后继首选命中|actor 命中|",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for m,d in data.items():
        h=d["holdout"]
        vals=[d["real"]["all"],d["real"]["wall"],d["real"]["hit"],d["latent"]["hit"],d["actor"]["hit"]]
        lines.append(f'|{NAMES[m]}|{h["R2"]:.5f}|{h["tail_risk"]:.5f}|'+"|".join(f"{100*x:.2f}%" for x in vals)+"|")
    lines+=["","排序诊断固定使用 250 个初态，每个初态 121 个真实模拟器后继。actor 命中按连续动作最近的候选计分。真实执行使用原生连续动作。留出风险使用相同的 16384 条日志行。不同训练步数的留出集合允许不同。","",
        "|新方法相对对照|新增成功|丢失成功|共同成功|共同失败|共同成功时平均步数差|",
        "|---|---:|---:|---:|---:|---:|"]
    for m,d in comparisons.items():
        delta="—" if d["on_both"] is None else f'{d["on_both"]:+.2f}'
        lines.append(f'|{NAMES[m]}|{len(d["gain"])}|{len(d["loss"])}|{d["both"]}|{d["neither"]}|{delta}|')
    lines+=["","## 同一网络、同一实际风险的一步反事实","",
            "|模型|匹配的均方风险|正违反样本数|局部权重总变差|critic 梯度夹角|Adam 更新夹角|",
            "|---|---:|---:|---:|---:|---:|"]
    for m,d in diagnostics.items():
        lines.append(f'|{NAMES[m]}|{d["matched_r2"]:.6f}|{d["positive"]}|{d["force_tv"]:.4f}|'
                     f'{d["grad"]["angle_deg"]:.2f}°|{d["adam"]["angle_deg"]:.2f}°|')
    lines+=["","每行在该模型冻结末点上，比较实际局部权重和改用均匀权重、同时调整预算使校准尺度相同的结果。对相同样本完整反传，复用同一 Adam 历史。仅检验一个更新方向，不等于重新训练的因果对照。"]
    (OUT/f"table_{n}.md").write_text("\n".join(lines)+"\n")
    return summary


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--graphs-only",action="store_true")
    parser.add_argument("--steps",nargs="+",type=int,default=(3000,10000))
    args=parser.parse_args()
    graph_tables()
    if not args.graphs_only:
        for n in args.steps:
            audit(n)
