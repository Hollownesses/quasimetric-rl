"""Generate the numerical tables from verified endpoints. No model selection."""
from .common import OUT,METHODS,read,save
from .theory import CASES,case,SCAN
import numpy as np


def build():
    verified=read(OUT/"verification.json")
    graph=OUT/"graphs"
    theo=read(graph/"theory.json")
    tools=(*METHODS,"bt16")
    label=dict(qrl="QRL",l4="L4",bt4="受限 κ=4",bt16="受限 κ=16")
    names=dict(u_heavy="U 重权",v_heavy="V 重权",rare="六节点稀有边",uniform="六节点均匀边", long="长路径 256")
    lines=["# 分叉与真实环境的逐项对照","","[摘要与解释](report.md) · [机器可读核验](verification.json) · [完整理论扫描](graphs/theory.json)",
        "","## 主比较和附加的图敏感性检验","",
        "分差为长路线首步成本加预测后继距离，再减短路线对应量，正数选择短路。κ=16 在理论扫描后选作附加检验，不替代主实验 κ=4。风险比为各方法自身风险除以预算，超过 1 代表未满足约束。均使用原始输出。","","|场景|方法|真实分差|理论分差|神经分差|实际所选路径成本|平方风险|自身风险比|相对理论距离的加权 MAE|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for scenario in CASES:
        d,st,b=case(scenario)
        costs=[d.costs[idx].sum() for idx in st["branch_edges"]]
        for m in tools:
            r=read(graph/scenario/m/"end.json")
            chosen=costs[0] if r["decision"]=="short" else costs[1] if r["decision"]=="long" else None
            lines.append("|%s|[%s](graphs/%s/%s/end.json)|%.2f|%+.6f|%+.6f|%s|%.8f|%.6f|%.6f|"%
             (names[scenario],label[m],scenario,m,costs[1]-costs[0],r["target"],r["margin"],
             f"{chosen:g}" if chosen is not None else "并列",r["risk"]["R2"],r["risk"]["ratio"],r["error_vs_theory"]))
    lines+=["","神经 MAE 对各自松弛下的理论解计算，并非对真实无松弛距离计算。同一场景的三组主方法和 κ=16 共享初值。长路径还核对了转移、查询采样摘要。","","## 预算系数与理论分差","","|方法|"+"|".join(names[k] for k in CASES)+"|","|---|"+"---:|"*len(CASES)]
    for m in SCAN:
        lines.append("|"+m+"|"+"|".join("%+.6f"%theo[c][m]["margin"] for c in CASES)+"|")
    for env in ("pointmaze","powderworld"):
        lines+=["","## "+env,"","|方法|任务1|任务2|任务3|任务4|任务5|合计|平均步数|对 QRL 新增 / 丢失|对 L4 新增 / 丢失|","|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        rows=verified[env]["rows"]
        for m,r in rows.items():
            lines.append("|[%s](%s/seed0/%s/evaluation.json)|%s|%d/50|%.2f|%d / %d|%d / %d|"%(label[m],env,m,
                "|".join(map(str,r["tasks"])),r["success"],r["steps"],r["wins"],r["losses"],
                r["vs_l4"]["wins"],r["vs_l4"]["losses"]))
        lines+=["","每个任务 10 个固定初态，失败按原生时限计入平均步数。风险由独立抽取的 %d 条训练日志转移一次汇总。"%rows["qrl"]["risk"]["n"],
             "","|方法|自身风险|自身风险比|原始平方风险|超额平方量均值|超过单边阈值比例|单步距离 P99|随机目标均距|末步乘子|",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for m,r in rows.items():
            p=r["risk"]
            lines.append("|[%s](%s/seed0/%s/result.json)|%.6f|%.3f|%.6f|%.6f|%.2f%%|%.4f|%.2f|%.4f|"%(label[m],
                env,m,p["own"],p["ratio"],p["R2"],p["mean_excess"],100*p["above"],p["quantiles"][2],
                p["random_goal_mean"],r["multiplier"]))
        if env=="pointmaze":
            lines+=["","首选命中指最低距离动作也达到细网格参考的最小值。每个起点有 121 个固定动作，250 个起点共有 876,214 对动作在两种网格上严格同序，其中 341,687 对与直线距离顺序相反。预测分差绝对值不超过 0.0001 记为并列。参考值仅用于诊断。"]
            lines+=["","|方法|首选命中|反序率|并列率|绕墙反序|其他反序|","|---|---:|---:|---:|---:|---:|"]
            for m,r in rows.items():
                p=r["ranking"]
                lines.append("|%s|%.2f%%|%.2f%%|%.2f%%|%.2f%%|%.2f%%|"%(label[m],100*p["best"],
                    100*p["all"]["reverse"],100*p["all"]["tie"],100*p["wall"]["reverse"],100*p["other"]["reverse"]))
        else:
            lines+=["","[AWR 探针](powderworld/actor_probe.json) 使用相同的 4,096 条真实日志转移，另按官方策略目标采样器抽取轨迹内目标。优势为当前距离减去后继距离，绝对值小于 0.01 记为近零。权重为 $\\min(100,\\exp(3A))$。等效样本比例为 $E[w]^2/E[w^2]$。这些量描述每个阶段的训练信号，不能用来断言未执行动作的好坏。",
                    "","|方法|阶段|数量|近零优势|绝对优势中位数|权重达到 100|等效样本比例|",
                    "|---|---|---:|---:|---:|---:|---:|"]
            for m, val in read(OUT/env/"actor_probe.json").items():
                for stage,s in zip(["选元素","选横坐标","选纵坐标"],val["stages"]):
                    lines.append("|%s|%s|%d|%.2f%%|%.5f|%.2f%%|%.2f%%|"%(label[m],stage,s["count"],
                         100*s["near_zero"],s["median_abs"],100*s["capped"],100*s["ess_fraction"]))
        lines+=["","### 在相同参数上比较局部梯度","",
                "在每个模型的固定末点上重算四个损失。所有相对量都以**同一末点**的原版局部梯度为参照。将前 16 个探针批次的参数梯度拼接后计算范数比和余弦。未乘入对偶变量，没有执行 Adam 更新。超阈风险份额按完整探针统计。"+f"[梯度数据]({env}/gradients.json)",
                "","|冻结模型|超阈样本贡献的平方风险份额|L4 范数比|L4 余弦|κ=4 范数比|κ=4 余弦|κ=16 范数比|κ=16 余弦|",
                "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for m,r in read(OUT/env/"gradients.json").items():
            scores="|".join("%.4f|%.7f"%(r["local"][alt]["norm_ratio"],r["local"][alt]["cosine"])
                            for alt in ("l4","bt4","bt16"))
            lines.append("|%s|%.4f%%|%s|"%(label[m],100*r["above_mass"],scores))
    (OUT/"tables.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    build()
