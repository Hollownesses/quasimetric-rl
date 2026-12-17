"""Rebuild report only from verified treatment and control outputs."""
from . import OUT
from .audit import run_path
from .figures import figures,NAMES
from experiments.ar_qrl.common import read,np
LABEL = {"ar":"样本池 AR-QRL","fixed":"样本池固定权重","qrl":"原始 QRL",
         "l4":"L4","prior_ar":"旧批内 AR-QRL","prior_fixed":"旧批内固定权重"}


def section(row):
    env = row["env"]
    scores = row["scores"]
    pair = row["pairs"]["fixed"]
    data = ["## "+NAMES[env],"",
        f'配对的 50 个回合中，自适应组独有成功 {pair["gained"]} 次，固定组独有成功 {pair["lost"]} 次，两组都成功 {pair["both"]} 次，都失败 {pair["neither"]} 次。',"",
        "|方法|成功数|成功率|任务 1 到 5 成功数|平均步数|","|---|---:|---:|---|---:|"]
    for key,t in LABEL.items():
        m = scores[key]
        hits = " / ".join(map(str,m["by_task"]))
        path = ("" if key in ("ar","fixed") else "../ar_qrl_20261213/")+env+"/seed0/"+key.replace("prior_","")+"/step_03000/evaluation.json"
        data.append(f'|[{t}]({path})|{m["successes"]}/50|{m["successes"]/50:.0%}|{hits}|{m["mean_steps"]:.1f}|')
    data += ["","|任务|AR 独有成功|固定组独有成功|净增|","|---|---:|---:|---:|"]
    for i,(g,l) in enumerate(zip(pair["gain_by_task"],pair["loss_by_task"])):
        data.append(f'|{i+1}|{g}|{l}|{g-l:+d}|')
    if env=="pointmaze":
        data += ["","### 后继排序","",
                 "|方法|总体反序率 ↓|绕墙反序率 ↓|最佳候选命中率 ↑|平均额外代价 ↓|",
                 "|---|---:|---:|---:|---:|"]
        for k in ("ar","fixed","qrl","l4","prior_ar"):
            s = scores[k]["ranking"]
            data.append(f'|{LABEL[k]}|{s["all"]["reverse"]:.2%}|{s["wall"]["reverse"]:.2%}|{s["best"]:.2%}|{s["mean_excess"]:.3f}|')
        data += ["","用 250 个初态、每点 121 个真实模拟器后继。只对两套参考距离排序一致的候选对统计反序率。执行策略为 DDPG+BC 的 actor，独立于参考距离。"]
        by_task = read(OUT/"pointmaze/branches.json")
        data += ["","### 逐任务核对距离排序与策略执行","",
                 "对照初态、目标、案例名后，取实际评估的每任务 10 个初态。在每个初态上用 critic 从 121 个候选里选择最优后继，统计它与参考最优候选并列或相同的次数。完整回合则使用 actor 连续输出动作。","",
                 "|任务|AR 候选命中|固定组候选命中|AR 整回合成功|固定组整回合成功|",
                 "|---|---:|---:|---:|---:|"]
        for i in range(5):
            data.append(f'|{i+1}|{by_task["ar"][i]["hit10"]}/10|{by_task["fixed"][i]["hit10"]}/10|{scores["ar"]["by_task"][i]}/10|{scores["fixed"]["by_task"][i]}/10|')
        data += ["","[逐任务候选明细](pointmaze/branches.json)　初态的候选命中衡量单步决策，无法反映整条轨迹上的决策质量，也不能直接识别动力学或策略拟合误差。"]
    else:
        data += ["","### 离散 AWR","",
            "|方法|三个阶段 AWR 有效样本比例|三个阶段的上限截断比例|","|---|---|---|"]
        for k in ("ar","fixed","qrl","prior_ar"):
            parts = scores[k]["holdout"]["phase"]
            ess,cap = (" / ".join(f'{v[z]:.1%}' for v in parts) for z in ("ess","capped"))
            data.append(f"|{LABEL[k]}|{ess}|{cap}|")
        data += ["","三个阶段对应连续三步输入。用固定轨迹目标和末点尺度计算，不能代表所有训练批次。"]
    data += ["","### 训练数值核验","",
        "|方法|池内风险最大偏差|平均超限行数|平均有效样本量|精确求和步数占比|梯度范数峰值|",
        "|---|---:|---:|---:|---:|---:|"]
    for k in ("ar","fixed"):
        x = scores[k]["train"]
        data.append(f'|{LABEL[k]}|{x["max_err"]:.2e}|{x["mean_active"]:.1f}|{x["pull_ess"]:.1f}|{x["exact_pct"]:.1f}%|{x["grad_peak"]:.1f}|')
    data += ["","统计第 51 至 3000 步。池内风险是按该组权重加权的局部平方风险。与 0.05 的偏差接近零是求根的直接结果。有效样本量取反传分布的概率平方和的倒数，能反映局部梯度是否集中在少量行上。","",
        "|方法|留出行平方风险|风险最高 1% 的份额|随机目标均距|统一风险后的均距|",
        "|---|---:|---:|---:|---:|"]
    for k in ("ar","fixed","prior_ar","prior_fixed","qrl"):
        z = scores[k]["holdout"]
        data.append(f'|{LABEL[k]}|{z["R2"]:.6f}|{z["tail_share"]:.2%}|{z["mean_far"]:.2f}|{z["equal_r2_far"]:.2f}|')
    data += ["",f'留出 {scores["ar"]["holdout"]["n"]} 条没有作为局部正样本抽取过的日志行，可能仍有重复观测或同轨迹样本。统一风险列只在诊断时缩放为相同的 0.05，未参与策略评估。',"",
        "|冻结模型|小批次无超限行占比|1024 行池无超限行占比|小批次尺度比 10/50/90 分位|池尺度比 10/50/90 分位|",
        "|---|---:|---:|---|---|"]
    for k in ("ar","fixed"):
        x = read(run_path(OUT,env,k)/"calibration.json")
        assert x["final"]==scores[k]["model"]
        s,l = x["small"],x["large"]
        q = lambda d:" / ".join(f"{v:.3f}" for v in d["p10_p50_p90"])
        data.append(f'|[{LABEL[k]}]({env}/seed0/{k}/step_03000/calibration.json)|{s["zero"]:.1%}|{l["zero"]:.1%}|{q(s)}|{q(l)}|')
    data += ["","同一末点上重复 1024 次抽样，使用留出行替换近期窗口，保留当前回放池。小批次使用一半新样本、一半分层重采样的回放样本。大池用 512 个新样本及全部 512 个回放样本，按训练时权重求解。尺度比为重算尺度除以末点尺度。此项隔离了估计器的抽样波动。",""]
    if env=="powderworld":
        data += ["### 留出风险的集中程度","","|模型|超限行数|最大一行的风险占比|去掉该行后的平方风险|","|---|---:|---:|---:|"]
        for k in ("ar","fixed"):
            with np.load(run_path(OUT,env,k)/"heldout.npz") as f:
                z = np.sort(np.maximum(f["local"]-1.,0.)**2)
            data.append(f'|{LABEL[k]}|{np.count_nonzero(z)}|{z[-1]/z.sum():.2%}|{z[:-1].mean():.4f}|')
        data += ["","最大一行的影响很大，不能把两个样本均值的差距直接当成总体差距。去掉该行只用于影响度分析。主表和所有策略成绩保留全部样本。",""]
    return data


def main():
    v = read(OUT/"verified_3000.json")
    figures(v)
    doc = ["# 样本池校准后，自适应加权能否单独改善策略？","",
        "[实现与复现](../../experiments/ar_qrl_panel/README.md) · [预定实验设置](../../experiments/ar_qrl_panel/PROTOCOL.md) · [配对核验](verified_3000.json)","",
        "|环境|自适应|固定权重|相对固定组|原始 QRL|长训筛选|","|---|---:|---:|---:|---:|---|"]
    for r in v:
        s = r["scores"]
        gate = "通过" if r["extend"] else "未通过"
        doc.append(f'|{NAMES[r["env"]]}|{s["ar"]["successes"]}/50|{s["fixed"]["successes"]}/50|{r["pairs"]["fixed"]["net"]*2:+d} 个百分点|{s["qrl"]["successes"]}/50|{gate}|')
    pm = v[0]
    if (pm["pairs"]["fixed"]["gain_by_task"]==[9,0,0,0,0] and pm["pairs"]["fixed"]["lost"]==0 and
        pm["pairs"]["prior_ar"]["gained"]==pm["pairs"]["prior_ar"]["lost"]==0):
        doc += ["","**PointMaze 的 9 次新增成功全部来自任务 1。** 本次 AR 和旧批内 AR 在 50 个回合中的成败完全相同。旧固定组成功 10 次，新固定组成功 1 次。因此，本轮有同池对照下的相对优势，但没有超过上版 AR 的成功数。旧组和新组的局部回放池大小也有变化，不宜单独归因于尺度估计方式。","",
                "在任务 1 的 10 个真实评估初态上，AR 的后继候选命中为 5 次，固定组为 8 次。任务 5 两组候选都命中 10 次，但策略都没有成功。当前证据不足以将策略增益归因于更准确的长程距离。"]
    if v[1]["scores"]["ar"]["successes"]==0:
        doc += ["","**Powderworld 的自适应组未取得回合成功。** 即使训练池满足 0.05 预算，留出行的局部风险仍明显超出预算。末点尺度对样本组成较敏感，详见下方留出风险分解。"]
    for row in v:
        env = row["env"]
        if row["extend"] and (OUT/env/"extension.json").exists():
            doc += ["",f'**{NAMES[env]} 长训**　已从两个 3000 步检查点安排接续，先训练和评估 AR，再训练和评估固定组。每组总计 10000 步。[作业状态]({env}/extension.json) · [训练日志](logs/{env}_10k.log) · [AR 进度]({env}/seed0/ar/step_10000/progress.json)。本报告中的成绩均来自 3000 步末点。']
    doc += ["","本轮独立收益取自适应与固定组之差。两组均采用相同的 1024 行样本池校准，唯一开关是回放转移的权重更新。两环境各一个训练种子，任务内回合共享训练模型，无法据此断言跨种子稳定性。","",
        "![配对成功次数](paired.png)","",
        "所有新组从相同初始化执行 3000 次 Adam 更新，前 50 步共用批内校准协议。已核验两组及上轮对照的初始化、原始批次序列、留出行、评估案例。新两组还核对预热后的优化器、网络和训练中每一步的池行摘要。抽取的反传行随权重变化。","",
        "沿用上轮的探索性规则，50 回合中至少比原始 QRL 多成功 3 次且超过本次固定组，通过数值检查后才延长到总计 10000 步。原版、L4 与旧批内组使用上轮归档；旧组与本轮的局部采样和前向计算量不同。","",
        "![校准与梯度](training.png)",""]
    for r in v:
        doc += section(r)
    doc += ["## 检查点说明","","初版结果导出器将预热步数和预热状态摘要写入同名字段。四组训练均已保存完整 3000 步状态，修正字段名后从原检查点重新导出，未重做任何优化步骤。逐组校验了训练文件摘要、网络及 Adam 重载、完整抽样流、回放记忆和评估模型标识。"]
    (OUT/"report.md").write_text("\n".join(doc))


if __name__=="__main__":
    main()
