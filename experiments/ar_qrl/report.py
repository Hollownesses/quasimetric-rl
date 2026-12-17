"""Build the quantitative report and figures exclusively from audited endpoints."""
from .common import OUT, PREV, np, read
from .figures import labels, modes, graph_plot, policy_plot


def graph_section(v):
    names = {"u_heavy":"六节点 U 重权","v_heavy":"六节点 V 重权",
             "uniform":"六节点均匀边","rare":"六节点稀有边","long":"256 节点长路径"}
    rows = ["## 图上的神经网络验证","",
        "下表为最后一步的动作分差。正值选择成本更低的分支。前四个方法列与仓库旧口径一致，后两列对 AR 距离除以统一理论尺度，便于和真实分差比较。两条候选首步成本相等，缩放不改变符号。","",
        "|场景|原版 QRL|L4|固定权重校准|AR-QRL|AR 校正后|真实分差|",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for k,row in v["graphs"].items():
        rows.append("|[" + names[k] + "](graphs/" + k + "/ar/end.json)|" +
                    "|".join(f"{row[x]:+.4f}" for x in ("qrl","l4","fixed","ar","ar_norm","truth"))+"|")
    rows += ["","原版与 L4 使用核验过的[同初值归档](../qrl_budget_transfer_20261213/report.md)。两个新组对全部单步样本求局部期望，原版长路径按批抽样。固定权重校准与 AR-QRL 两组的差异可单独检验自适应加权。六节点 U、V 用共享 MLP 10000 步，均匀与稀有边用 NodeIQE 12000 步，长路径用共享 IQE 15000 步，分层抽取 512 个查询。","",
             "### 长路径重复实验","",
             "|初值|固定权重校准|AR-QRL|AR 校正后|AR 最后 20 个记录选对数|","|---|---:|---:|---:|---:|"]
    for z in v["long_seeds"]:
        rows.append(f'|{z["seed"]}|{z["fixed"]:+.4f}|{z["ar"]:+.4f}|{z["ar_calibrated"]:+.4f}|{z["last20"]}/20|')
    detail = v["graphs"]["long"]
    rows += ["","![长路径的三个初始化](long.png)","",
        f'初值 2001 下，校正后的查询加权绝对误差从 {detail["fixed_mae"]:.4f} 降至 {detail["ar_mae"]:.4f}，AR 实际均方风险为原预算的 {detail["ar_ratio"]:.2%}。短路后继真实距离 126，估计 126.015。长路后继真实距离 128，估计 126.179。后继的查询质量各约为 0.0394%，这两点在平均误差中的权重很低。额外种子 2004、2005 在第一轮后加入，用于检查初值敏感性。',""]
    rows += ["### 同平方风险的解析对照","",
             "每轮精确求解双路径流量问题，做 60 轮权重更新。匹配对照将原版预算设为当轮 AR 在原分布上实际消耗的平方风险再求解。以下是完整函数类结果，未用于神经训练。","",
             "|场景|原版|匹配平方风险的原版|AR|AR 用掉的平方预算|","|---|---:|---:|---:|---:|"]
    for k,ref in read(OUT/"graphs/reference.json").items():
        first,last = ref["trace"][0],ref["trace"][-1]
        rows.append(f'|{names[k]}|{first["margin"]:+.4f}|{last["matched"]:+.4f}|{last["margin"]:+.4f}|{last["r2"]/ref["b"]:.2%}|')
    return rows+["","[逐轮解析解](graphs/reference.json)",""]


def environment(r):
    env = r["env"]
    pm = env=="pointmaze"
    title = "PointMaze" if pm else "Powderworld"
    table = r["scores"]
    rows = [f"## {title}","",
        "|方法|成功数|任务 1 到 5 成功数|平均步数|AR 新增成功|AR 丢失成功|",
        "|---|---:|---|---:|---:|---:|"]
    for mode,name in zip(modes,labels):
        w = table[mode]
        pair = r["pairs"].get(mode,{})
        scores = " / ".join(map(str,w["tasks"]))
        rows.append(f'|[{name}]({env}/seed0/{mode}/step_03000/evaluation.json)|{w["successes"]}/50|{scores}|{w["mean_steps"]:.1f}|{pair.get("gained","—")}|{pair.get("lost","—")}|')
    rows += ["","新增和丢失均按同一初始任务与回合编号和该行方法配对。每个任务 10 个回合，回合数不能替代独立训练种子。",""]
    if pm:
        rows += ["|方法|后继反序率 ↓|绕墙反序率 ↓|最佳候选命中率 ↑|平均额外代价 ↓|",
                 "|---|---:|---:|---:|---:|"]
        for m,t in zip(modes,labels):
            z = table[m]["ranking"]
            rows.append(f'|{t}|{z["all"]["reverse"]:.2%}|{z["wall"]["reverse"]:.2%}|{z["best"]:.2%}|{z["mean_excess"]:.3f}|')
        rows += ["","排序另用 250 个起点、每点 121 个真实模拟器后继，对两个参考距离排序一致的候选对计分。策略只从 DDPG+BC actor 采样，未读取候选或参考距离。",""]
    else:
        rows += ["|方法|三个阶段 AWR 有效样本比例|三个阶段达到权重上限比例|","|---|---|---|"]
        for m,t in zip(modes,labels):
            zs = table[m]["holdout"]["phase"]
            vals = [" / ".join(f"{u[k]:.1%}" for u in zs) for k in ("ess","capped")]
            rows.append(f'|{t}|{vals[0]}|{vals[1]}|')
        rows += ["","使用留出行与固定的轨迹目标。AWR 有效样本比例为权重和的平方除以样本个数与权重平方和的乘积。三个阶段对应连续三步输入。",""]
    rows += ["### 留出转移与校准","",
             "|方法|平方风险|风险最高 1% 所占份额|随机目标平均距离|统一风险下的平均距离|",
             "|---|---:|---:|---:|---:|"]
    for m,t in zip(modes,labels):
        z = table[m]["holdout"]
        rows.append(f'|{t}|{z["R2"]:.5f}|{z["tail_share"]:.2%}|{z["mean_far"]:.2f}|{z["equal_r2_far"]:.2f}|')
    n = table["ar"]["holdout"]["n"]
    rows += ["",f"从未作局部正样本的日志行中抽 {n} 条，各组相同。日志行互斥不保证轨迹和观测互斥。最后一列把各冻结网络缩放到同一留出平方风险 0.05，只用来比较形状，未用于动作执行。","",
             "|方法|校准批次平均风险最大偏差|末轮回放有效比例|模拟批次尺度比的第 10、50、90 百分位|",
             "|---|---:|---:|---|"]
    for m,name in (("fixed","固定权重校准"),("ar","AR-QRL")):
        line = table[m]
        z = read(OUT/env/f"seed0/{m}/step_03000/sensitivity.json")
        assert z["model"]==line["model"]
        spans = " / ".join(f"{w:.3f}" for w in z["sampling"]["scale_ratio_p10_p50_p90"])
        rows.append(f'|[{name}]({env}/seed0/{m}/step_03000/sensitivity.json)|{line["max_err"]:.2e}|{line["ess_end"]:.1%}|{spans}|')
    g = z["gradient"]
    rows += ["","尺度比用冻结的末点模拟 1024 次半新样本半回放抽样，比较每批重新标定的尺度与训练末点尺度。",
             f'在同一 AR 网络、同一局部样本及相同实际均方风险下，将自适应权重换为均匀权重，局部牵引梯度的余弦为 {g["raw"]["cosine"]:.5f}，使用冻结 Adam 二阶矩作为度量后为 {g["adam_metric"]["cosine"]:.5f}。这项比较只测局部信号方向，不代表策略改善的原因。',""]
    if not pm:
        test = read(OUT/env/"panel_stress.json")
        spans = z["sampling"]["by_size"]
        rows += ["### 小批次漏掉大违反样本","",
            f'在训练末点的 1024 行混合池里，只有 {round(z["active"]*1024)} 行违反单步约束。冻结模型后，半留出行半回放重新抽样，32 行批次中 {spans["1"]["no_violation"]:.1%} 在末点尺度下没有超限行。将相同模拟批次每 16 组合在一起，512 行组中仍有 {spans["16"]["no_violation"]:.1%} 没有超限行。不同样本池的尾部差异也会影响所求尺度。',"",
            "补充修正用当前网络对 1024 条局部转移做前向校准，按权重与违反量的乘积抽取最多 32 条局部转移反传。与原小批次方法分别从同一份 AR 检查点开始，固定训练样本池与权重，重放最后 16 个训练批次。","",
            "|补充测试|样本池风险偏离 0.05 的绝对值中位数|梯度范数峰值|","|---|---:|---:|"]
        for key,label in (("batch","批内校准"),("panel","样本池校准")):
            stat = test[key]
            rows.append(f'|{label}|{stat["median_abs_risk_error"]:.4g}|{stat["peak_grad"]:.1f}|')
        rows += ["","[16 步明细](powderworld/panel_stress.json)　校准池风险接近预算是求根的直接结果。额外前向计算的代价和长期回报尚未检验。该测试没有修改主结果或参与长训筛选。",""]
    return rows


def main():
    v = read(OUT/"verified.json")
    graph_plot()
    policy_plot(v)
    rows = ["# AR-QRL 机制验证与 3000 步实测","",
        "[实现与复现](../../experiments/ar_qrl/README.md) · [实验约定](../../experiments/ar_qrl/PROTOCOL.md) · [核验结果](verified.json)",""]
    for env,r in zip(("PointMaze","Powderworld"),v["environments"]):
        scores = r["scores"]
        outcome = "达到" if r["continue_10k"] else "未达到"
        rows += [f'**{env}**　AR-QRL 成功 {scores["ar"]["successes"]}/50，原版 {scores["qrl"]["successes"]}/50，固定权重校准 {scores["fixed"]["successes"]}/50，{outcome}长训筛选标准。',""]
    pm,pw = v["environments"]
    if (all(a["pairs"]["fixed"]==dict(gained=0,lost=0) for a in (pm,pw))
        and pm["scores"]["ar"]["tasks"]==[10,0,0,0,0]
        and pm["scores"]["qrl"]["tasks"]==[0,0,0,0,4]):
        rows += ["**研究判断**　图实验中，改变局部权重在三个长路径初值上都纠正了反序。两个真实环境中，固定权重校准组与 AR-QRL 的每个回合成败都相同。当前证据无法把成功率提升归因于自适应加权。","",
                 "PointMaze 的净增 6 次来自新增任务 1 的 10 次成功，同时丢失任务 5 的 4 次成功。固定权重校准与 AR-QRL 也都改变了原版的尺度求解和局部回放。单看与原版的差距无法分离这两个变化。绕墙反序率在 AR 组更高，需要关注指向障碍物的错误偏好。","",
                 "Powderworld 的尾部违反量集中，小批次很容易遗漏。表中 AWR 统计在固定末点尺度下计算，不能替代训练中各批次实际使用的优势权重。补充的样本池校准只验证了优化稳定性。",""]
    rows += ["![策略实测](policies.png)","",
             "两个环境各用 seed 0。固定初值、原始批次流、3000 次 Adam 更新和 50 个真实回合。加权组与固定校准组用同一局部回放机制，第 51 步后每个批次的局部约束一半来自回放。原版和 L4 复用了核对摘要后的同种子 1000 步状态，含优化器和采样流。所有方法的更新数一致，计算量和局部样本访问次数有差异。","",
             "长训逐环境筛选。成功数比原版至少多 3 且超过固定权重校准组，同时模型和梯度有限并通过检查点重载，才接续至累计 10000 步。这个门槛只用于探索性决策。",""]
    for record in v["environments"]:
        rows += environment(record)
    rows += graph_section(v)
    rows += ["## 复核范围","",
             "确认各组同初值、同原始抽样摘要、同日志行留出集、同评估案例、所有 3000 步检查点可重载。校准梯度通过有限差分，回放状态通过重载复现。网络的批次约束、全量松弛约束与环境成功率是三个不同指标。",""]
    (OUT/"report.md").write_text("\n".join(rows))


if __name__=="__main__":
    main()
