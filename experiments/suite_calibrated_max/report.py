"""Post-training optimization-first report, using unchanged public evaluations."""
import argparse
import csv
from pathlib import Path

import numpy as np

from mechanism_suite.data import LoggedGraph
from mechanism_suite.io import read_json, write_json
from mechanism_suite.references import shortest_to_goal
from mechanism_suite.report import collect, paired_summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    root = parser.parse_args().root.resolve()
    comparison = root / "comparison"
    selection = read_json(root / "selection.json")
    matrix = read_json(comparison / "matrix.json")
    assert matrix["status"] == "completed"
    checks = read_json(comparison / "checkpoint_rechecks.json")
    assert len(checks) == 20 and all(row["identical"] for row in checks)
    case = comparison / "cases/fixed_graph"
    data = LoggedGraph.load(case / "train/log.npz")
    structure = read_json(case / "evaluation/structure.json")
    truth = shortest_to_goal(data, int(data.goals[0]))
    roles = {int(data.goals[0]): "goal", structure["source"]: "probe_source"}
    for branch, edges in zip(("cheap", "expensive"), structure["branch_edges"]):
        for position, edge in enumerate(edges, 1):
            roles.setdefault(int(data.dst[edge]), "%s_successor_%d" % (branch, position))
    rows = collect(comparison)
    new = []
    for row in rows:
        if row["label"] != "calibrated_max":
            continue
        run = read_json(comparison / row["run"] / "run.json")
        e = read_json(comparison / row["run"] / "evaluation.json")
        d = e["diagnostics"]["calibrated_max"]
        values = np.asarray(e["diagnostics"]["distance"]["goal_values"])
        errors = abs(truth - values)
        tail = d["last_1000_snapshot_summary"]
        diagnostic = dict(seed=row["seed"], role="development" if row["seed"] == 2001 else "paired",
            alpha=d["alpha"], optimal_alpha=d["optimal_alpha"], objective_gap=d["objective_gap"],
            relative_objective_gap=d["relative_objective_gap"], geometry_gap=d["geometry_gap"], scale_gap=d["scale_gap"],
            query_max_absolute_error=d["query_max_absolute_error"],
            query_weighted_absolute_error=d["query_weighted_absolute_error"],
            tail=tail, coarse_objective_gate=tail["relative_objective_gap"]["max"] <= .02,
            strict_distance_gate=tail["query_max_absolute_error"]["max"] < .025,
            margin=row["margin"], bad_probability=row["bad_probability"], corrected=row["corrected"],
            proper=row["proper"], cost=row["expected_cost"], regret=row["execution_regret"],
            seconds=run["training_seconds"], data_access=run["data_access"],
            largest_errors=[dict(role=roles[int(i)], state=int(i), query_mass=float(data.mu[0,i]),
                                 truth=float(truth[i]), calibrated=float(values[i]), error=float(errors[i]))
                            for i in np.argsort(-errors)[:5]])
        new.append(diagnostic)
    new.sort(key=lambda row: row["seed"])
    resources = []
    for label in ("qrl", "qrl_tight", "local_complementarity", "calibrated_max"):
        members = [r for r in rows if r["label"] == label]
        resources.append(dict(label=label, runs=len(members), updates_each=15000, gradients_each=15000,
            sampled_transitions_each=7680000, sampled_queries_each=7680000,
            loss_constraint_pair_evaluations_each=3855000 if label == "calibrated_max" else 7680000,
            parameters=sorted({r["parameters"] for r in members}),
            training_seconds_sum=sum(r["seconds"] for r in members),
            training_seconds_min=min(r["seconds"] for r in members),
            training_seconds_max=max(r["seconds"] for r in members),
            reused_runs=0 if label == "calibrated_max" else 5))
    assertions = {
        "all_runs_complete": len(rows) == 20 and all(r["steps"] == 15000 and r["status"] == "completed" for r in rows),
        "all_query_streams_identical": len({r["query_hash"] for r in rows}) == 1,
        "all_edge_streams_identical": len({r["edge_hash"] for r in rows}) == 1,
        "all_task_ids_identical": len({r["task_id"] for r in rows}) == 1,
        "all_fixed_budgets": not any(r["budget_changed"] for r in rows),
        "all_checkpoint_rechecks_identical": all(r["identical"] for r in checks),
        "baseline_qualification_preserved": read_json(comparison / "baseline_qualification.json")["passed"],
    }
    assert all(assertions.values()), assertions
    summary = dict(new_method=new, development=selection["candidates"], selected=selection["selected"]["name"],
                   resources=resources, integrity=assertions,
                   paired_against_qrl=paired_summary(rows), paired_against_qrl_tight=paired_summary(rows, "qrl_tight"),
                   added_training_runs=8, added_neural_updates=120000,
                   development_wall_seconds=read_json(root / "development_time.json")["wall_seconds"],
                   paired_training_wall_seconds=matrix["new_training_wall_seconds"])
    write_json(root / "comparison_summary.json", summary)
    columns = ["seed", "role", "alpha", "objective_gap", "relative_objective_gap", "query_max_absolute_error",
               "query_weighted_absolute_error", "geometry_gap", "scale_gap", "coarse_objective_gate",
               "strict_distance_gate", "margin", "bad_probability", "cost", "regret", "seconds"]
    with (root / "optimization.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows({k: row[k] for k in columns} for row in new)

    corrected = sum(r["corrected"] and r["proper"] for r in new)
    coarse = sum(r["coarse_objective_gate"] for r in new)
    strict = sum(r["strict_distance_gate"] for r in new)
    lines = ["# 最大相对平方松弛接入 mechanism_suite", "",
        "2026-11-20。独立插件与套件训练、checkpoint、恢复和独立评价已接通；四个开发配置及冻结后的五种子配对结果均完成。"
        "全部使用现有 256 状态图、同一共享 MLP+IQE、15,000 次更新和固定末点。", "",
        "**先看优化：末点及末段快照的 2%% 完整目标门槛通过 %d/5，严格 0.025 最大查询距离误差门槛通过 %d/5。"
        "再看策略：纠错且完整执行 %d/5。** 两个优化门槛的意义不同，正确决策或较小的平均目标差不能替代逐查询恢复精度。" % (coarse, strict, corrected), "",
        "## 接入语义", "",
        "插件 `mechanism_suite.plugins.calibrated_max` 优化 `-E_mu d + 5 max_e[d(e)/c_e-1]_+²`。"
        "每步精确使用全部 257 条日志边，查询仍为原分层随机批次 512；末点除以全支持尺度 alpha 后，通过原公共策略与完整执行入口评价。"
        "完整转移支持钩子只给观测、后继、成本，没有节点 ID、完整查询质量、路径或动作标签。"
        "没有将目标改成批次最大值，没有加排序项，也没有使用 QRL 的风险预算可行化。", "",
        "距离网络沿用隐藏层 (64,64)、GELU/LayerNorm、IQE latent_dim=64、component_dim=8。"
        "新方法 8,769 个参数，QRL 多一个乘子参数，局部互补共 18,499 个参数。这里扩大的是状态图规模，未另增网络宽度。"
        "初始化、采样与原方法更新语义已核验；原 QRL 及局部互补基线和公共纠错阈值均保留。", "",
        "## 开发选择先于配对结果", "",
        "仅用 seed 2001 调整学习率和衰减。四个候选都在第 15,000 步评价，按完整目标差距最小选择，不读取动作结果。"
        "冻结 `%s` 后才训练 2004/2005/2006/2007；开发末点复用，不另选 checkpoint。" % selection["selected"]["name"], "",
        "| 开发配置 | 目标相对差 | 最大查询误差 |", "|---|---:|---:|"]
    for r in selection["candidates"]:
        lines.append("| %s | %.6f%% | %.6f |" % (r["name"], 100*r["relative_objective_gap"], r["query_max_absolute_error"]))
    chosen_cfg = selection["selected"]["config"]
    lines += ["", "冻结配置：初始学习率 %.8g，前 %d 步保持，随后余弦衰减至 %.8g，衰减终点 %d；penalty=5。" %
        (chosen_cfg["lr"],chosen_cfg["lr_decay_start"],chosen_cfg["lr"]*chosen_cfg["lr_final_ratio"],chosen_cfg["lr_decay_end"]), "",
        "## 固定末点的优化与策略", "",
        "目标差是各自最大值罚目标与完整准度量解析最优值的差。该参照不假定 IQE 已实现完整类最优值，也不是神经全局最优证书。"
        "每 100 步保存原始距离快照，末段 1,000 步共 11 个点；仅称保存快照稳定，不声称逐步覆盖。", "",
        "| seed | 目标相对差 | 最大查询误差 | 加权绝对误差 | alpha | 动作差 | 次优概率 | 执行成本 |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in new:
        lines.append("| %d%s | %.6f%% | %.6f | %.6f | %.6f | %.6f | %.6g | %.6g |" %
            (r["seed"], "（开发）" if r["role"] == "development" else "",100*r["relative_objective_gap"],
             r["query_max_absolute_error"],r["query_weighted_absolute_error"],r["alpha"],r["margin"],r["bad_probability"],r["cost"]))
    lines += ["", "| seed | 目标差距 | 几何项 | 尺度项 | 末段目标相对差范围 | 末段最大距离误差范围 |",
              "|---|---:|---:|---:|---|---|"]
    for r in new:
        a,b = r["tail"]["relative_objective_gap"],r["tail"]["query_max_absolute_error"]
        lines.append("| %d | %.6g | %.6g | %.6g | %.6f%%–%.6f%% | %.6f–%.6f |" %
            (r["seed"],r["objective_gap"],r["geometry_gap"],r["scale_gap"],100*a["min"],100*a["max"],b["min"],b["max"]))
    lines += ["", "误差分解使用 `delta = alpha E_mu[D-d/alpha] + 5(alpha-alpha*)²`。"
              "逐状态误差及查询质量保存在 comparison_summary.json；低质量查询的显著误差可能只贡献很小的平均目标差。"
              "这份固定预算实验不能只因目标相对差小、尺度接近或动作正确就称为精确恢复。", "",
              "五个末点的最大误差都出现在昂贵分支的第一个后继，其真实剩余成本为 128，"
              "查询质量只有 0.1/254≈0.000393701。模型将它估为 126.007–126.084，几乎压到便宜分支的剩余成本附近。"
              "真实动作间隔为 2，学习到的间隔只有 0.092–0.116。尺度项已很小，剩余目标差主要来自几何低估。"
              "这是已观察到的局部精度缺口；当前记录不能进一步断言它只由优化造成或只由 IQE 表示限制造成。", "",
              "## 与现有三组对照的公平比较", "",
              "15 个旧对照逐位复制，训练设置与评估口径不变，按各自归档源码独立复核。"
              "宽预算 QRL (0.05) 为 5/5 选长路线，紧预算 QRL (0.0001) 为 5/5 选短路线；"
              "局部互补原生流策略仍为 0/5 纠正，不能替换成距离贪心。原双预算基线资格检验保持通过。", "",
              "最大值方法相对宽预算的公共纠错及完整执行见上表。相对紧预算新增错误：%d/5。"
              "开发 seed 单独标注，其他四个 seed 没有参与本轮配置选择。" % paired_summary(rows, "qrl_tight")["calibrated_max"]["newly_wrong"], "",
              "## 数据访问与耗时", "",
              "每个方法均为 15,000 次更新/梯度计算，采样器均读取 7,680,000 条转移与同数查询，边流与查询流哈希完全匹配。"
              "新方法不使用转移批次计算损失，而使用缓存的全支持：3,855,000 次边约束前向/反向、7,680,000 次查询距离梯度评估。"
              "另有每组 38,656 次快照查询前向和 257 次末点尺度扫描。前向计数不是磁盘读取次数，也不是 FLOPs。", "",
              "| 方法 | 参数量 | 每组损失约束评估量 | 五组训练耗时合计（秒） | 每组耗时范围（秒） |", "|---|---:|---:|---:|---:|"]
    for r in resources:
        lines.append("| %s | %s | %d | %.2f | %.2f–%.2f |" % (r["label"],str(r["parameters"])[1:-1],r["loss_constraint_pair_evaluations_each"],
            r["training_seconds_sum"],r["training_seconds_min"],r["training_seconds_max"]))
    lines += ["", "新开 4 个开发运行和 4 个未参与调参的配对运行，共 120,000 次更新。开发墙钟 %.2f 秒，"
              "新增配对训练墙钟 %.2f 秒；均使用两个单线程 CPU 进程。表中旧对照耗时来自原记录，"
              "新旧运行不在同一时间批次，不能据此作严格速度优劣结论。初始化包含在阶段墙钟中，未独立计时；"
              "独立评价与后处理时间另见 run.json。" %
              (summary["development_wall_seconds"],summary["paired_training_wall_seconds"]), "",
              "## 可复核产物", "",
              "- [冻结配置](../../configs/mechanism_suite/calibrated_max_comparison.json)、[预先协议](PROTOCOL.md)、[开发选择](selection.json)。",
              "- [插件](../../mechanism_suite/plugins/calibrated_max.py)、[复用套件入口的实验脚本](../../experiments/suite_calibrated_max/run.py)。",
              "- [优化与配对明细](comparison_summary.json)、[优化 CSV](optimization.csv)、[公共完整比较](comparison/report.md)、[20 个末点独立重载](comparison/checkpoint_rechecks.json)。",
              "- [优化曲线](optimization.png)。曲线来自固定快照，不用最优中途值替代末点。", "",
              "复现本轮（输出目录须不存在，依赖与套件相同）：", "", "```bash",
              "SUITE_PY=../quasimetric-rl/.venv/bin/python",
              "$SUITE_PY -m experiments.suite_calibrated_max.run screen --root results/suite_calibrated_max_reproduction",
              "$SUITE_PY -m experiments.suite_calibrated_max.run freeze --root results/suite_calibrated_max_reproduction",
              "$SUITE_PY -m experiments.suite_calibrated_max.run compare --root results/suite_calibrated_max_reproduction",
              "$SUITE_PY -m experiments.suite_calibrated_max.report --root results/suite_calibrated_max_reproduction", "```", "",
              "结论限于现有单图、五个配对种子和固定预算；没有运行更大图或 OGBench。"]
    (root / "report.md").write_text("\n".join(lines) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    for r in new:
        e = read_json(comparison / ("runs/calibrated_max_s%d" % r["seed"]) / "evaluation.json")
        trace = e["diagnostics"]["calibrated_max"]["trace"]
        steps = [p["step"] for p in trace]
        label = str(r["seed"]) + (" (dev)" if r["role"] == "development" else "")
        axes[0,0].semilogy(steps,[max(p["relative_objective_gap"],1e-10) for p in trace],label=label)
        axes[0,1].semilogy(steps,[max(p["query_max_absolute_error"],1e-10) for p in trace],label=label)
        axes[1,0].plot(steps,[p["alpha"] for p in trace],label=label)
        axes[1,1].plot(steps[-11:],[p["query_max_absolute_error"] for p in trace[-11:]],label=label)
    axes[0,0].axhline(.02,color="black",ls=":",label="2% objective gate")
    axes[0,1].axhline(.025,color="black",ls=":",label="0.025 distance gate")
    axes[1,0].axhline(new[0]["optimal_alpha"],color="black",ls=":",label="analytic alpha")
    for ax,title in zip(axes.flat,["Complete objective: relative gap", "Maximum calibrated query error", "Global scale", "Last 1000 updates: saved snapshots"]):
        ax.set_title(title);ax.set_xlabel("Adam updates");ax.grid(alpha=.2);ax.legend(fontsize=7)
    fig.savefig(root / "optimization.png",dpi=160)
    fig.savefig(root / "optimization.pdf")
    plt.close(fig)
    print(dict(complete_runs=len(rows),new_method_coarse_gate=coarse,new_method_strict_gate=strict,corrected_and_proper=corrected))


if __name__ == "__main__":
    main()
