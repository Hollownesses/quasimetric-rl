"""Paired correction reporting; failed and unmeasured cases remain in denominators."""
import csv
from pathlib import Path

from .io import read_json, write_json


def collect(root):
    root = Path(root)
    matrix_file = root / "matrix.json"
    if matrix_file.exists():
        slots = read_json(matrix_file)["runs"]
        paths = [(root / slot["path"], slot) for slot in slots]
    elif (root / "run.json").exists():
        paths = [(root, {})]
    else:
        paths = [(p.parent, {}) for p in sorted((root / "runs").glob("*/run.json"))]
    rows = []
    for path, slot in paths:
        if not (path / "run.json").exists():
            rows.append(dict(run=str(path.relative_to(root)), label=slot.get("label"),
                             status=slot.get("status", "not_started"), seed=slot.get("seed"),
                             task_id=slot.get("task_id"), evaluation_status="not_evaluated"))
            continue
        run = read_json(path / "run.json")
        t = run["task_config"]
        row = dict(run=str(path.relative_to(root)), task_id=run["task_id"], label=run["label"],
                   method=run["method"], family=t.get("family", "two_route"), nodes=t.get("nodes", 256),
                   arm=t.get("arm", "cheap"), task_seed=t.get("seed", 0), seed=run["seed"],
                   sampler_seed=run["sampler_seed"], status=run["status"],
                   sampling=run.get("sampling", "iid"),
                   evaluation_status=run.get("evaluation_status", "not_evaluated"), steps=run["steps"],
                   budget_changed=run["budget_changed"], transition_samples=run["transition_samples"],
                   gradient_evaluations=run["gradient_evaluations"], seconds=run["training_seconds"],
                   parameters=run["parameters"], edge_hash=run["edge_hash"], query_hash=run["query_hash"],
                   unexposed_edges=run["unexposed_edges"])
        postprocess = run.get("postprocess", {})
        row.update(output_scale=postprocess.get("scale", 1.), raw_risk=postprocess.get("raw_risk"),
                   postprocess_edge_evaluations=postprocess.get("edge_evaluations", 0))
        if "data_access" in run:
            row.update(run["data_access"])
        if row["evaluation_status"] == "completed":
            evaluation = read_json(path / "evaluation.json")
            probe = evaluation["probes"][0]
            distance = evaluation["diagnostics"].get("distance", {})
            flow = evaluation["diagnostics"].get("flow", {})
            execution = evaluation["execution"]
            row.update(reference_mechanism=evaluation["primary_reference"]["mechanism"],
                       reference_margin=evaluation["primary_reference"]["margin"],
                       bad_probability=probe["bad_probability"], action_regret=probe["action_regret"],
                       corrected=probe["corrected"], decision_defined=probe["defined"],
                       strict_distance_reversal=distance.get("strict_wrong"), margin=distance.get("margin"),
                       risk=distance.get("risk"), risk_within_budget=distance.get("risk_within_budget"),
                       method_reference_mechanism=distance.get("method_reference", {}).get("mechanism"),
                       objective_gap=distance.get("objective_gap_to_full_class_reference"),
                       proper=execution["proper"], success=execution["success_probability"],
                       execution_regret=execution["regret"], expected_cost=execution["expected_cost"],
                       deficit=flow.get("D"), absorption=flow.get("absorption"), penalty=flow.get("P"),
                       current_H=flow.get("H"))
            maximum = evaluation["diagnostics"].get("calibrated_max")
            if maximum:
                row.update({"max_" + key: maximum[key] for key in
                            ("alpha", "optimal_alpha", "relative_objective_gap", "geometry_gap", "scale_gap",
                             "query_max_absolute_error", "query_weighted_absolute_error")})
        rows.append(row)
    return rows


def paired_summary(rows, baseline_label="qrl"):
    baseline = {(r.get("task_id"), r.get("seed"), r.get("sampler_seed")): r
                for r in rows if r.get("label") == baseline_label}
    summaries = {}
    for row in rows:
        if row.get("label") == baseline_label:
            continue
        label = row.get("label", "unknown")
        counts = summaries.setdefault(label, dict(planned=0, paired_evaluated=0,
            missing_or_incomplete=0, active_cases=0, inactive_cases=0,
            active_baseline_strict_errors=0, active_baseline_budget_feasible_errors=0,
            active_corrected=0, active_corrected_with_proper_execution=0,
            feasible_baseline_errors_corrected=0, active_baseline_not_reproduced=0,
            newly_wrong=0, undefined_new_policy=0, budget_changed=0, pairs=[]))
        counts["planned"] += 1
        original = baseline.get((row.get("task_id"), row.get("seed"), row.get("sampler_seed")))
        if (original is None or row.get("evaluation_status") != "completed" or
            original.get("evaluation_status") != "completed" or row.get("status") != "completed" or
            original.get("status") != "completed"):
            counts["missing_or_incomplete"] += 1
            continue
        counts["paired_evaluated"] += 1
        active = original["reference_mechanism"] == "active"
        strict_error = bool(original.get("strict_distance_reversal"))
        feasible_error = strict_error and bool(original.get("risk_within_budget"))
        corrected = bool(row.get("corrected")) and bool(row.get("decision_defined"))
        counts["active_cases"] += int(active)
        counts["inactive_cases"] += int(original["reference_mechanism"] == "inactive")
        counts["active_baseline_strict_errors"] += int(active and strict_error)
        counts["active_baseline_budget_feasible_errors"] += int(active and feasible_error)
        counts["active_corrected"] += int(active and strict_error and corrected)
        counts["active_corrected_with_proper_execution"] += int(active and strict_error and corrected and row["proper"])
        counts["feasible_baseline_errors_corrected"] += int(active and feasible_error and corrected)
        counts["active_baseline_not_reproduced"] += int(active and not strict_error)
        counts["newly_wrong"] += int(bool(original.get("corrected")) and bool(row.get("decision_defined")) and not corrected)
        counts["undefined_new_policy"] += int(not row.get("decision_defined"))
        counts["budget_changed"] += int(row.get("budget_changed") or original.get("budget_changed"))
        counts["pairs"].append(dict(task_id=row["task_id"], seed=row["seed"], mechanism=original["reference_mechanism"],
            baseline_bad_probability=original.get("bad_probability"), new_bad_probability=row.get("bad_probability"),
            bad_probability_reduction=(original["bad_probability"] - row["bad_probability"])
            if row.get("bad_probability") is not None and original.get("bad_probability") is not None else None,
            baseline_risk_feasible=original.get("risk_within_budget"),
            same_edge_stream=row.get("edge_hash") == original.get("edge_hash"),
            same_query_stream=row.get("query_hash") == original.get("query_hash")))
    for value in summaries.values():
        denominator = value["active_baseline_strict_errors"]
        value["conditional_correction_rate"] = value["active_corrected"] / denominator if denominator else None
        value["interpretation"] = "conditional description; signs and feasibility alone are not a neural mechanism certificate"
    return summaries


def _fmt(value):
    if value is None:
        return "—"
    if isinstance(value, float):
        return "%.5g" % value
    return str(value)


def write_report(root, baseline_label="qrl", plot=True):
    root = Path(root)
    rows = collect(root)
    summary = paired_summary(rows, baseline_label)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with (root / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    write_json(root / "paired.json", summary)
    lines = ["# 平方松弛神经机制诊断报告", "",
             "本报告保留所有计划运行、失败及未完成项。短预算接入验证不构成方法有效性结论。", "",
             "参考标签来自完整生成图的线性推远目标；它不是神经网络已达到该最优解的证书。"
             "先检查基线反序、实测预算和配对干预，再解释纠错。基线未复现错选不记为方法通过。", "",
             "若启用输出可行化，原始风险、统一缩放系数与额外日志访问量单独保存在 summary.csv 和 run.json；"
             "该步骤只使用训练日志的一步约束，不使用参考策略或最短路标签。", "",
             "| 方法 | 计划 | 完整配对 | 机制激活 | 基线严格错选 | 其中预算可行 | 已纠正 | 纠正且可到达 | 新增错误 | 未定义策略 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    keys = ["planned", "paired_evaluated", "active_cases", "active_baseline_strict_errors",
            "active_baseline_budget_feasible_errors", "active_corrected", "active_corrected_with_proper_execution",
            "newly_wrong", "undefined_new_policy"]
    for label, values in summary.items():
        lines.append("| " + label + " | " + " | ".join(_fmt(values[k]) for k in keys) + " |")
    lines.extend(["", "纠正率的条件分母、未复现数量、配对采样校验和预算变更记录见 paired.json。"
                  "‘已纠正’包含未达预算基线的描述性比较；不能全部归因于规定预算的平方松弛。", "",
                  "基线目标差和各自预算下的参考标签也必须检查。若紧预算参考已经不反序、神经网络仍错选，"
                  "或神经目标离完整函数类参考很远，当前归因仍未完成。没有自动的‘机制已修复’总开关。", "",
                  "| 运行 | 主参考 | 本方法参考 | 状态 | 步数 | 错分支概率 | 动作 regret | 执行 regret | 风险 | 评分差 | 全类目标差 |",
                  "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|"])
    for row in rows:
        keys = ["run", "reference_mechanism", "method_reference_mechanism", "status", "steps", "bad_probability", "action_regret",
                "execution_regret", "risk", "margin", "objective_gap"]
        lines.append("| " + " | ".join(_fmt(row.get(k)) for k in keys) + " |")
    lines.extend(["", "方法采用已记录后继可用的原生策略；当前未训练额外 actor。"
                  "完整指标、正部亏损与候选流保存在各运行的 evaluation.json。"
                  "成本真值仅用于任务核验和训练后的评价，不进入神经训练。", ""])
    if plot and any(row.get("bad_probability") is not None for row in rows):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        measured = [row for row in rows if row.get("bad_probability") is not None]
        fig, ax = plt.subplots(figsize=(max(8, min(22, .55 * len(measured))), 4))
        ax.bar(range(len(measured)), [row["bad_probability"] for row in measured])
        ax.set_xticks(range(len(measured)))
        ax.set_xticklabels(["%s/%s/%s/s%s" % (r["nodes"], r["arm"], r["label"], r["seed"]) for r in measured], rotation=70, ha="right", fontsize=7)
        ax.set_ylabel("Strictly suboptimal\nfirst-action probability")
        ax.set_ylim(0, 1.05)
        ax.set_title("Individual runs; no cross-seed uncertainty estimate")
        fig.tight_layout()
        fig.savefig(root / "decisions.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        lines.extend(["![各运行的次优分支概率](decisions.png)", ""])
    (root / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return dict(runs=len(rows), comparisons=summary, report=str(root / "report.md"))
