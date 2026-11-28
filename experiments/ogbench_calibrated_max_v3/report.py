"""Read live status and write the fixed-endpoint comparison only when complete."""
import argparse
import json
from pathlib import Path
from experiments.ogbench_calibrated_max_v3.state import atomic_json, read, sha


def report(root):
    main = root / "main"
    p = read(main / "progress.json")
    config = read(main / "frozen_config.json")
    complete = (main / "COMPLETE").exists() and p["status"] == "complete"
    c = p.get("counters", {})
    median = p.get("median_recent_update_seconds")
    scans = c.get("separation_valid_pair_evaluations", 0) / 1000000
    estimate = None
    if median and scans and c.get("formal_evaluation_episodes"):
        estimate = (100000 * median + c.get("separation_seconds", 0) / scans * 104 +
                    c.get("evaluation_seconds", 0) / c["formal_evaluation_episodes"] * 3000 +
                    c.get("checkpoint_seconds", 0) / max(p.get("step", 0) / 500, 1) * 200) / 3600
    result = dict(status=p["status"], step=p.get("step", 0), target_steps=100000,
                  formal_comparison_complete=complete, mode=config["mode"],
                  last_checkpoint=read(main / "latest_checkpoint.json") if (main / "latest_checkpoint.json").exists() else None,
                  baseline_checkpoint_sha256=config["baseline_checkpoint_sha256"],
                  baseline_paired_success=read(Path(config["baseline_paired_summary"]))["overall_success"],
                  counters=c, estimated_total_hours_from_current_speed=estimate,
                  estimate_excludes_unmeasured_final_diagnostics=True)
    if complete:
        assert sha(main / "params_100000.pkl") == p["final_checkpoint_sha256"]
        result["max_paired_success"] = read(main / "paired_endpoint/summary.json")["overall_success"]
        result["paired_success_difference"] = result["max_paired_success"] - result["baseline_paired_success"]
    atomic_json(root / "comparison_summary.json", result)
    status = "已完成固定100k终点及评价" if complete else "正式100k对比未完成"
    text = f"# PointMaze 最大值方法：一致计算与完整恢复\n\n状态：**{p['status']}**，{p.get('step', 0):,}/100,000；{status}。\n\n"
    text += "最大风险值、选中边与梯度来自同一个 JAX value_and_grad 可执行程序；不再将256条边的前向结果与单边反传结果强行比较。每步仍以当前参数扫描全部百万条有效边。独立原生全量审计同时检查候选遗漏和实际训练风险值，门限仍为1e-4 + 1%×全量最大风险。\n\n"
    text += "每500个已提交更新原子保存模型、Adam、JAX/NumPy/Python及环境随机状态、采样摘要、计数和待执行阶段。异常先写FAILED/failure.json，再尝试保存一致的紧急检查点；独立监督进程覆盖原生崩溃和训练进程SIGKILL。旧11605失败记录完整保留。\n\n"
    text += "保持原QRL任务、数据、seed0、网络、batch1024、Adam3e-4、官方actor/动力学耦合、每10k评价及固定100k终点；仅缩短保存间隔。额外GPU搜索、CPU审计和保存开销单独记录，不是等计算资源对照。神经网络全局最优或收敛不能由成功率、内层门控通过推出。\n\n"
    text += "[实时状态](main/progress.json) · [最新完整检查点](main/latest_checkpoint.json) · [冻结设置](main/frozen_config.json) · [对比数据](comparison_summary.json)\n\n"
    if estimate is not None:
        text += f"当前速度外推总时长约 **{estimate:.1f}小时**，随机器负载变化；不作为完工承诺。\n\n"
    if complete:
        text += f"固定250例配对成功率：QRL {result['baseline_paired_success']:.1%}，最大值方法 {result['max_paired_success']:.1%}。\n\n"
    text += "| 实际访问/计算计数 | 数值 |\n|---|---:|\n"
    for key, value in c.items():
        text += f"| {key} | {value:,.3f} |\n" if isinstance(value, float) else f"| {key} | {value:,} |\n"
    (root / "report.md").write_text(text)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = report(args.output)
    print(json.dumps({k: v for k, v in result.items() if k != "counters"}, indent=2))


if __name__ == "__main__":
    main()
