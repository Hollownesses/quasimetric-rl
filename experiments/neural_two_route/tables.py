"""Generate complete numerical tables; interpretation belongs in report.md."""
import argparse
import json
from pathlib import Path

NAMES = dict(six_cheap_background='六节点·便宜侧重权',
             six_expensive_background='六节点·昂贵侧重权', long_source='32+32 步·源查询')


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('output', type=Path)
    out = parser.parse_args().output
    results = json.loads((out / 'results.json').read_text()); assert results['completed']
    rows = results['runs']; lines = ['# 固定预算全部结果', '',
        '这是 `results.json` 的完整表格化读数，不选择最佳 checkpoint。概率为归一化候选流策略在起点选择便宜路线的概率。', '',
        '## 完整神经 d/w/u：末步', '',
        '| 问题 | Seed | 便宜概率 | 源执行成本 | D | P | H | 源距离 | 最小占用覆盖比 | 完整通过 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|']
    for r in rows:
        if r['spec']['arm'] != 'full': continue
        s, f = r['spec'], r['final']
        lines.append(f'| {NAMES[s["problem"]]} | {s["seed"]} | {f["cheap_probability"]:.6f} | {f["source_cost"]:.6f} | {f["D"]:.6g} | {f["P"]:.6g} | {f["H"]:.6g} | {f["d_source"]:.6f} | {f["occupancy_coverage_min"]:.6g} | {"是" if f["full_pass"] else "否"} |')
    lines += ['', '## 完整神经 d/w/u：末 6,000 次实际迭代', '',
              '通过占比不额外要求 P 的极差；“稳定完整”同时要求完整判据始终满足和 P 极差≤0.01 C*。', '',
              '| 问题 | Seed | 决策通过占比 | 输运通过占比 | Operational 占比 | 完整通过占比 | P 极差 | 极差上限 | 稳定完整 | 末步额外证书 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|']
    for r in rows:
        if r['spec']['arm'] != 'full': continue
        s, f, t = r['spec'], r['final'], r['tail']
        fractions = ' | '.join(f'{100*t[k+"_pass_fraction"]:.2f}%' for k in ('decision', 'transport', 'operational', 'full'))
        lines.append(f'| {NAMES[s["problem"]]} | {s["seed"]} | {fractions} | {t["P_range"]:.6g} | {t["P_range_limit"]:.6g} | {"是" if t["stable_full"] else "否"} | {"是" if f["certificate_pass"] else "否"} |')
    lines += ['', '## 固定 d=0 神经输运对照', '',
              '此臂的目标参考为 C*（1.125 / 1.3525 / 32），完整臂为 0。“完整通过”在此仅表示对照臂自己的流/决策/目标判据，不表示学到了距离。', '',
              '| 问题 | Seed | 便宜概率 | D | P | 末步 Operational | 末步对照完整 | 末段 Operational 占比 | P 极差 | 稳定对照完整 |',
              '|---|---:|---:|---:|---:|:---:|:---:|---:|---:|:---:|']
    for r in rows:
        if r['spec']['arm'] != 'fixed_zero': continue
        s, f, t = r['spec'], r['final'], r['tail']
        lines.append(f'| {NAMES[s["problem"]]} | {s["seed"]} | {f["cheap_probability"]:.6f} | {f["D"]:.6g} | {f["P"]:.6g} | {"是" if f["operational_pass"] else "否"} | {"是" if f["full_pass"] else "否"} | {100*t["operational_pass_fraction"]:.2f}% | {t["P_range"]:.6g} | {"是" if t["stable_full"] else "否"} |')
    lines += ['', '## 辅助距离贪心策略', '',
              '按 c(s,a)+d(s_next,g) 选择动作；这不是预定的归一化流主策略。这里源之外的非终点均只有一个可执行动作，所以源动作确定整条路线。', '',
              '| 完整神经问题 | Seed | 贪心便宜概率 | 昂贵评分减便宜评分 |',
              '|---|---:|---:|---:|']
    for r in rows:
        if r['spec']['arm'] != 'full': continue
        s, f = r['spec'], r['final']
        lines.append(f'| {NAMES[s["problem"]]} | {s["seed"]} | {f["greedy_cheap_probability"]:.1f} | {f["greedy_margin"]:.6g} |')
    lines += ['', '## 固定预算与运行时间', '',
              '| 问题 | 臂 | Seed | 联合梯度调用 | 校正更新 | 运行秒数（含该次首次编译） |',
              '|---|---|---:|---:|---:|---:|']
    for r in rows:
        s = r['spec']
        lines.append(f'| {NAMES[s["problem"]]} | {s["arm"]} | {s["seed"]} | {r["gradient_calls"]:,} | {r["iterations"]:,} | {r["runtime_seconds"]:.2f} |')
    lines += ['', f'合计 {results["total_gradient_calls"]:,} 次联合梯度调用；总训练脚本墙钟 {results["runtime_seconds"]:.2f} 秒，含预检和序列化。相同形状的后续 seed 复用 JIT 编译，因此单次运行时间不能单独视为训练吞吐比较。', '']
    (out / 'tables.md').write_text('\n'.join(lines))
    for name in NAMES:
        subset = [r for r in rows if r['spec']['problem'] == name and r['spec']['arm'] == 'full']
        print(name, {key: sum(r['final'][key + '_pass'] for r in subset) for key in ('decision', 'transport', 'operational', 'full')},
              'stable_full', sum(r['tail']['stable_full'] for r in subset))


if __name__ == '__main__': main()
