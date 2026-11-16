"""Assemble the report after all frozen runs and the independent audit finish."""
import argparse
import json
from pathlib import Path

NAMES = dict(six_cheap_background='六节点，便宜侧重权',
             six_expensive_background='六节点，昂贵侧重权', long_source='每路 32 步，仅源查询')


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('output', type=Path)
    out = parser.parse_args().output.resolve()
    results = json.loads((out / 'results.json').read_text()); audit = json.loads((out / 'audit.json').read_text())
    diagnostics = json.loads((out / 'diagnostics.json').read_text())
    landscape = json.loads((out / 'landscape.json').read_text())
    assert results['completed'] and audit['passed'] and audit['full_experiment_complete']
    assert len(results['runs']) == audit['checkpoint_count'] == 18 and len(landscape['learned_runs']) == 3
    full = [r for r in results['runs'] if r['spec']['arm'] == 'full']
    controls = [r for r in results['runs'] if r['spec']['arm'] == 'fixed_zero']
    stable = sum(r['tail']['stable_full'] for r in full)
    decision = sum(r['final']['decision_pass'] for r in full)
    transport = sum(r['final']['transport_pass'] for r in full)
    lookup = {r['spec']['id']: r for r in results['runs']}
    good = lookup['six_cheap_background__full__seed2002']
    lg = lookup['long_source__full__seed2001']
    lg2 = lookup['long_source__full__seed2002']; lg3 = lookup['long_source__full__seed2003']
    lines = [f'''# 锁定 ExtraAdam 配置的完整神经双路线检验

2026-11-16 启动。全部 18 组已完成；报告依据固定预算终点及全部末段迭代，不选择最佳 checkpoint。

**结论：完整神经方案已有成功实例，但单走廊的 ExtraAdam 配置尚未可靠迁移到双路线联合训练。** 9 组完整 d/w/u 训练中，末步路线选择 {decision}/9 通过，输运 {transport}/9 通过，严格稳定完整验收 {stable}/9 通过。六节点暴露了乘子内层失配，长路线还暴露了距离与分流联合优化的非全局局部极小值问题。后者已有同图上的解析构造与证明，不能仅归因于目标曝光不足或乘子学习率。

同时，辅助距离贪心在 {sum(r['final']['greedy_cheap_probability'] >= .9 for r in full)}/9 个完整神经终点都选择便宜路线。距离已经学到有用的路线排序；这个正面结果与预定流策略仍不可靠的结论同时保留。

这次实现的确是“第二步：在两路线小环境上训练完整的神经方案”：距离 d、流 w、乘子 u 都实际更新。固定 d=0 只是另外运行的配对对照。

## 1. 固定配置、数据与边界

沿用 [上一轮候选](../corridor_extraadam_tuning_20261116/candidate.json) 的 ExtraAdam：beta1=0、beta2=.999、epsilon=1e-8，lr_w=lr_u=3e-4；前 40k 梯度调用保持，40k–100k 余弦降至 1%，100k–120k 保持 3e-6。新增的距离组取 lr_d=3e-4，使用同一退火。rho=64，距离风险权重 lambda=1。

w/u 为两层 128 的 GELU/LayerNorm 神经网络，w=softplus，u=64 sigmoid；初始有效 w=u=1，目标出流与目标乘子固定为零。距离采用固定官方 OGBench `GCIQEValue` 类，隐藏层 (128,128)、latent_dim=128、每组件 8 维、LayerNorm；是具有三角不等式结构的 IQE，不是表格距离或独立节点势。这个较小网络不同于原 PointMaze 的 512 配置。

| 问题 | 路线成本 | 查询分布 | 数据 |
|---|---|---|---|
| 六节点，便宜侧重权 | 3 / 3.25 | 源 .05，便宜侧末端 .92，其余三个非终点各 .01 | 与旧六节点实验相同的 7 条边、均匀 p |
| 六节点，昂贵侧重权 | 3 / 3.25 | 源 .05，昂贵侧末端 .92，其余三个非终点各 .01 | 只改变查询质量，成本和数据不变 |
| 每路 32 步，仅源查询 | 32 / 40 | 源 1，其余 0 | 64 状态、65 条边、均匀 p |

长路线组同时改变了长度、查询支持和成本在路径上的分布；它不是只改变长度的因子实验。本轮不会把两类问题的差异单独归因于路径变长。

每个问题运行 full 和 fixed_zero 两臂，各 seed=2001/2002/2003，共 18 组。配对 w/u 初态相同，全部从头训练；不把这些 seed 宣称为与上轮调参独立的保留验证集。每组 120k 次联合梯度调用、60k 次校正更新，共 {results['total_gradient_calls']:,} 次调用；训练脚本墙钟 {results['runtime_seconds']/60:.2f} 分钟，未超过 60 分钟上限。相同梯度调用数不表示两臂 FLOPs 相同，完整 IQE 臂更慢。

每次梯度都使用全部日志边及精确查询分布，每条目标入边都曝光。因此，这一轮的失败不能解释为 PointMaze 中那种“几乎抽不到目标吸收信号”。复位边只参与距离风险，目标处停止执行。没有 actor，也没有最短路标签、表格乘子、距离预训练或真实环境采样。

![问题构造](design.png)

主策略在每个状态内归一化物理流 f=pw。参考最短路、LP 和执行占用只用于评估；网络只看到二维状态、动作、目标以及原始边成本。上方路线固定为便宜路线，没有做坐标/标签交换或连续状态泛化检验。这是正式数据集之前的机制与可学习性检验，不是标准离线 RL 成绩。

## 2. 通过标准及全部主结果

运行前固定的完整协议在 [PROTOCOL.md](PROTOCOL.md)。决策要求正查询均可达，且源便宜概率≥.9；输运要求全节点正部亏损 D≤.01、目标吸收≥.99、源出流≥.99 mu_source。完整臂还要求 P≤.01 C*、查询加权距离绝对误差≤.05 C*、局部三角数值误差≤1e-4，其中 C* 分别为 1.125、1.3525、32。P=S+R+64D，参考最小值为零。

“稳定完整”要求最后 6,000 次实际更新全部通过，且 P 极差≤.01 C*。这个复合标准比“路线一直选对”更严格；下表和全部记录同时保留各项通过占比。固定 d=0 的目标参考为 C*，其目标门槛为 P≤1.05 C*，不将其零距离当作对照失败。

| 完整神经问题 | 末步决策通过 | 末步输运通过 | 末步完整通过 | 稳定完整通过 |
|---|---:|---:|---:|---:|''']
    for name in NAMES:
        subset = [r for r in full if r['spec']['problem'] == name]
        values = [sum(r['final'][k + '_pass'] for r in subset) for k in ('decision', 'transport', 'full')]
        lines.append(f'| {NAMES[name]} | {values[0]}/3 | {values[1]}/3 | {values[2]}/3 | {sum(r["tail"]["stable_full"] for r in subset)}/3 |')
    lines += ['', '| 完整神经问题 | Seed | 便宜概率 | 源实际成本 | D | P | 源距离 |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for r in full:
        s, f = r['spec'], r['final']
        lines.append(f'| {NAMES[s["problem"]]} | {s["seed"]} | {f["cheap_probability"]:.6f} | {f["source_cost"]:.5f} | {f["D"]:.6g} | {f["P"]:.6g} | {f["d_source"]:.5f} |')
    lines += [f'''
另一个正面读数应单独保留：辅助策略按 c(s,a)+d(s_next,g) 贪心，{sum(r['final']['greedy_cheap_probability'] >= .9 for r in full)}/9 个完整神经终点会选择便宜路线。这些图上源以外的节点只有一个可执行动作，所以它对应选择整条便宜路线。它表明学习到的距离仍有决策信息；本轮预定主策略是归一化流，没有事后用更好的策略替换通过率。长路线第一步本身就有 1 / 1.25 的成本差，且没有 actor、未见状态或分支更复杂的评估，不能把该辅助成绩当作一般策略提取已经解决。

全部 18 组末步、末段通过占比、P 极差、额外证书与耗时见 [tables.md](tables.md)；机器记录为 [results.json](results.json) 和 [summary.csv](summary.csv)。图中阴影为最后 10%，线为每 400 次梯度的日志；稳定性判断使用每次实际迭代，不只使用图上线点。对数图中的零以显示下限绘制，表格和验收仍使用原始数值。

![完整神经学习曲线](full_learning.png)

## 3. 六节点：一个完整成功实例，五个内层最大化未解好的实例

便宜侧重权 seed 2002 是完整成功实例：便宜概率 {good['final']['cheap_probability']:.8f}，D=0，P={good['final']['P']:.8f}，源距离 {good['final']['d_source']:.6f}（参考 3）。末段完整通过占比 100%，P 极差 {good['tail']['P_range']:.6g}，小于上限 .01125。它证明完整神经 d/w/u 联合方案在这个问题上可以学成，但一个 seed 不构成跨初始化的可靠性结论。

便宜侧重权的另外两组把大部分流放在 .92 重权背景附近，源出流只有约 9.39e-6 / 5.27e-6，远小于源需求 .05，实际便宜概率约 .539 / .473。全图目标吸收很高也不能补偿源被忽略。它们的源距离接近 3，同样不能认证路线和占用正确。

昂贵侧重权的三组已经几乎总选便宜路线，查询距离误差也很小；但是 D 分别约 .532、.0461、1.117。这里要区分两件事：它们的候选流对真实执行占用的最小覆盖比分别约 1.899、2.175、2.510，实际策略与占用覆盖是好的；失败的是较强的节点净出流充分条件和完整罚目标收敛。不能把这三组描述为“策略失败”。

六节点五个完整失败组的全部乘子都进入接近零的区域，最终最大乘子约 1e-10–4e-8。首次在稀疏日志中看到所有乘子低于 1e-5 时，这五组仍有亏损；成功组对应日志的 D 为零。失败组末步 H 约 .0019–.0067，而 P 可达 71.52。这里 P−H 直接量化了相对完整乘子盒的内层缺口。

对 u=64 sigmoid(z)，输出导数为 dH/dz=[mu−Bf] u(1−u/64)。乘子接近零会衰减亏损的反馈；这个解释与轨迹和终点梯度一致，但本轮没有做重参数化消融，不能把相关性写成唯一因果来源。共享神经检验类的表达与优化误差也不能由一次终点诊断完全区分。

![完整罚目标、当前鞍点值与乘子](inner_gap.png)

逐节点亏损、乘子、距离以及逐边实际/候选流在 [node_diagnostics.csv](node_diagnostics.csv)、[edge_diagnostics.csv](edge_diagnostics.csv)；终点梯度范数和罚项分解在 [diagnostics.json](diagnostics.json)。这些都是事后诊断，没有更新参数或重选 checkpoint。

## 4. 长路线：可行流也可能保留错误分流

seed 2001 的完整臂最后 6,000 次迭代 D 始终为零，候选流逐边覆盖执行占用，H 与 P 几乎相同。但便宜概率只有 {lg['final']['cheap_probability']:.6f}，实际成本 {lg['final']['source_cost']:.6f}，比最优 32 高 {(lg['final']['source_cost']/32-1)*100:.2f}%。此时源距离 {lg['final']['d_source']:.6f} 接近昂贵成本 40；便宜边距离约 1.19–1.28，全部便宜边的正 Bellman 余量为零，昂贵边余量在零附近。

另外两组的源距离同样约 39.94。seed 2002 的 D={lg2['final']['D']:.6g}，候选流覆盖执行占用，末段输运验收通过；seed 2003 的 D={lg3['final']['D']:.6g}，最小占用覆盖比仅 {lg3['final']['occupancy_coverage_min']:.4f}，还叠加了流量缺口。三组便宜概率约 50%、59%、65%，均未达到 .9 的决策门槛。

它的 P={lg['final']['P']:.6g}，仅为参考成本 32 的 {lg['final']['P']/32*100:.3f}%，仍然不能据此认为路线学好了。P 由 S={lg['final']['S']:.6g} 和 R={lg['final']['R']:.6g} 构成；距离沿 32 步累计高估约 8，使小的平均单步平方风险也能对应明显执行损失。该组没有通过独立决策和距离门槛，额外 regret 证书约 {lg['final']['source_regret_bound']:.4f}，也不足以通过 .8 的证书阈值。

为解释这个形态，训练后在同图上构造了一个可核验的非全局局部极小值：两条路各边都取势差 1.25，源距离 40；便宜路和昂贵路各保持 .5 的守恒流。此时 D=S=0，R=P=2/65≈.030769，策略成本却为 36。当前流方向没有区分两条路的目标梯度。更一般地，昂贵边流保持大于 1/130 的一个邻域内，该点没有更低目标，而全局零点仍然存在。

完整证明和限制见 [landscape_analysis.md](landscape_analysis.md)，独立公式核验及真实终点下界对照见 [landscape.json](landscape.json)。这是准度量/流输出空间的构造，不是新增的神经训练 run，也没有证明实际 checkpoint 的参数空间局部最优性。它说明：零损失恢复定理成立，与当前目标可能存在难以离开的非零局部极小值，两者可以同时成立。

![事后目标景观分析](landscape.png)

## 5. 配对对照说明了什么

9 组固定 d=0 对照中，末步决策 {sum(r['final']['decision_pass'] for r in controls)}/9 通过，Operational {sum(r['final']['operational_pass'] for r in controls)}/9 通过，稳定对照完整 {sum(r['tail']['stable_full'] for r in controls)}/9 通过。长路线对照的三个 seed 都几乎总选便宜路线；seed 2003 还通过了整个末段的流量与目标稳定检查。seed 2002 虽末步通过，末段 Operational 通过占比只有 73.85%；不能按末步把它记成稳定成功。

六节点的一些对照整个末段路线和流量判据都通过，但 P 极差超过预定上限，因而复合 stable 标志为否。这属于目标稳定性未达标，不应改写成路线反复选错。

对照说明网络和 ExtraAdam 能在多条路线之间学到低成本输运，联合学习距离后出现了额外困难。它没有分离网络共享、各组梯度尺度、乘子饱和和目标景观各自的因果贡献。本轮也没有运行同预算的原始神经 QRL；六节点历史表格 QRL 结果只提供机制背景，不能据此宣称本方法在标准基准上胜过 QRL。

![配对末步结果](paired_endpoints.png)

![候选流与真实执行占用](final_flow_profiles.png)

## 6. 下一步判断

现阶段应继续在这套可精确审计的双路线问题上修复联合优化，再决定是否上 PointMaze 正式预算。保留本轮全部失败 seed 和门槛，下一次比较使用相同总梯度预算，同时报告额外内层更新的计算量。

一个有直接对照依据的优先方向是：先用固定 d=0 的阶段学 w/u，再逐步开放距离训练，验证能否避免在混合流仍很大时，把两条路线距离一起抬到昂贵路径长度。这可以保留最终目标与 ExtraAdam，但需要预算匹配和新的多 seed 检验，不能把本轮固定距离对照当作该延续方案已经成功。

如果研究目标更侧重实际决策，距离贪心也值得作为下一轮单独固定的策略提取臂，加入成本位置交换和多个决策节点后再检验。它是这次观察到的有用结果，但需要重新明确策略与理论证书的对应关系，不能靠事后切换来宣称当前流方案完整通过。

乘子部分应单独比较内层更新强度和避免近零梯度饱和的参数化，监控 P−H 与逐节点亏损；长路线还须监控廉价路径上的累计距离违反和剩余昂贵流。只增大 lr_u 不足以从原理上排除上述可行流局部极小值。风险权重延续或流成本破除平坦方向也有明确动机，但都应单独固定协议；尤其添加流成本项会改变目标，需要重新检查理论结论。

这是优化层面的实验结论，没有否定全局零点恢复的数学结论，也没有建立公开数据集上的有效改进证据。

## 7. 可复现性与独立审计

训练源码、原候选、上游 IQE 及许可证均在 `source/` 保存快照；[manifest.json](manifest.json) 记录输入协议、依赖、固定 commit 和 SHA-256。运行中逐组核验冻结源码不变，保留完整参数与 Adam 状态。官方上游 commit 为 a977253ce5b88434f4e4f531c50047cc95993a51；训练 FP32，参考与验收 NumPy FP64。

[preflight.json](preflight.json) 验证旧六节点数据/查询一致、终止处理、三组参数的非零梯度与真实更新、配对初态、IQE 快速/标准前向一致、输出坐标有限差分，以及解析参考目标。解析零点不是向网络提供的训练标签，也不等于已证明该神经类对每个任务都能精确实现零点。

[audit.json](audit.json) 已独立复核 {audit['checkpoint_count']} 个完整 checkpoint、{audit['profile_count']:,} 条日志、{audit['dense_tail_iterates_verified']:,} 次末段迭代；显式枚举查询轨迹计算占用，并在终点另外线性求解吸收 Markov 链。全部距离矩阵检查非负、零对角和三角不等式，另以独立区间合并算法复算 IQE。指标最大差异 {audit['maximum_metric_difference']:.3g}，独立 IQE 最大差异 {audit['maximum_independent_IQE_difference']:.3g}；审计未执行训练更新。`audit_partial.json` 是训练期间 15 组前缀的中间审计，最终结论以 `audit.json` 的 18 组完整审计为准。

复现入口与命令见 [实验 README](../../experiments/neural_two_route/README.md)。本报告没有修改原理论文档或上一轮 candidate 的历史通过标志。
''']
    (out / 'report.md').write_text('\n'.join(lines))
    print('Wrote report.md from all 18 completed, audited runs.')


if __name__ == '__main__': main()
