# 平方松弛神经机制诊断报告

本报告保留所有计划运行、失败及未完成项。短预算接入验证不构成方法有效性结论。

参考标签来自完整生成图的线性推远目标；它不是神经网络已达到该最优解的证书。先检查基线反序、实测预算和配对干预，再解释纠错。基线未复现错选不记为方法通过。

| 方法 | 计划 | 完整配对 | 机制激活 | 基线严格错选 | 其中预算可行 | 已纠正 | 纠正且可到达 | 新增错误 | 未定义策略 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| qrl_tight | 3 | 3 | 1 | 1 | 1 | 0 | 0 | 0 | 0 |
| local_complementarity | 3 | 3 | 1 | 1 | 1 | 0 | 0 | 2 | 0 |

纠正率的条件分母、未复现数量、配对采样校验和预算变更记录见 paired.json。‘已纠正’包含未达预算基线的描述性比较；不能全部归因于规定预算的平方松弛。

基线目标差和各自预算下的参考标签也必须检查。若紧预算参考已经不反序、神经网络仍错选，或神经目标离完整函数类参考很远，当前归因仍未完成。没有自动的‘机制已修复’总开关。

| 运行 | 主参考 | 本方法参考 | 状态 | 步数 | 错分支概率 | 动作 regret | 执行 regret | 风险 | 评分差 | 全类目标差 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| runs/two_route_n256_cheap_g0__qrl_s2001 | active | active | completed | 128 | 1 | 2 | 2 | 3.1798e-07 | -0.0086889 | 89.817 |
| runs/two_route_n256_cheap_g0__qrl_tight_s2001 | active | inactive | completed | 128 | 1 | 2 | 2 | 1.2619e-07 | -0.0087109 | 64.389 |
| runs/two_route_n256_cheap_g0__local_complementarity_s2001 | active | — | completed | 128 | 0.48806 | 0.97612 | 0.97612 | 0 | 0.0017319 | — |
| runs/two_route_n256_balanced_g0__qrl_s2001 | inactive | inactive | completed | 128 | 0 | 0 | 0 | 0 | 0.0099373 | 84.45 |
| runs/two_route_n256_balanced_g0__qrl_tight_s2001 | inactive | inactive | completed | 128 | 0 | 0 | 0 | 0 | 0.0089087 | 64.727 |
| runs/two_route_n256_balanced_g0__local_complementarity_s2001 | inactive | — | completed | 128 | 0.48829 | 0.97659 | 0.97659 | 0 | 0.0022039 | — |
| runs/two_route_n256_expensive_g0__qrl_s2001 | inactive | inactive | completed | 128 | 0 | 0 | 0 | 0 | 0.019035 | 90.669 |
| runs/two_route_n256_expensive_g0__qrl_tight_s2001 | inactive | inactive | completed | 128 | 0 | 0 | 0 | 0 | 0.019027 | 65.088 |
| runs/two_route_n256_expensive_g0__local_complementarity_s2001 | inactive | — | completed | 128 | 0.48804 | 0.97607 | 0.97607 | 0 | 0.0011349 | — |

方法采用已记录后继可用的原生策略；当前未训练额外 actor。完整指标、正部亏损与候选流保存在各运行的 evaluation.json。成本真值仅用于任务核验和训练后的评价，不进入神经训练。

![各运行的次优分支概率](decisions.png)
