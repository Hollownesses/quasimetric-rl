# 平方松弛神经机制诊断报告

本报告保留所有计划运行、失败及未完成项。短预算接入验证不构成方法有效性结论。

参考标签来自完整生成图的线性推远目标；它不是神经网络已达到该最优解的证书。先检查基线反序、实测预算和配对干预，再解释纠错。基线未复现错选不记为方法通过。

若启用输出可行化，原始风险、统一缩放系数与额外日志访问量单独保存在 summary.csv 和 run.json；该步骤只使用训练日志的一步约束，不使用参考策略或最短路标签。

| 方法 | 计划 | 完整配对 | 机制激活 | 基线严格错选 | 其中预算可行 | 已纠正 | 纠正且可到达 | 新增错误 | 未定义策略 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| qrl_tight | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 0 | 0 |
| local_complementarity | 5 | 5 | 5 | 5 | 5 | 0 | 0 | 0 | 0 |
| calibrated_max | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 0 | 0 |

纠正率的条件分母、未复现数量、配对采样校验和预算变更记录见 paired.json。‘已纠正’包含未达预算基线的描述性比较；不能全部归因于规定预算的平方松弛。

基线目标差和各自预算下的参考标签也必须检查。若紧预算参考已经不反序、神经网络仍错选，或神经目标离完整函数类参考很远，当前归因仍未完成。没有自动的‘机制已修复’总开关。

| 运行 | 主参考 | 本方法参考 | 状态 | 步数 | 错分支概率 | 动作 regret | 执行 regret | 风险 | 评分差 | 全类目标差 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| runs/qrl_s2001 | active | active | completed | 15000 | 1 | 2 | 2 | 0.04992 | -1.9798 | 0.18906 |
| runs/qrl_tight_s2001 | active | inactive | completed | 15000 | 0 | 0 | 0 | 9.9815e-05 | 0.13904 | 0.01368 |
| runs/local_complementarity_s2001 | active | — | completed | 15000 | 1 | 2 | 2 | 7.1494e-05 | -1.3075 | — |
| runs/qrl_s2004 | active | active | completed | 15000 | 1 | 2 | 2 | 0.04999 | -2.2901 | 0.16687 |
| runs/qrl_tight_s2004 | active | inactive | completed | 15000 | 0 | 0 | 0 | 9.9692e-05 | 0.077896 | 0.017861 |
| runs/local_complementarity_s2004 | active | — | completed | 15000 | 1 | 2 | 2 | 0.00040564 | -0.99958 | — |
| runs/qrl_s2005 | active | active | completed | 15000 | 1 | 2 | 2 | 0.049974 | -1.2633 | 0.2213 |
| runs/qrl_tight_s2005 | active | inactive | completed | 15000 | 0 | 0 | 0 | 9.9721e-05 | 0.12791 | 0.016402 |
| runs/local_complementarity_s2005 | active | — | completed | 15000 | 1 | 2 | 2 | 0.00023282 | -1.217 | — |
| runs/qrl_s2006 | active | active | completed | 15000 | 1 | 2 | 2 | 0.04999 | -1.2289 | 0.21164 |
| runs/qrl_tight_s2006 | active | inactive | completed | 15000 | 0 | 0 | 0 | 9.9814e-05 | 0.10776 | 0.013538 |
| runs/local_complementarity_s2006 | active | — | completed | 15000 | 1 | 2 | 2 | 0.00043294 | -1.3445 | — |
| runs/qrl_s2007 | active | active | completed | 15000 | 1 | 2 | 2 | 0.049943 | -2.2648 | 0.17001 |
| runs/qrl_tight_s2007 | active | inactive | completed | 15000 | 0 | 0 | 0 | 9.981e-05 | 0.096222 | 0.017365 |
| runs/local_complementarity_s2007 | active | — | completed | 15000 | 1 | 2 | 2 | 0.00010988 | 0.086349 | — |
| runs/calibrated_max_s2001 | active | no_extra_path_preference | completed | 15000 | 0 | 0 | 0 | 0 | 0.11624 | 0.15042 |
| runs/calibrated_max_s2004 | active | no_extra_path_preference | completed | 15000 | 0 | 0 | 0 | 0 | 0.10263 | 0.20038 |
| runs/calibrated_max_s2005 | active | no_extra_path_preference | completed | 15000 | 0 | 0 | 0 | 0 | 0.11008 | 0.14824 |
| runs/calibrated_max_s2006 | active | no_extra_path_preference | completed | 15000 | 0 | 0 | 0 | 0 | 0.092167 | 0.19574 |
| runs/calibrated_max_s2007 | active | no_extra_path_preference | completed | 15000 | 0 | 0 | 0 | 0 | 0.10471 | 0.23868 |

方法采用已记录后继可用的原生策略；当前未训练额外 actor。完整指标、正部亏损与候选流保存在各运行的 evaluation.json。成本真值仅用于任务核验和训练后的评价，不进入神经训练。

![各运行的次优分支概率](decisions.png)
