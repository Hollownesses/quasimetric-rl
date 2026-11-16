# 完整神经双路线实验

采用上一轮锁定的 ExtraAdam 配置，联合训练 IQE 准度量 `d`、动作流密度比 `w` 和乘子 `u`。另配对运行固定 `d=0` 的神经输运对照。运行前固定的任务、预算与验收条件见 [PROTOCOL.md](PROTOCOL.md)。

三个问题各跑两臂、三个 seed，共 18 次；每次 120,000 次联合梯度调用。参考最短路和 LP 只参与评估。`data.py` 构造离线图和查询，`model.py` 定义目标、参数化与更新，`evaluate.py` 从原始全图输出计算验收指标。每次完整 checkpoint 含参数、Adam 矩与计数；末 10% 的 6,000 次校正迭代全部记录。

从仓库根目录运行，输出目录必须尚不存在：

```sh
QRL_PY=/Users/z./.codex/worktrees/5670/quasimetric-rl-topology-improvements/experiments/ogbench_official_qrl/.venv/bin/python
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR=/private/tmp/qrl-two-route-mpl
"$QRL_PY" experiments/neural_two_route/run.py --preflight-only results/unused
"$QRL_PY" -u experiments/neural_two_route/run.py results/neural_two_route_reproduction
"$QRL_PY" experiments/neural_two_route/audit.py results/neural_two_route_reproduction
"$QRL_PY" experiments/neural_two_route/diagnose.py results/neural_two_route_reproduction
"$QRL_PY" experiments/neural_two_route/plot.py results/neural_two_route_reproduction
"$QRL_PY" experiments/neural_two_route/landscape.py results/neural_two_route_reproduction
"$QRL_PY" experiments/neural_two_route/tables.py results/neural_two_route_reproduction
"$QRL_PY" experiments/neural_two_route/write_report.py results/neural_two_route_reproduction
```

`model.py` 的 `UPSTREAM` 指向固定版本 OGBench 源码目录；迁移机器时需将它改为同版本的本地目录。依赖版本、上游 commit、输入和全部训练源码的哈希均记录在结果 `manifest.json`，源码快照在结果 `source/`。训练使用 FP32；参考与验收用 NumPy FP64。

`audit.py` 独立枚举查询轨迹、构造关联矩阵，复算所有日志和密集末段验收，重载 checkpoint，额外线性求解终点吸收 Markov 链，并以独立区间合并算法核对 IQE 距离矩阵。`diagnose.py` 只做事后诊断，输出每个节点的流量亏损、乘子、距离，每条边的候选/执行流，以及终点参数梯度。它不更新参数、不重选 checkpoint、不改变预定判据。

`landscape.py` 在观察到第一组长路线完整终点之后加入，用解析准度量/流构造核验目标的非全局局部极小值并作图；它不训练神经网络。证明见结果目录的 `landscape_analysis.md`。`tables.py` 与 `write_report.py` 汇总完整结果，后者要求全部 18 组及独立审计已完成。其文字解释针对本次固定配置，改动实验设计后需人工重新审阅，不应用于任意新任务的自动结论。

结果在 [results/neural_two_route_20261116](../../results/neural_two_route_20261116/)。冻结后只增添独立审计、作图与诊断，不重写训练方案。`stable_*` 同时要求对应尾段判据全通过和罚目标极差达标；解释路线是否稳定时应同时看 `*_pass_fraction`，不能只看这个复合标志。
