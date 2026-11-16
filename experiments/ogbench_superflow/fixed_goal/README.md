**固定目标、日志支持源需求的单轮复验**

在仓库根目录运行；必须使用新输出目录，入口会在离线预检失败时停止：

```sh
og_raw='/Users/z./.codex/worktrees/5670/quasimetric-rl-topology-improvements'
env PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  "$og_raw/experiments/ogbench_official_qrl/.venv/bin/python" \
  experiments/ogbench_superflow/fixed_goal/run_all.py \
  /private/tmp/qrl-fixed-goal-reproduction --raw "$og_raw"
```

`PROTOCOL.md` 冻结选源规则、预检及训练验收。`precheck.py` 只用原日志的完整到达续程构造可行流；生成的 `query_distribution.npz` 仅含源查询，另存参考流，训练入口不读取参考。`model.py` 继承上一轮联合更新，只覆盖目标边际、源项和 QRL 查询推远项。`experiment.py` 核对共享历史离线采样流，并让同组两算法读取完全相同新源查询。`evaluate.py` 只评末步，扫描全日志的经验净出流和吸收，计算独立验证指标及原 19 个初态的真实执行，同时检查流输出尺度与乘子更新。

四组各 seed 2001、512 步、batch 256；完整执行预算 1800 秒。不续训，不筛选 checkpoint，不改变原 actor 提取。与上一轮差异仅为固定目标和分散、受日志支持的新源需求；旧代码和旧负结果保留。

训练完成后可独立核对保存的参考流、全日志净出流、密度尺度界及 76 条真实轨迹，不进行额外训练或环境执行：

```sh
env PYTHONDONTWRITEBYTECODE=1 \
  "$og_raw/experiments/ogbench_official_qrl/.venv/bin/python" \
  experiments/ogbench_superflow/fixed_goal/audit_delivery.py \
  /private/tmp/qrl-fixed-goal-reproduction
```

本轮结果见 [简明报告](/Users/z./Documents/博士/本科毕设/quasimetric-rl-mechanism-diagnostics/results/ogbench_superflow_fixed_goal_20261116/report.md)：参考流可行，superflow A/B 均 0/19 到达，目标吸收约为需求的 0.000303%；QRL 为 19/19、18/19，动作排序仍翻转。报告区分经验可行性、当前网络参数的流尺度限制、乘子空间变化与实际执行。
