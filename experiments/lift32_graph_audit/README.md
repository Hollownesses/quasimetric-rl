# lift32 的路径选择实验及 PointMaze 复核

[实验报告](../../results/lift32_graph_audit_20261214/report.md) · [逐种子结果](../../results/lift32_graph_audit_20261214/endpoints.csv)

从仓库根目录运行。使用已有的两个本地虚拟环境、历史 QRL 检查点和用户的 10 万步评估。`train` 跳过已有 `end.json` 的运行。完整重训可在保留历史归档、移除本实验输出的独立副本中运行。每个新运行保存模型、每 100 步的边及目标距离和末点指标。图上的输入和损失实现见 [train.py](train.py)，PointMaze 原实现见 [lift.py](../qrl_power_repair/lift.py) 及 [repair.py](../qrl_power_repair/repair.py)。

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLCONFIGDIR=/private/tmp/qrl_projected_mpl
T=../quasimetric-rl/.venv/bin/python
J=../quasimetric-rl-topology-improvements/experiments/ogbench_official_qrl/.venv/bin/python
M=experiments.lift32_graph_audit

# shifts.json 已保存。只有需要重建 JAX 偏置向量时才需执行。
"$J" -B -m "$M.shift"
"$T" -B -m "$M.train" u_heavy v_heavy --modes lift32 cap32 lift_qrl qrl --seeds 0 1 2 3 4
"$T" -B -m "$M.train" uniform --modes lift32 qrl --seeds 0 1 2 3 4
"$T" -B -m "$M.train" rare --modes lift32 guard32 qrl --seeds 0 1 2 3 4
"$T" -B -m "$M.train" long --modes lift32 cap32 lift_qrl lift256 lift_ramp lift_sq256 lift_sq32 lift192 lift_sq192 --seeds 2001 2004 2005 2006 2007

# 以下步骤不更新模型
"$T" -B -m "$M.theory"
"$T" -B -m "$M.pointmaze"
"$T" -B -m "$M.summary"
"$J" -B -m "$M.plot"
```

- `theory` 只用于评估，生成 `theory.json`。使用两条已知路径验证幂次损失与同推远项平方松弛的原始、对偶目标值。理论扫描用于挑选探索性实验中的指数与平方对照预算。训练不加载理论结果。
- `pointmaze` 核查每个模型标识、初态库、回合结果及 121 动作探针。归档模型来自 `results/qrl_power_repair_20261213/lift32/long100k/official`，新模型来自上级目录。同批量的一万步对照来自 `full_episodes.csv`。脚本不进行新训练。
- `summary` 逐个恢复 110 个新模型和 10 个历史长路径模型。核查初始参数、配对采样哈希、末点记录、分差分解以及幂次目标的上界。旧版 QRL 的 256 状态模型来自 `results/suite_calibrated_max_20261120/comparison/runs`。参考最短距离见 `results/qrl_power_paths_20261213/graphs/theory.json`。六节点 U/V 的种子 0 同时与历史记录交叉核验。
- `lift_sq32`、`lift_sq192`、`lift_sq256` 是带输入变换、softplus 推远的平方松弛对照，后缀表示匹配的幂次实验。固定预算依次为 0.015、0.000318146、0.00018。`lift_ramp` 在前 5,000 次更新固定 32，第 5,001 至 10,000 次更新按指数曲线提升，第 10,001 次更新起固定 256。
- `guard32` 仅用于六节点稀有边诊断。使用已知的离散边概率。六节点补充测试沿用 U/V 的共享 MLP，旧稀有边实验采用节点嵌入和不同预算，两批结果单独报告。
