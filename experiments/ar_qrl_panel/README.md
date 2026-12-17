# AR-QRL 样本池校准

[实验约定](PROTOCOL.md) · [数值与策略报告](../../results/ar_qrl_panel_20261214/report.md) · [结果核验](../../results/ar_qrl_panel_20261214/verified_3000.json)

本包把 [原补充实验](../ar_qrl/panel.py) 的样本池校准和梯度抽样接入完整的官方 OGBench QRL 训练过程。输出默认在 `results/ar_qrl_panel_20261214`，与上次批内校准的权重和结果隔离。输入仍为普通离线转移，无图搜索、最优距离或动作排名标签。

## 优化与实现

令 $h$ 表示当前 IQE 的单步输出，$u_i=(a h_i-1)_+$。先用当前网络在整个样本池上做前向传播，求满足 $\sum_i q_i u_i^2=0.05$ 的正标量 $a$。隐式求导得到

$$
r_i=\frac{q_i u_i}{\sum_j q_j u_j},\qquad
\nabla a=-a\frac{\sum_i r_i\nabla h_i}{\sum_i r_i h_i}.
$$

[model.py](model.py) 每步都重算上述分母、权重及尺度。分子按 $r$ 分层抽样，如果活跃行不超过局部反传批量，就直接精确求和。给定样本池与当前参数，分子估计无偏。条件 $q$ 对梯度停止，分层抽样本身不求导。全零池用单位尺度并标记退化，出现后无法通过主核验。

- 前 50 步按上一版相同协议预热，计入训练总数。此后每步用 1024 条转移，其中最近 512 条和回放 512 条各占一半权重。近期窗口在 PointMaze 为 2 批，在 Powderworld 为 16 批。两环境的局部反传上限分别为 256、32。PointMaze 上一版回放池为 4096 行，这里统一成 512 行，因此与上一版的变化还包含池大小。新两组之间无此差异。
- 每 50 步更新回放分布。两组使用相同的回放行和替换顺序。自适应组按 $q_i u_i$ 归一化后与旧权重混合，沿用 [原有的更新上限与均匀混合](../ar_qrl/agent.py)，每轮用当前模型重算违反量。固定组的池行等权。两组都用公式中的 $r$ 计算导数，因此固定组也会优先反传活跃行。
- 直接复用 [panel_update](../ar_qrl/panel.py) 中的 IQE、softplus 目标、Adam、校准后的 PointMaze 潜在动力学误差与 Powderworld AWR 优势。DDPG+BC 的归一化动作评分沿用官方实现，策略执行仍读 actor。策略和推远的训练样本不随局部权重改变。
- [train.py](train.py) 每 250 步保存交替检查点。续训会恢复网络、Adam、回放状态和随机数，重新生成官方批次流并核对摘要。反传抽样由训练种子和步数确定，两组活跃行数不同时也不会错位。末点用更新后的网络重新求解池尺度，存于 `result.json` 的 `scale`。调用原始 IQE 查询距离时须乘此值。
- [evaluate.py](evaluate.py) 复用上轮原生模拟器评估及留出诊断。留出行未作为局部正样本，不保证观测或轨迹互斥。PointMaze 额外检查 250 个起点、每点 121 个候选后继，只用于诊断。训练与选择执行动作都不读取这些候选。
- [audit.py](audit.py) 比较两组初始参数、预热后的 Adam 和网络状态、每步校准池行摘要、原始抽样流、检查点、评估初态和留出行。原版和 L4 从同初值、同原始样本流的上轮 3000 步归档读取。独立收益看本轮自适应和固定权重的逐回合胜负。

## 复现

从本仓库根目录运行。需要本机相邻仓库的官方 OGBench 虚拟环境、锁定代码、现有离线数据与 [3000 步对照归档](../../results/ar_qrl_20261213/report.md)。设置一个新目录可以独立复现。不要在新包之前在同一 Python 进程导入旧包，否则旧模块可能缓存其他结果路径。

```sh
export AR_PANEL_OUT="$(mktemp -d /private/tmp/ar-panel.XXXXXXXX)"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 JAX_PLATFORMS=cpu
J=../quasimetric-rl-topology-improvements/experiments/ogbench_official_qrl/.venv/bin/python
pkg=experiments.ar_qrl_panel
"$J" -B -u -m "$pkg.test"
for env in pointmaze powderworld
do
    "$J" -B -u -m "$pkg.train" "$env" ar
    "$J" -B -u -m "$pkg.train" "$env" fixed
    "$J" -B -u -m "$pkg.evaluate" --env "$env"
    "$J" -B -u -m "$pkg.calibration" "$env"
done
"$J" -B -u -m "$pkg.branches"
"$J" -B -u -m "$pkg.audit"
"$J" -B -u -m "$pkg.report"
```

重复相同的训练命令会从已保存的进度接续。`evaluate --wait` 可以在训练期间等待全部末点。每个环境分别运行 `"$J" -B -u -m "$pkg.extend" "$env"` 时，程序先核验 3000 步结果，只在通过既定筛选时进入长训。先接续 AR，再接续固定组，每组累计 10000 步。长训进度保存在各环境的 `extension.json` 和相应的 `step_10000/progress.json`。
