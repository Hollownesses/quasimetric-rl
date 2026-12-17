# AR-QRL 的当步尾部风险校准

[预先记录的方案](PROTOCOL.md) · [数学推导与适用条件](theory.md) · [实验结果](../../results/ar_qrl_cvar_20261214/report.md)

原版 AR 用上一次回放权重乘违反量，估计充分优化后的流量。本次把这个估计替换为当前样本池上可直接求解的受限最坏分布。单步平方违反量最大的四分之一样本决定距离尺度。这是有限样本 CVaR 的一个用法。原始离线数据、IQE、原生全局查询、Adam、潜在动力学、DDPG+BC 及真实策略执行方式保持不变。

- [risk.py](risk.py) 只需要相对边长和抽样概率，无需图、最短路或动作标签。[test.py](test.py) 验证权重上界、线性规划对偶、阈值并列、尺度不变性与隐式梯度。
- [train.py](train.py) 复用原样本池和可恢复的 Adam 状态。对每步池行序列、预热状态和末点原始批次进行核验。前 50 步和原对照相同。当前池若没有任何正距离，正预算无根，直接报告错误。若阈值处并列导致支撑超过反传预算，则采用原实现的分层抽样。
- [oracle.py](oracle.py) 单独做双路解析最优和同实际平方风险的对照。[graphs.py](graphs.py) 沿用旧图实验的初始化与更新计划。旧 AR 的流量误差只在记录时使用解析解，完全不进入更新。
- [evaluate.py](evaluate.py) 对同一初态库评估真实 actor，复用核对过模型及初态库的既有回合，其余交给原生 OGBench。250 个初态的候选分数只用于诊断。留出集由未用于局部正样本的日志行构成，不保证轨迹互斥。
- [sensitivity.py](sensitivity.py) 在同一末点冻结网络和 Adam 状态，把均匀平方预算设为当前网络实际使用的均匀平方风险。两边都对最后一个池完整反传，以相同的最后一批查询计算一次反事实更新。仅记录 critic 的方向及步长差异，不回写模型。
- [summarize.py](summarize.py) 配对核验所有得分与训练记录，汇总图实验、真实环境和梯度对照。

## 从仓库根目录复现

使用本地已有的两套运行环境。原始记录只读，新结果只写入 `results/ar_qrl_cvar_20261214`。每次命令单独运行，避免旧实验模块缓存其他路径。已完成的训练复用已校验的存档，中断时从上一次完整的 250 步检查点恢复。避免同时向同一目标写入。

```sh
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 JAX_PLATFORMS=cpu
T=../quasimetric-rl/.venv/bin/python
J=../quasimetric-rl-topology-improvements/experiments/ogbench_official_qrl/.venv/bin/python
pkg=experiments.ar_qrl_cvar
"$J" -B -m "$pkg.test"
"$T" -B -m "$pkg.oracle"
"$T" -B -m "$pkg.graphs" cvar
"$T" -B -m "$pkg.graphs" ar
for seed in 2004 2005
do
    "$T" -B -m "$pkg.graphs" cvar long --seed "$seed"
done
"$J" -B -m "$pkg.train"
for n in 3000 10000
do
    "$J" -B -m "$pkg.evaluate" qrl fixed ar cvar --steps "$n"
    "$J" -B -m "$pkg.sensitivity" ar cvar --steps "$n"
done
"$J" -B -m "$pkg.summarize"
"$J" -B -m "$pkg.figures"
```

## 追加的执行方式诊断

这是看到任务 4 失败后所做的探索性对照。主结果保留训练得到的原 actor。追加实验只读检查点，不更新网络。对整个回合固定使用同一执行方法。先在任务 4 的 50 个初态复测 actor 与潜在模型逐步选动作，再扩展到每项 10 个和 50 个初态，沿用相同回合。候选网格 11 × 11，后继由训练得到的潜在动力学计算，未使用环境试探或参考距离。推理开销与原生 actor 不同。

[direction.py](direction.py) 检查负预测距离对裁剪前动作的导数。[trace.py](trace.py) 比较每组留存的六个快照。[coverage.py](coverage.py) 重放采样并核验摘要，计算起点与目标各自落入对应 2 × 2 区域的联合次数。在冻结末点，对最后 128 个批次分别计算 DDPG 和 BC 对任务 4 平均横向输出的一阶作用。用冻结的 Adam 二阶矩作对角预条件，不含动量，因而不能据此重构历史更新。各组的预条件不同，只比较各自批次的方向。

```sh
for mode in cvar fixed ar qrl
do
    "$J" -B -m "$pkg.readout" "$mode"
done
"$J" -B -m "$pkg.direction"
"$J" -B -m "$pkg.coverage"
"$J" -B -m "$pkg.trace"
"$J" -B -m "$pkg.suite" cvar fixed ar qrl
"$J" -B -m "$pkg.suite" cvar fixed ar qrl --episodes 50
"$J" -B -m "$pkg.readout_report"
```

## 追加的策略滞后检验

任务 4 的末点读出差异促使我们在所有组上采用同一个附加预算。运行 `"$J" -B -m "$pkg.actor_only"`。从各自第 10000 步的完整 Adam 状态继续，依次读取原始采样序列的后 1000 批，使用官方 actor_loss。只保留 actor 的参数变化。每组对其余参数逐一核验哈希，重新加载保存的 actor，在原 250 个状态上执行原生连续策略。未改变主实验检查点，未选择中途最佳成绩。这项对照同时包含更多策略训练和固定价值目标两种变化。

为区分这些作用，运行 `"$J" -B -m "$pkg.actor_only" --last500`。三个样本池组从各自第 9500 步的完整检查点分支，只对 actor 更新 500 次。完整数据流哈希必须与原万步训练一致。原版 QRL 缺少该步记录。最后再次运行 `"$J" -B -m "$pkg.readout_report"` 生成对照表。
