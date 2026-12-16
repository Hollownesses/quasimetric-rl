# PointMaze 幂次目标复查与修复实验

[本次结果](../../results/qrl_power_repair_20261213/report.md) · [历史 p=8 训练代码](../qrl_power_paths/pointmaze.py)

从仓库根目录运行。所有版本使用同一个 PointMaze 日志，除原有 p=8 外均重新训练。每个实验单独保存。默认保留已有结果。全量复跑可在另一份仓库副本中使用空的 `results/qrl_power_repair_20261213`。单个模型恢复训练需使用对应的入口。

## 模型与优化

| 目录 | 查询损失 | 边代价 | critic 第一层 |
|---|---|---|---|
| qrl | 原版 softplus | 原版正部平方与对偶乘子 | 原版 |
| log8 | 负 log1p | 八次幂 | 原版，历史模型 |
| log32 | 负 log1p | 三十二次幂 | 原版 |
| logcap32 | 负 log1p | 三十二次幂加切线延拓 | 原版 |
| cap32 | 原版 softplus | 三十二次幂加切线延拓 | 原版 |
| loglift32 | 负 log1p | 三十二次幂 | 日志中心化、等比缩放、偏置平移 |
| lift32 | 原版 softplus | 三十二次幂加切线延拓 | 日志中心化、等比缩放、偏置平移 |

`train.py` 使用上游 IQE、潜在动力学、DDPG+BC 和 Adam。`repair.py` 给出边代价的有界导数版本。`lift.py` 用普通日志观测计算均值和一个标量标准差，在 critic 第一层引入独立偏置。前向时将变换折回原网络，由 Adam 在原始优化变量上更新。Actor 输入、训练目标采样、网络宽度和执行方式不变。训练代码不读取参考距离、动作排名或地图。`lift.py` 在 3,000 步原样保存并继续，恢复时重放批次发生器，逐项核查哈希。

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
J=../quasimetric-rl-topology-improvements/experiments/ogbench_official_qrl/.venv/bin/python
T=../quasimetric-rl/.venv/bin/python
for m in qrl log32 logcap32 cap32
do
  "$J" -B -u -m experiments.qrl_power_repair.train "$m"
done
for m in lift32 loglift32
do
  "$J" -B -u -m experiments.qrl_power_repair.lift --name "$m" --steps 3000
  "$J" -B -u -m experiments.qrl_power_repair.lift --name "$m" --steps 10000
done
```

前一组入口用 `--resume` 从最近的完整快照恢复。后一组入口自动检测恢复点。输入重参数化的运行目录中，`raw.msgpack` 是优化器恢复文件，`state.msgpack` 是折回官方网络后的评估权重，二者第一层的优化变量含义不同。其余四组直接使用 `state.msgpack`。`model.json` 保存权重与输入数据指纹，`adam.json` 检查所有 Adam 状态非有限元素。直接取三十二次幂的运行有意保留原始数值故障作为对照，其模型只用于诊断。

## 评估与独立审计

### lift32 从 10k 续训到 100k 的固定初态对照

以下两个入口在不同进程运行。训练沿用 seed 0、batch 256，从最新完整的 `raw.msgpack` 恢复 Adam 和随机状态，重放并核验抽样序列，每 5,000 步保存一次。恢复时按目录中的步数数值排序。评估器每次从已有的 10k 记录开始检查，复用已完成的结果。两个入口各自持有独占锁，运行中无需重复启动。

```sh
"$J" -B -u -m experiments.qrl_power_repair.lift --name lift32 --steps 100000 --require-resume --external-eval
"$J" -B -u -m experiments.qrl_power_repair.compare_long
```

训练进度在 `lift32/progress.json`。训练和评估日志、评估状态、配对表 `comparison.csv` 与 `comparison.md` 见 [long100k](../../results/qrl_power_repair_20261213/lift32/long100k)。每个模型在同一组 250 个初态上评估。历史官方 QRL 的 batch 为 1,024，仅读取其 10k 到 100k 间隔 10k 的归档模型。10k 时复用既有同初态回放，其余共有步数重新评估归档权重。未存档步数的对照留空。

### 原有短训对照

`assess.py` 重放每个任务前 10 个初态，与历史 p=8 评估一致。`extended.py` 在同一已固定的 250 个初态中另取每个任务剩余 40 个，写出 `extended.json` 和合并的 `all250.json`。主评估只调用原生 actor，每回合最多 1,000 步，温度 0。未到达且最后 100 个位置在两个坐标上的极差最大值小于 0.01 记为停滞。旧实验的候选后继与双网格参考仅参与动作诊断。

```sh
"$J" -B -m experiments.qrl_power_repair.assess log8 1000 10000
"$J" -B -m experiments.qrl_power_repair.probe initial log8/1000 log8/10000
"$J" -B -m experiments.qrl_power_repair.origin
for m in qrl log32 logcap32 cap32 lift32 loglift32
do
  "$J" -B -u -m experiments.qrl_power_repair.intermediate "$m/1000" "$m/3000" "$m/5000" "$m/7500" "$m/10000"
done
for m in log8 qrl log32 logcap32 cap32 lift32 loglift32
do
  "$J" -B -u -m experiments.qrl_power_repair.extended "$m"
done
"$J" -B -m experiments.qrl_power_repair.checks
"$J" -B -m experiments.qrl_power_repair.checks --last 10000 --names qrl log32 logcap32 cap32 lift32 loglift32
"$T" -B -m experiments.qrl_power_repair.rare
"$J" -B -m experiments.qrl_power_repair.plot
"$J" -B -m experiments.qrl_power_repair.full
```

`probe.py` 分别对真实后继、预测后继和 actor 最近的候选动作进行复核。比较真实后继距离和预测后继距离时，每个状态各自减去 121 个动作的均值，消去共同偏移，之后计算余弦。`checks.py` 复核梯度、共轭、冻结参数和原图所需价格。`rare.py` 仅对已知权重的六节点实验做上限敏感性检查。`collect.py` 验证任务顺序、数据、批次、初值和模型哈希，生成逐次汇总、配对胜负和逐回合数据。

## 额外的 actor 对照

```sh
"$J" -B -m experiments.qrl_power_repair.readout bc
"$J" -B -m experiments.qrl_power_repair.readout bc --updates 10000
"$J" -B -m experiments.qrl_power_repair.readout log8
```

以上只重新训练 actor。对照使用相同初值和 actor 目标。最后一个命令冻结第 10,000 步的 p=8 critic，以日志动作的归一化距离进展做权重，重新训练 3,000 步。前两个命令的样本权重相同。这组实验用于检查行为克隆和读出方式，不参与主表的算法比较。
