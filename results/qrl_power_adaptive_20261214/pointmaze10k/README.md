# PointMaze 自适应反馈的同预算对照

[实时进度和终点评估](comparison.md) · [逐组指标](comparison.csv) · [逐初态配对增减](pairs.json) · [冻结参数](protocol.json)

本轮统一使用 `pointmaze-medium-navigate-v0`，训练种子 0，Adam 学习率 0.0003，批量 256，累计 10,000 次更新，共抽取 2,560,000 条转移（含重复）。保留 IQE、原潜在动力学、DDPG+BC、目标重标与批次序列。各组按最终脚本固定评估第 10,000 步，温度 0，250 个相同初态，每项任务 50 回合。运行时间和额外前向开销可以不同。

| 组别 | 参数规则 | 起点 |
|---|---|---|
| [damped](damped/progress.json) | 联动反馈，加相邻窗口对数割线阻尼 | 从头训练 |
| [adaptive](adaptive/progress.json) | 联动反馈，无阻尼 | 从[原始参数与 Adam 状态](../pointmaze/s01000/model.json)恢复，继续 9,000 步 |
| [fixed13](fixed13/progress.json) | 全程 $p=13,K=4096$ | 从头训练 |
| [schedule](schedule/progress.json) | 下述预设时间表，全程不读取反馈 | 从头训练 |
| [lift32](../../qrl_power_repair_20261213/lift32/s10000/model.json) | 全程 $p=32,K=256$ | 复用同批量 10,000 步，200/250 |
| [qrl](../../qrl_power_repair_20261213/qrl/s10000/model.json) | 官方 QRL，原参数化及正部平方松弛 | 复用同批量 10,000 步，61/250 |

第 $t=1,\dots,10000$ 次更新使用预设值
$$
p_t=2+11\min\{(t-1)/999,1\},\qquad K_t=2^{p_t-1}.
$$
具体时间表由本次实验选定，参考前次 1,000 步试跑的起点、末点和时长。前 1,000 步按时钟线性提高幂次，保持线性延拓起点为 2，之后保持 13 和 4,096。此组用于判断预设热身能解释多少收益，并未从新的反馈轨迹回填。固定 13 对时间表隔离这一热身的贡献。两组反馈对时间表比较反馈的额外价值，阻尼对无阻尼比较调整幅度的影响。只有一个种子，且先前已有相同种子的开发结果，结论限于本次配对实验。

四组新任务共用同一 JAX 更新和相同的评估前向，均采用 `lift32` 的第一层变换。固定组与时间表组的输出只用于诊断。运行中每 25 步写入 `progress.json` 和 `trace.jsonl`，另记每次启动后的第一步。每 100 步刷新汇总表。保存点为 1,000、3,000、5,000、7,500 和 10,000 步，已有自适应 1,000 步检查点留在原目录。每组评估后自动更新配对表。`gained` 和 `lost` 分别是左侧相对右侧新增和丢失的成功回合数。单独的 `steps` 指平均回合长度，`step` 指训练步数。

训练前核验数据哈希、配置、初始参数与原始检查点。恢复时重新推进随机批次发生器并校验批次哈希、有效参数、Adam 计数、控制器类型和状态。完成时再次校验全部批次哈希、模型标识和逐初态顺序。每组目录包含 `train.log`、`process.json`，其中保存日志和进程信息。进度文件中 `phase` 为 `completed` 才表示训练和评估均已完成。

## 运行与恢复

从仓库根目录使用原 OGBench 虚拟环境。`status` 重新生成配对表。`launch` 对正在运行或已完成的组跳过，对中断的组从最近保存点继续。

```sh
J=../quasimetric-rl-topology-improvements/experiments/ogbench_official_qrl/.venv/bin/python
"$J" -B -u -m experiments.qrl_power_adaptive.compare10k status
"$J" -B -u -m experiments.qrl_power_adaptive.compare10k launch
```

[训练代码](../../../experiments/qrl_power_adaptive/pointmaze10k.py) · [评估汇总与启动器](../../../experiments/qrl_power_adaptive/compare10k.py) · [自适应控制](../../../experiments/qrl_power_adaptive/controller.py) · [阻尼实现](../../../experiments/qrl_power_adaptive/damped.py)
