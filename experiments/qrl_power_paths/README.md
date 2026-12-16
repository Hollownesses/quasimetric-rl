# 幂次能量与路径偏好

[本次报告](../../results/qrl_power_paths_20261213/report.md) · [原方法](../../results/qrl_geometry_flow_20261213/method.md)

所有命令从仓库根目录执行。图上的更新只用单步距离、观测成本、日志权重和查询。`optimum.py` 独立求解并验证无参数限制时的目标，`compare.py` 只在训练完成后使用它。旧模型与新模型的训练数据均留在本地。脚本依赖仓库已有的配对检查点和本机两个虚拟环境。

## 图实验

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
T=../quasimetric-rl/.venv/bin/python
J=../quasimetric-rl-topology-improvements/experiments/ogbench_official_qrl/.venv/bin/python

for method in log8 lin8 log32 lin32
do
  "$T" -B -u -m experiments.qrl_power_paths.neural "$method" u_heavy v_heavy uniform rare
done
for method in log8 lin8 log32
do
  "$T" -B -u -m experiments.qrl_power_paths.neural "$method" long
done
for method in lin32 log128
do
  "$T" -B -u -m experiments.qrl_power_paths.neural "$method" long --seeds 2001
done

"$T" -B -m experiments.qrl_power_paths.optimum
"$T" -B -m experiments.qrl_power_paths.compare
"$J" -B -m experiments.qrl_power_paths.plot
```

结果根目录为 `results/qrl_power_paths_20261213`。已有 `end.json` 的训练会跳过。图实验的 `trace.npz` 在六节点中每 100 步记录一次完整距离矩阵，在长路径中每 500 步记录所有边距离和目标距离。`model.pt` 保存网络和 Adam。原版 QRL 来自 `qrl_b_six_node_paired_20261206` 与 `suite_calibrated_max_20261120/comparison`。首次配对还与 `qrl_budget_transfer_20261213` 中的 QRL 复跑逐样本核对。

## PointMaze

本轮只启动一次 10,000 步对数八次幂训练。启动命令如下。训练仍在运行时请保留当前进程，进度每 50 步更新。

```sh
J=../quasimetric-rl-topology-improvements/experiments/ogbench_official_qrl/.venv/bin/python
D=results/qrl_power_paths_20261213/pointmaze/log8
mkdir -p "$D"
nohup "$J" -B -u -m experiments.qrl_power_paths.pointmaze </dev/null >> "$D/train.log" 2>&1 &
```

`progress.json` 记录进程、阶段、更新次数、最近的检查点和训练读数。程序在第 1 步和之后每 500 步轮换保存两份状态。第 1,000 步核对既有短训的参数和批次哈希。训练完成后写入 `model.json` 与 `state.msgpack`，再复用原评估器，写入 `evaluation.json` 和 `candidate_values.npz`。评估只用最后一步模型。若进程意外退出，可在确认旧进程已停止后用同一命令追加 `--resume` 恢复，程序会通过回放数据抽样来恢复随机数状态，并核对批次哈希。
