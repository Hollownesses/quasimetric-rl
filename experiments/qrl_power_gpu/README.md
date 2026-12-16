# PointMaze 百万步单种子 GPU 对照

训练与评估位于服务器 `/home/zzw/qrl_power_gpu_20261215`，物理 2 号卡。`tmux` 独立服务名为 `qrl_power_gpu_20261215`，训练会话名为 `pair_train`。本地目录只保留独立入口、输入包和[启动核验记录](verification/launch.json)。该记录是首次正式评估结束后的一次快照。随后进度以服务器为准。

## 查看当前结果

在服务器执行以下命令。

```bash
cd ~/qrl_power_gpu_20261215
bash launch.sh status
tmux -L qrl_power_gpu_20261215 ls
tail -n 3 runs/damped/train.log
tail -n 3 runs/schedule/train.log
```

每种方法都使用 `pointmaze-medium-navigate-v0`、种子 0、Adam 学习率 0.0003 和批量 256。共用同一初始化、IQE、潜在动力学、DDPG+BC、重标目标抽样和第一层变换。`damped` 复用每步尾部检查与每 100 步的割线阻尼。`schedule` 使用原始时间表，更新编号从 1 开始，$p=2+11\min((t-1)/999,1)$，$K=2^{p-1}$，从第 1,000 步起保持 13 和 4,096。百万步训练沿用了原来的 1,000 步预热时长。

- 两组各自先测速 3,000 步，保存原始状态并检查同进程内第 3,001 步的一致性。测试时的五个回合与临时的下一步更新均不进入训练。测速通过后正式训练从 3,000 步继续，最终各为 1,000,000 步。
- 每一万步自动保存恢复点。第 10,000、100,000、300,000、500,000、1,000,000 步额外导出已折入输入变换的推理状态，执行固定 250 个初态、每个任务 50 个、温度 0 的评估，另保存原有的 121 动作诊断与日志违约统计。训练时不使用评估结果。
- `runs/<方法>/checkpoints/step_0010000/` 中 `raw.msgpack` 包含网络、Adam 和 JAX 随机状态，另有控制器、NumPy 采样状态及完整性校验。恢复使用原始权重，`state.msgpack` 用于推理。`runs/<方法>/evaluations/step_0010000/summary.json` 记录成功数、各任务成功数和诊断，`all250.json` 保存逐回合结果。目录步数以七位十进制补零。各自训练结束后产生 `results.json`。
- 首万步的采样哈希和本地实验相同。其后每 100 步用前一段的哈希链接下一段，方便快速恢复。状态文件 `status.json` 为当前进度，`latest.json` 为最近提交的断点。日志为追加式，硬中断后可能包含重跑的步数。
- 初始化原始权重与 Mac 一致，输入重参数化后的服务器 CPU 权重与 Mac 一致，服务器 GPU 和 CPU 的有效权重最大绝对差为 $5.96\times10^{-8}$。两组 GPU 初始参数一致。恢复时核验了 Adam、原始参数、PRNG、控制器和抽样。在同一进程重放下一次更新逐位相同。新进程第 3,001 步的梯度范数相对差分别为 0.0448%（阻尼）和 0.000014%（预设），相同训练协议不保证跨进程逐位复现。

## 断点续训

无需给运行中的任务重复启动。若断电或两组退出，确认 2 号卡空闲，在服务器运行以下命令。脚本会再次检查卡的 UUID、进程和显存，检查两组测速通过标记，恢复各自最后一个已原子提交的断点，并补完中断的评估。

```bash
cd ~/qrl_power_gpu_20261215
tmux -L qrl_power_gpu_20261215 new-session -d -s pair_train -c "$PWD" \
  'umask 077; bash launch.sh train >> train.log 2>&1; echo $? > train.exit'
```

只恢复一个方法时在 `train` 后附加 `damped` 或 `schedule`。同一个目录有启动锁和单方法锁。安全退出使用工作进程的 SIGTERM，正常情况下会在下个 100 步边界保存，评估阶段会记录已完成回合。硬中断使用最近完整断点。

## 复现输入和运行环境

本地在本目录执行 `python3 -B pack.py`。打包程序验证旧实验的源文件哈希与 OGBench 固定版本，抽取原始 JAX 函数，复制控制器、离线数据和初态。已有包先校验再复用。`bundle/` 和 `inputs.tar.gz` 属于本地生成物。该目录不改变原来的本地实验。

服务器新建空目录并上传 `train.py`、`state.py`、`evaluate.py`、`status.py`、`launch.sh`、`inputs.tar.gz` 和 `environment.lock`。解包后使用 Python 3.11 和锁定依赖。本次在独立目录复制了服务器已有且锁文件相同的运行环境，原环境没有改动。新建环境时可以使用以下命令。

```bash
tar -xzf inputs.tar.gz
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r environment.lock
nvidia-smi -i 2 --query-gpu=uuid --format=csv,noheader > gpu2.uuid
bash launch.sh bench
```

测速通过后可用上面的 tmux 命令启动。`launch.sh` 通过 UUID 仅暴露物理 2 号卡，进程内 JAX 显示 `cuda:0`。两组共享同一张卡，训练耗时和评估耗时分别受负载、编译和仿真影响。
