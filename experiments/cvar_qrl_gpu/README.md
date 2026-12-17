# PointMaze CVaR-QRL 单卡长训练

本目录独立于 `experiments/ar_qrl_cvar`。训练使用 `pointmaze-medium-navigate-v0`，当前服务器运行种子 0，目标为 1,000,000 次联合更新。原始代码、数据和本地结果均只读。

## 查看服务器运行

进入服务器后使用以下命令查看最近一次报告、已提交检查点和日志。时间戳字段 `utc` 为 UTC，换算北京时间加 8 小时。

```bash
cd ~/cvar_qrl_gpu_20261215
bash launch.sh status 0
tmux -L cvar_qrl_gpu_20261215 ls
tail -n 10 train.log
```

本次独立 tmux 服务的会话名为 `cvar_train`。实际进程由 `runs/seed0/status.json` 记录。评估阶段 `phase` 为 `evaluating`，步数保持不变，单卡负载降低。可查看 `runs/seed0/evaluations/step_0010000/joint/episodes.json` 等文件的进度。整个进程退出后，`train.exit` 记录退出码，成功为 0。

## 断点恢复

确认旧进程已经退出且物理 2 号卡空闲后，在同一目录再次启动。运行中的任务无需执行此命令。脚本用文件锁阻止同种子重复写入，按 GPU UUID 核实 2 号卡并两次检查利用率、显存和计算进程，任何检查不通过都会退出。日志中的 `cuda:0` 是屏蔽其他两张卡后的进程内编号。

```bash
cd ~/cvar_qrl_gpu_20261215
tmux -L cvar_qrl_gpu_20261215 new-session -d -s cvar_train -c "$PWD" \
  'umask 077; bash launch.sh train 0 >> train.log 2>&1; echo $? > train.exit'
```

训练阶段收到 SIGINT 或 SIGTERM 会在当前更新结束后额外保存一次。若进程在评估阶段退出，恢复时优先完成对应评估，复用符合模型和初态哈希的已保存回合。硬中断后从最近一次完整快照继续。正常训练每 5,000 步保存一次，保留所有已提交快照。快照包括完整 Flax 状态、Adam 动量、JAX 随机密钥、离线采样的 NumPy 状态、局部样本池及其独立随机数状态和校验值。临时目录完成后才重命名为正式快照。训练进度日志采用追加模式，硬中断后未提交的步数可能重复，分析时以最后一次同一步记录和正式快照为准。

## 训练一致性

- `pack.py` 核对原算法源码、OGBench 固定提交、离线数据和评估初态的哈希。打包时直接复制历史版本，`runtime.py` 仅用于定位打包后的文件。原生 actor 后处理函数从原文件逐字提取。
- 先用 CPU 生成和历史种子 0 完全相同的初始参数，再把网络放到 GPU。每批 256，样本池 1024，前 50 步预热，之后沿用原来的尾部四分之一风险、0.05 预算、NumPy/SciPy 标量求根、隐式梯度、IQE、潜在动力学、DDPG+BC 和 Adam。不同硬件的浮点计算会使后续训练轨迹不同。
- 本地测试对照初始参数、第 50 步完整预热状态、第 51 和 100 步的样本池、权重和反传行哈希。GPU 在第 3,000、10,000 步校验与历史实验相同的原始批次和样本池行顺序。之后利用快照中的采样状态及分段哈希恢复，避免重放所有历史更新。
- 第 3,000 步在内存中对比直接继续和从磁盘恢复的下一次更新。两者都丢弃，正式训练从第 3,000 步恢复。测速阶段的每任务 1 回合和额外 3 步 actor 仅用于验证路径。正式统计不包含这些回合。

## 正式评估

固定评估步数为 10k、30k、50k、100k、200k、300k、500k、800k、900k、1000k。每次评估两种策略，每种在同一组 250 个完整 MuJoCo 初态上执行，五项任务各 50 例，温度 0，最多 1000 步。

1. `joint` 为当前联合训练策略。
2. `actor_only` 在该快照的独立分支上额外训练 1000 步原生 actor，保留原 Adam 状态。冻结其余参数，核对哈希，恢复主训练的采样随机数状态。该分支不写回联合训练。

`evaluations/step_XXXXXXX/summary.json` 保存两组成绩。每组的 `task3/` 保存第 3 项任务逐步轨迹。单独的 `task3_geometry.json` 在已有的 0.2 间距参考网格上记录 50 个目标对应的下降路线数和绕墙入口的距离上升比例。这些几何计算只用于检查点分析，不参与训练、选动作或选模型。最后的 `late_mean.json` 汇总 800k、900k、1000k 的等权平均。当前仅有一个训练种子。

## 复现和部署

在本地本目录执行 `python3 -B pack.py`。依赖原仓库及并列目录 `quasimetric-rl-topology-improvements` 的固定版本和数据。生成的 `bundle/` 与 `inputs.tar.gz` 不纳入版本控制。已有包再次运行会核实清单并复用，不会覆盖原算法。

可用原本地环境执行独立 CPU 检验。

```bash
J=../../../quasimetric-rl-topology-improvements/experiments/ogbench_official_qrl/.venv/bin/python
JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  "$J" -B -u train.py test
```

在新的服务器空目录中放入 `inputs.tar.gz`、`train.py`、`assessment.py`、`checkpoint.py`、`launch.sh` 和 `environment.lock`。使用 Python 3.11 与 uv 安装专用环境。若更换机器，先核对脚本中物理卡的编号和 UUID。现有服务器已完成这些操作。

```bash
tar -xzf inputs.tar.gz
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r environment.lock
bash launch.sh bench 0
```

测速通过会生成 `runs/seed0/benchmark.json`。随后使用上文的 tmux 启动命令。当前运行的设备依赖见 [environment.lock](environment.lock)，实测记录见 [benchmark.json](verification/benchmark.json)，训练设置见 [config.json](verification/config.json)。
