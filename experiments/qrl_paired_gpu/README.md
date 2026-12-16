# PointMaze 百万步配对实验

## Batch 256 正式实验

两批实验共用 [训练入口](batch256/train.py) 和 [启动脚本](batch256/launch.sh)。种子 10 至 19 各运行官方 QRL 与阻尼幂次一组，每组 100 万步。两组共用相同种子的批次序列，在同一型号 GPU 上配对比较。

| GPU | 训练种子 | 原服务器目录 |
|---|---|---|
| 1 | 10、11、12、14 | `~/qrl_paired_256_20261216` |
| 0 | 13、15、16 | `~/qrl_paired_256_extra_20261216` |
| 2 | 17、18、19 | `~/qrl_paired_256_extra_20261216` |

从本目录运行以下命令。直接执行 `bash batch256/launch.sh start` 沿用首次实验的 GPU 1 分组。按卡启动和单种子启动任选一种。

```bash
bash batch256/launch.sh start 1       # GPU 1 的四个种子
bash batch256/launch.sh start 0       # GPU 0 的三个种子
bash batch256/launch.sh start 2       # GPU 2 的三个种子
bash batch256/launch.sh start 13 0    # 单独启动种子 13 的配对实验
bash batch256/launch.sh status
```

训练复用本目录的 `bundle/`、[状态管理](state.py)、[评估](evaluate.py) 和 [GPU 环境锁](../qrl_power_gpu/environment.lock)。评估文件用相对链接共享，部署时需保留目录结构或复制链接目标。新运行保存在 `batch256/runs/`，与 batch 1024 分开。

归档前已核对两批原始训练脚本与 20 份运行配置中的 SHA-256。合并后的训练脚本哈希发生变化，原断点仍需使用对应的原版脚本续训。只读汇总两批已有结果可执行以下命令。

```bash
python3 -B report.py --batch-size 256 --runs \
    ~/qrl_paired_256_20261216/runs ~/qrl_paired_256_extra_20261216/runs
```

## Batch 1024 探索实验

服务器目录为 `~/qrl_paired_1024_20261215`。每个训练种子各跑一组官方 QRL 和一组阻尼自适应幂次优化，均为 1,000,000 步、batch 1024、Adam 学习率 0.0003。两个训练分支都使用 IQE、潜在动力学、DDPG+BC 和原始离线目标采样。QRL 调用固定版本的 `QRLAgent.update`。幂次组调用前次实验的 `kernel.functions` 和 `Damped(local=True, coupled=True)`，保留第一层变换和固定的偏置位移随机键 4267。配对时原始网络参数相同，变换后 critic 的初始函数不同。

| 训练种子 | 物理卡 | tmux 会话 |
|---|---|---|
| 10 | 0，RTX 5090 | qrl_10 和 damped_10 |
| 11 | 1，RTX 6000D | qrl_11 和 damped_11 |
| 12 | 1，RTX 6000D | qrl_12 和 damped_12 |
| 14 | 0，RTX 5090 | qrl_14 和 damped_14 |

同一种子固定卡型，网络和 NumPy 采样均使用该种子。训练过程中会核对共同断点的原始初始参数和累计批次摘要。种子 10 和 14 配对在 0 号卡，11 和 12 配对在 1 号卡。比较算法时优先看同种子的差值。2 号卡未使用。

种子 14 于 2026 年 12 月 15 日 22:44 追加。为保留既有断点的脚本校验值，使用独立的 `seed14/train.py`，只更改参数解析器允许的种子。复用同一批次采样、网络、优化、断点、评估和输出目录。初次首万步快照 `verification/first_10k.json` 仅涵盖先启动的三个种子。

### 查看进度和结果

在服务器执行以下命令。

```bash
cd ~/qrl_paired_1024_20261215
bash launch.sh status
tail -n 3 runs/*/seed*/train.log
```

每组在 3,000 步检验同一进程中从断点重放第 3,001 步的一致性，丢弃测试分支并从 3,000 步继续。每 5,000 步保存一次。模型、Adam、随机状态、幂次控制器及文件校验保存在 `runs/<方法>/seed<编号>/checkpoints/step_<七位步数>/` 下。恢复使用 `raw.msgpack`。评估点导出的 `state.msgpack` 已折入输入变换，仅用于推理。

以训练得到的联合策略直接评估，与 `~/qrl_batch_gpu_20261215/runs/qrl1024/` 下的 `joint` 口径一致。未添加额外 actor 更新。使用 `pointmaze-medium-navigate-v0` 的 5 个任务，每任务固定 50 个初态，温度为 0。在 1、3、5、10、20、30、50、80、90、100 万步评估。逐回合记录在 `evaluations/step_<七位步数>/all250.json`，每个评估点的汇总在同目录的 `summary.json`。最终查看 `results.json` 和 `late_mean.json`。后期均值取 80、90、100 万步的算术平均。报告按种子配对计算差值和样本标准差。

### 断点续训

如任务中断，先确认原卡没有其他实验，再选用对应命令。脚本会跳过已有会话或已完成的分支，核对 GPU UUID 和占用，读取最近完整保存的状态并补完中断的评估。

```bash
cd ~/qrl_paired_1024_20261215
bash launch.sh start 10 0
bash launch.sh start 11 1
bash launch.sh start 12 1
bash launch.sh start 14 0
```

本地新目录中的 `bundle` 链接到前次实验的冻结输入包。服务器端使用该输入包的独立副本，沿用 `~/qrl_power_gpu_20261215/.venv`。此前两套实验的训练代码和结果未改动。
