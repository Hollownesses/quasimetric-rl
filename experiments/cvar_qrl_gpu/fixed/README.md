# 同池固定权重对照

本组在 PointMaze-medium-navigate-v0 上运行种子 0，共训练 100 万步。对照使用仓库原有的 `PanelReplay(log,seed,adaptive=False)`。1024 个样本各占 1/1024 的权重，局部预算为 0.05。CVaR 组使用同样的样本池，对平方违反量最高的四分之一样本校准。两组都先在 CPU 上初始化，再在物理 GPU 2 上更新。

## 运行记录

服务器目录为 `~/cvar_qrl_gpu_20261215/fixed`。两个进程共用同一套已校验的输入文件和虚拟环境，各自持有独立的优化器、采样器、日志和检查点。物理 GPU 2 只允许与这次相配对的 CVaR 进程并跑。以下命令在服务器执行。

```bash
cd ~/cvar_qrl_gpu_20261215
tmux -L cvar_qrl_gpu_20261215 ls
bash launch.sh status 0
bash fixed/launch.sh status
tail -n 4 fixed/train.log
tail -n 3 fixed/runs/seed0/pairing.jsonl
```

本次固定组会话为 `fixed_train`。如训练中断，请先确认旧进程已退出。以下命令将从固定组最近一次完整快照恢复，不会操作 CVaR 进程。

```bash
cd ~/cvar_qrl_gpu_20261215
tmux -L cvar_qrl_gpu_20261215 new-session -d -s fixed_train -c "$PWD" \
  'umask 077; bash fixed/launch.sh train >> fixed/train.log 2>&1; echo $? > fixed/train.exit'
```

在新目录部署时，先依照[主实验文档](../README.md)准备包与虚拟环境，并将 `fixed` 目录下的 `launch.sh`、`pair.py`、`expected.json` 和 `build.py` 放到服务器的 `fixed/`。先执行 `bash fixed/launch.sh bench` 跑 3000 步，完成断点和真实回合测试后再启动长训练。

## 如何核对同池

- [build.py](build.py) 验证主实验的三个脚本和输入清单，单独生成固定组的启动入口、恢复与评估代码。所有差异可在 `fixed/generated/changes.diff` 查看。风险与梯度计算均直接调用已打包的原始实现。
- [expected.json](expected.json) 来自本地历史固定组 `results/ar_qrl_panel_20261214/pointmaze/seed0/fixed`。两组初始参数、前 50 步预热、原始采样批次和样本池行序相同，局部权重的哈希应不同。
- [pair.py](pair.py) 在共同快照上逐项核对配置、采样器状态、样本池行号和权重。第 3000 和 10000 步核验所有原始批次哈希。之后每次保存会对哈希分段，若两组在不同位置额外暂停可能出现分段差异，此时应结合采样状态与样本池哈希判断。
- 批量均为 256，前向校准池均为 1024。若参与局部梯度的样本数量超过 256，原实现采用分层抽样。两组的 `progress.jsonl` 中 `metrics.exact` 记录每个区间内能够精确反传的更新占比。同样反传预算下的策略对照包含权重变化及其对梯度估计的影响。
- 两组每个正式检查点分别评估原生 actor 与独立追加 1000 步的 actor。每个策略评估 250 个完全相同的 MuJoCo 初态。两个结果都保留，单个训练种子的早期结果只用于观察趋势。

结果目录分别为 `runs/seed0/evaluations/` 与 `fixed/runs/seed0/evaluations/`。训练到 100 万步后，分别读取两处 `late_mean.json` 获得 80 万、90 万、100 万步的平均成绩。

## 首个共同检查点

2026 年 12 月 15 日，种子 0，第 10,000 步。两个原生策略使用相同的训练批次和初态，后处理分支的 1000 批样本也经哈希核对。

| 组别 | 原生策略 | 追加 actor | 原生 Task 3 | 追加后 Task 3 |
|---|---:|---:|---:|---:|
| [同池固定权重](verification/step_0010000/summary.json) | 168/250 | 168/250 | 0/50 | 0/50 |
| [CVaR](../verification/step_0010000/summary.json) | 150/250 | 177/250 | 0/50 | 0/50 |

分支之间的领先方向不同，单个早期检查点不足以判断尾部加权的稳定收益。前 1 万步中，在 50 步预热之后，CVaR 有 99.95% 的更新可以覆盖所有参与局部梯度的样本，固定组为 0.69%。这一差异提示应将当前比较解释为同反传预算下两种优化方法的整体效果。

可核对[采样与权重](verification/pairing.json)、[负载与梯度统计](verification/load.json)和[固定组断点恢复](verification/benchmark.json)。以上文件是首次部署期间保存的快照，后续进展以服务器日志为准。
