# 32 步走廊鞍点求解器对照

保持原走廊、目标、网络和联合验收不变。测试直接变量的 PGDA / EG / PDHG，以及神经参数的 Adam / ExtraAdam（两个 beta1、三个学习率、三个初始化）。每个设置 40k 梯度/算子等价调用；按最后 10% 的每次迭代验收稳定性。

正式协议见 [PROTOCOL.md](PROTOCOL.md)。ExtraAdam 每轮预测与校正更新矩两次，校正增量施加到本轮原参数，严格区分梯度预算与参数更新数。PDHG 只对直接 f/u 变量使用，不能将凸理论外推到神经网络。

从仓库根目录运行，输出目录须全新：

```sh
env PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  MPLCONFIGDIR=/private/tmp/qrl-corridor-mpl \
  /Users/z./.codex/worktrees/5670/quasimetric-rl-topology-improvements/experiments/ogbench_official_qrl/.venv/bin/python \
  experiments/corridor_saddle_solvers/run.py /private/tmp/corridor-solvers-reproduction
```

独立核验（只读保存的参数与输出，不续训；额外一次求解器映射仅作不动点残差诊断）：

```sh
env PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  /Users/z./.codex/worktrees/5670/quasimetric-rl-topology-improvements/experiments/ogbench_official_qrl/.venv/bin/python \
  experiments/corridor_saddle_solvers/audit.py results/corridor_saddle_solvers_20261116
```

生成图：

```sh
env PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/private/tmp/qrl-corridor-mpl \
  /Users/z./.codex/worktrees/5670/quasimetric-rl-topology-improvements/experiments/ogbench_official_qrl/.venv/bin/python \
  experiments/corridor_saddle_solvers/plot.py results/corridor_saddle_solvers_20261116
```

依赖沿用上轮环境：JAX/JAXlib 0.4.35、Flax 0.10.2、Optax 0.2.4、NumPy 1.26.4、Matplotlib 3.10.9；实际版本、设备、源码哈希存于 manifest。训练 FP32，验收 FP64。目标、解析解和 LP 参考不用于训练标签或初始化。

完整结果见 [report.md](../../results/corridor_saddle_solvers_20261116/report.md)，每组保留完整 checkpoint、固定间隔剖面和全部稳定窗口状态。所有网格配置均报告，不因失败删组。
