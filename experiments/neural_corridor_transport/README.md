# 32 步神经输运判别实验

固定 d=0，只训练流与乘子。32 条边每次全部参与梯度，目标入边没有曝光稀疏问题；真实最优候选流成本为 32。本实验检验优化可行性，不检验策略选路或完整 QRL 改进。

协议见 [PROTOCOL.md](PROTOCOL.md)。主实验为三个神经初始化；失败时按预定规则执行三个单分量/双分量表格替换对照。所有正式结果只取 20k 末步。表格替换也改变输出坐标与投影，因此不能单独证明网络容量不足。

在仓库根目录运行，输出必须为不存在的新目录：

```sh
env PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  MPLCONFIGDIR=/private/tmp/qrl-corridor-mpl \
  /Users/z./.codex/worktrees/5670/quasimetric-rl-topology-improvements/experiments/ogbench_official_qrl/.venv/bin/python \
  experiments/neural_corridor_transport/run.py /private/tmp/corridor-reproduction
```

不重训，仅独立核验和生成图：

```sh
env PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  MPLCONFIGDIR=/private/tmp/qrl-corridor-mpl \
  /Users/z./.codex/worktrees/5670/quasimetric-rl-topology-improvements/experiments/ogbench_official_qrl/.venv/bin/python \
  experiments/neural_corridor_transport/audit.py results/neural_corridor_transport_20261116

env PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/private/tmp/qrl-corridor-mpl \
  /Users/z./.codex/worktrees/5670/quasimetric-rl-topology-improvements/experiments/ogbench_official_qrl/.venv/bin/python \
  experiments/neural_corridor_transport/plot.py results/neural_corridor_transport_20261116
```

依赖：Python 3.10、JAX/JAXlib 0.4.35、Flax 0.10.2、Optax 0.2.4、NumPy 1.26.4、SciPy 1.14.1、Matplotlib 3.10.9。CPU；训练 FP32、全图指标用 FP64 重算。无需 MuJoCo、数据下载或 PointMaze checkpoint；只复用仓库内的 `ScalarMLP` 定义。冻结源码副本、环境与输入 SHA256 随结果保存。

`audit.py` 检查所有保存剖面、最终参数和 Adam 计数，并只读构造常数 w=32 验证流网络可表示性；不把构造结果交回训练。报告中的吸收是流质量，不是成功率。单走廊唯一动作使任意正流归一化后的策略相同，不能凭其到达宣称流已学好。

正式结果与分析见 [report.md](../../results/neural_corridor_transport_20261116/report.md)。
