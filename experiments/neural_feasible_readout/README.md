# 可行读出 QRL 的设计核验

[完整算法、推导、环境接入与实验设计](../../results/neural_feasible_readout_20261211/method.md)

`core.py` 提供有限特征库的凸读出、全行分离和价格采样；`verify.py` 核验包络梯度、采样系数、重复边不变性、神经 Adam 提案及新特征学习，并给出 AWR 提取的反例。

这不是 Powderworld/PointMaze 正式训练入口。没有修改现有训练器、恢复已停止任务或启动新环境回合。

在仓库根目录使用现有 NumPy/SciPy/JAX/Optax 环境，并指定新的输出文件：

```bash
env PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  ../quasimetric-rl-topology-improvements/experiments/ogbench_official_qrl/.venv/bin/python \
  -B -m experiments.neural_feasible_readout.verify \
  --out /private/tmp/neural-feasible-readout-verification.json
```

程序拒绝覆盖已有结果。主问题只读取神经特征、单步成本和查询分布。最短路在神经训练结束后才计算，供评估和独立的理想表示核验使用。数值为 FP64；真实神经部署仍需复核推理精度及完整边支持。
