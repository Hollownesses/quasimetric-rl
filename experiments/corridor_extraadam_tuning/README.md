# 神经 ExtraAdam 定向调参

分开设置流与乘子学习率，先筛选比例，再做同预算恒定 / 衰减对照，最后锁定一个配置检查 5 个新初始化。目标、网络和联合验收保持不变。详细设计见 [PROTOCOL.md](PROTOCOL.md)。

从仓库根目录运行，输出目录必须不存在：

```sh
env PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  /Users/z./.codex/worktrees/5670/quasimetric-rl-topology-improvements/experiments/ogbench_official_qrl/.venv/bin/python \
  experiments/corridor_extraadam_tuning/run.py /private/tmp/extraadam-tuning-reproduction
```

运行完成后重算独立指标与选择过程，并绘图：

```sh
env PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  /Users/z./.codex/worktrees/5670/quasimetric-rl-topology-improvements/experiments/ogbench_official_qrl/.venv/bin/python \
  experiments/corridor_extraadam_tuning/audit.py results/corridor_extraadam_tuning_20261116

env PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/private/tmp/qrl-corridor-mpl \
  /Users/z./.codex/worktrees/5670/quasimetric-rl-topology-improvements/experiments/ogbench_official_qrl/.venv/bin/python \
  experiments/corridor_extraadam_tuning/plot.py results/corridor_extraadam_tuning_20261116
```

`optimizer.py` 的 `extraadam_step` 可接到其他神经图实验，不含走廊拓扑或参考解。传入参数树、有符号梯度算子、Adam 矩状态和每组学习率：

```python
from experiments.corridor_extraadam_tuning.optimizer import (
    adam_normalizer, extraadam_step, rate_factor,
)

normalizer = adam_normalizer()  # beta1=0, beta2=.999, eps=1e-8
opt = normalizer.init(params)  # params={'w': ..., 'u': ...}

# operator must return {'w': grad_w H, 'u': -grad_u H} on the same batch.
# Count TWO gradient calls per outer iteration; use the same rate in its two stages.
factor = rate_factor(2 * outer_iteration, selected_config['schedule'])
rates = {k: selected_config['lr_' + k] * factor for k in ('w', 'u')}
params, opt = extraadam_step(params, opt, operator, normalizer, rates)
```

矩状态必须跨迭代延续，第二次增量从该轮原参数校正。新图实验需要自己的损失和约束审核；本轮不训练 d，不构成双路线验证。

`candidate.json` 保存按协议锁定的配置，无论验收结果如何都会输出。其 `corridor_candidate_passed` 只有在 3 个调参 seed 和 5 个新 seed 均稳定**联合**通过时才为 true。报告同时分别呈现输运与乘子的结果；采用一个配置作为新实验的起点，不应被表述为它已经通过联合验收。新拓扑应从新初始化和零优化器时钟开始使用这个配置，不能直接继承走廊训练末段的小学习率或矩状态。

[报告](../../results/corridor_extraadam_tuning_20261116/report.md) · [锁定候选配置](../../results/corridor_extraadam_tuning_20261116/candidate.json) · [完整精度汇总](../../results/corridor_extraadam_tuning_20261116/summary.csv)
