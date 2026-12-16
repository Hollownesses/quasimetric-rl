# 无教师准度量训练与任务 4 诊断

[实验报告](../../results/qrl_geometry_flow_20261213/report.md)　·　[几何目标和理论](../../results/qrl_geometry_flow_20261213/method.md)　·　[51 个比较的解释](../../results/qrl_geometry_flow_20261213/task4.md)

从仓库根目录执行，使用已有的同级 OGBench 虚拟环境和训练数据。本次使用 JAX 0.4.35、Flax 0.10.2、Optax 0.2.4、NumPy 1.26.4、SciPy 1.14.1。默认输出在 `results/qrl_geometry_flow_20261213`。重跑请指定新目录。只检查现有结果时不要设置环境变量 `GEOMETRY_FLOW_OUT`，可直接运行最后的 `verify`。

## 单独训练

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
PYTHON=../quasimetric-rl-topology-improvements/experiments/ogbench_official_qrl/.venv/bin/python
export GEOMETRY_FLOW_OUT="$(mktemp -d /private/tmp/qrl-geometry.XXXXXXXX)"
"$PYTHON" -m experiments.qrl_geometry_flow.learn 0 log8 lin8
"$PYTHON" -m experiments.qrl_geometry_flow.evaluate 0 log8 lin8
```

`learn.py` 是新的优化目标。只用普通单步转移和独立日志目标。`path_regret.train.fit` 为通用训练器，初始网络中的旧 regret 头和对偶参数在两种新目标下均为未使用参数。复用旧训练器的历史字段，`short` 和 `long` 为查询效用和边代价，`lambda` 和 `regret` 在新目标下分别记查询径向推力、边径向阻力。总成本为边代价减去查询效用。评估器复用旧程序，忽略新方法 `metrics.json` 内与未训练 regret 头相关的附加读数。

## 从新目录复跑全部实验

以下命令使用另外的空目录。前三种子的对比默认复用 `results/path_regret_20261213` 中已评估过的 `qrl_iid`、`qrlfast_iid` 和 `tail_iid`，重新训练的两个 QRL 基线用于逐数组核对。三个目录分别对应原 QRL 目标、快速乘子、此前的条件下尾。这些文件、同一冻结位移模型和旧病例为评估依赖。`fresh` 在冻结模型后只使用重置采样、真实环境和神经位移模型做新初态评估。额外的 50 个初态以 92531 开始。

```sh
export GEOMETRY_FLOW_OUT="$(mktemp -d /private/tmp/qrl-geometry-all.XXXXXXXX)"
for seed in 0 1 2 3 4 5
do
    "$PYTHON" -m experiments.qrl_geometry_flow.learn "$seed" qrl_iid qrlfast_iid log8 lin8
    if [ "$seed" -lt 3 ]
    then
        "$PYTHON" -m experiments.qrl_geometry_flow.learn "$seed" log4
        "$PYTHON" -m experiments.qrl_geometry_flow.evaluate "$seed" log8 lin8 log4
    else
        "$PYTHON" -m experiments.qrl_geometry_flow.evaluate "$seed" qrl_iid qrlfast_iid log8 lin8
    fi
done
"$PYTHON" -m experiments.qrl_geometry_flow.score
"$PYTHON" -m experiments.qrl_geometry_flow.robust
"$PYTHON" -m experiments.qrl_geometry_flow.fresh generate
for seed in 0 1 2 3 4 5
do
    "$PYTHON" -m experiments.qrl_geometry_flow.fresh "$seed"
done
"$PYTHON" -m experiments.qrl_geometry_flow.fresh aggregate
```

### 对上次冻结模型的因果诊断

`decompose`、`interventions`、`teacher`、`exposure`、`support` 只用于上一轮模型。需有 `results/qrl_projected_20261213`、`results/tail_diagnosis_20261213` 以及上一轮相应源代码。探针读取、邻近动作检索、区域干预和网格判据均与主训练严格隔离。重放依赖相同数值栈和平台，若优化路径分叉会由步长检查及末步参数检查报错。

```sh
for seed in 0 1 2
do
    "$PYTHON" -m experiments.qrl_geometry_flow.decompose "$seed"
    "$PYTHON" -m experiments.qrl_geometry_flow.interventions "$seed"
    "$PYTHON" -m experiments.qrl_geometry_flow.interventions "$seed" wide
done
"$PYTHON" -m experiments.qrl_geometry_flow.teacher
"$PYTHON" -m experiments.qrl_geometry_flow.support
"$PYTHON" -m experiments.qrl_geometry_flow.exposure
"$PYTHON" -m experiments.qrl_geometry_flow.proof_tests
"$PYTHON" -m experiments.qrl_geometry_flow.plots
```

### 官方完整框架的独立试验

复用 `experiments/qrl_budget_transfer` 的日志抽样工具和已有的 1,000 步原生 QRL 记录。对照文件在 `results/qrl_budget_transfer_20261213/pointmaze/seed0/qrl`。评估原版的代码路径另有 `official qrl` 便于复测，汇总默认对照已归档原生记录。不要在主训练中使用诊断数据。

```sh
"$PYTHON" -m experiments.qrl_geometry_flow.official train
"$PYTHON" -m experiments.qrl_geometry_flow.official log8
"$PYTHON" -m experiments.qrl_geometry_flow.score official
"$PYTHON" -m experiments.qrl_geometry_flow.verify
```

[最初对照](PROTOCOL.md)　·　[追加训练种子](EXTENSION.md)　·　[新初态复评](HOLDOUT.md)
