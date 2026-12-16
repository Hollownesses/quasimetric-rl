# 限制局部松弛预算转移的 QRL 实验

[预定主比较](PROTOCOL.md) · [补充比较的选择依据](SENSITIVITY.md) · [实验报告](../../results/qrl_budget_transfer_20261213/report.md) · [推导](../../results/qrl_budget_transfer_20261213/method.md)

## 如何接入

原版由仓库指定版本的 `QRLAgent.create` 创建。[agent.py](agent.py) 中的 `BudgetQRL` 仅覆盖 `value_loss`，保留原来的全局推远、乘子和停止梯度位置。设置 `budget_mode` 为 `bt4`、`bt16` 或 `l4` 即切换单步违反的统计量。`bt1` 用于对照完整梯度。原版和新方法使用相同的 IQE、目标采样、Adam、策略损失、动力学设置及模型容量。Powderworld 采用原有离散 AWR，PointMaze 采用仓库里的 DDPG+BC 配置。

- [theory.py](theory.py) 与 [matched.py](matched.py) 只求解析对照。匹配有效预算的原版只在解析层面比较。
- [neural.py](neural.py) 跟随每张图已有的 PyTorch 协议。U/V 使用共享编码器和对偶更新，稀有边及均匀边沿用 NodeIQE 和增广拉格朗日，256 状态图使用分层采样。最优值仅在模型训练结束后读入。
- [bench.py](bench.py) 使用官方 `GCDataset` 抽样，再按抽到的索引读取真实观测。只将观测、后继、目标和动作送入神经网络。每 250 步保存完整参数和 Adam 状态。恢复训练时重放相同的抽样流并检查摘要。
- [evaluate.py](evaluate.py) 只读取末点，在真实环境运行策略。此外用 PointMaze 两套参考网格排序一致的后继对检查 critic。网格不参与训练或产生 rollout 动作。
- [gradients.py](gradients.py) 在冻结模型上重新求单步风险的参数梯度，每个环境使用固定探针中的前 16 批。它不会更新参数。
- [powder_probe.py](powder_probe.py) 在相同日志样本和轨迹目标上核对 Powderworld 三个动作阶段的 AWR 优势和权重。
- [verify.py](verify.py) 检查解析解、图实验端点、模型摘要、初始化、批次、探针和评估案例是否可比。

## 在当前工作区复现

在仓库根目录运行。需要已有的两个本地 Python 环境、同级仓库的 OGBench `a977253ce5b88434f4e4f531c50047cc95993a51`、官方 PointMaze 数据、Powderworld 转移缓存及仓库归档的图初值和评估案例。`QRL_BT_OUT` 指向一个新目录以免覆盖已完成的实验。

```sh
export QRL_BT_OUT="$(mktemp -d /private/tmp/qrl-bt.XXXXXXXX)"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 JAX_PLATFORMS=cpu
TORCHPY=../quasimetric-rl/.venv/bin/python
JAXPY=../quasimetric-rl-topology-improvements/experiments/ogbench_official_qrl/.venv/bin/python
pkg=experiments.qrl_budget_transfer

"$JAXPY" -B -u -m "$pkg.theory"
for mode in qrl l4 bt4 bt16
do
    "$TORCHPY" -B -u -m "$pkg.neural" "$mode"
done
"$JAXPY" -B -u -m "$pkg.verify" graphs
"$JAXPY" -B -u -m "$pkg.matched"

for env in pointmaze powderworld
do
    "$JAXPY" -B -u -m "$pkg.run_pilot" "$env"
    "$JAXPY" -B -u -m "$pkg.sensitivity" "$env"
    "$JAXPY" -B -u -m "$pkg.gradients" "$env"
done
"$JAXPY" -B -u -m "$pkg.powder_probe"
"$JAXPY" -B -u -m "$pkg.verify" all
"$JAXPY" -B -u -m "$pkg.tables"
"$JAXPY" -B -u -m "$pkg.plots"
```

主实验入口 `run_pilot` 依次训练原版、L4、κ=4，再逐一评估。只跑其中一种可传 `--only bt4` 等参数。κ=16 通过 `sensitivity` 单独启动。两者均跳过已完成的末点。`theory` 要求新建输出。默认结果目录是 `results/qrl_budget_transfer_20261213`。复现命令生成数字结果与表格，实验解读和协议属于本次运行的独立记录。

## 只读输入

- `../quasimetric-rl-topology-improvements/experiments/ogbench_official_qrl` 下的 `vendor/ogbench` 与 `data/pointmaze-medium-navigate-v0.npz`。
- `results/powderworld_round3_20261205/public/data` 的原始图像、动作、终止标记和上层清单。
- `results/qrl_exact_hinge_20261129/six_node_neural` 的图配置与初始权重，`results/qrl_b_six_node_paired_20261206` 的原版末点用于数值核验。
- `configs/mechanism_suite/local_comparison.json` 的长路径超参数，`results/ogbench_calibrated_max_v3_20261124/paired_cases.json` 与 `results/ogbench_max_path_preference_20261127/starts.npz` 的固定评估样本。
