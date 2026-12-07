# Powderworld-easy 的 plant 分叉

第二轮的五案例、达预算平方、检查点续训与多种子晋级口径见 [第二轮复跑说明](ROUND2.md)。

在同一张小图上比较四种像素 IQE critic 对路线频率的敏感性、真实动作差和长程距离精度。实验直接调用固定版本 OGBench 的 Powderworld 模拟器、`QRLAgent.create`、`GCIQEValue` 和离散 `QRLAgent.actor_loss`。数据由原生环境逐步重放产生。该轮的配置和八个终点见 [冻结配置](../../results/powderworld_paired_20261205/run_config.json) 和 [结果表](../../results/powderworld_paired_20261205/report.md)。

## 复跑

在仓库根目录执行。以下命令优先使用本工作树的官方环境，也适用于这次运行所用的相邻工作树。

```bash
OG=experiments/ogbench_official_qrl
if [ ! -x "$OG/.venv/bin/python" ]; then
  OG=../quasimetric-rl-topology-improvements/experiments/ogbench_official_qrl
fi
export OGBENCH_ROOT="$OG/vendor/ogbench"
P="$OG/.venv/bin/python"
E=experiments/powderworld_paired
R=results/powderworld_paired_replay
"$P" "$E/run.py" smoke --config "$E/config.json" --out "$R"
"$P" "$E/run.py" run --config "$E/config.json" --out "$R"
"$P" "$E/run.py" verify --out "$R"
```

在新机器上可先用 `bash experiments/ogbench_official_qrl/setup.sh` 建立本仓库的官方源码与 Python 环境。也可以显式设置 `OGBENCH_ROOT` 指向对应版本，并使用安装了 [锁定依赖](../ogbench_official_qrl/requirements-lock.txt) 的 Python。脚本会核对 [官方提交](../ogbench_official_qrl/OFFICIAL_COMMIT) 及源码改动。复跑仅生成这张诊断图，无需 play 数据集。

`smoke` 在独立初始化上计时。`run` 从共同初始化开跑，使用 [config.json](config.json) 的步数，保存固定输入、每组的最终距离矩阵和 actor 概率，再生成报告。相同配置中断后重启会保留已写全的终点，未写全的组从共同初始化重跑。若要更换预算，可在新的 `--out` 目录指定 `--steps N`。

`verify` 重新重放两种模拟器种子，检查原生后继、内部世界、终点、缺格下界和 BFS 成本，再复算查询、初始化、四个目标的梯度、AWR 优势、交付尺度、分差、翻转和 MAE。它用已保存的八个终点独立复算 CSV 与报告。

## 配对口径

- 两条路线的分叉都位于选 y 的阶段。每个候选动作花 1 步，完整新增一格 plant 花 3 步。重画回到原画面且画笔回到选材料阶段。可重放的原生动作、状态哈希与参考成本见 [fixture.json](../../results/powderworld_paired_20261205/fixture.json)。
- critic 的线性推远使用相同的可达查询批次。每次更新重新编码全部像素状态，以当前参数计算全部不同原生边。原平方对照用归一化频率计算平方风险及对偶梯度。最大值法和方案 A、B 分别按不加频率权重的最大值、二范数和逐边和计算。公式来源为 [最大值法](../../results/calibrated_max_20261117/report.md)、[方案 A](../../results/qrl_feasible_normalization_20261129/method.md) 和 [方案 B](../../results/qrl_exact_hinge_20261129/method.md)。
- 每个 AWR 源状态在每次更新有一个固定的可达目标，所有观测出边均可继续到达。所有组共享这份目标序列。对同一源的动作按显式边权归一化，各源的总质量相等。官方 AWR 使用该方法实际交付的距离计算优势。具体权重见 [edge_weights.csv](../../results/powderworld_paired_20261205/edge_weights.csv)。
- 用相同模拟器后继计算成本分数 `1 + d̂(s′,g)`。等成本分差为补 B 减补 A，重画分差分别减补 A 和补 B。并列容差固定为 0.25 原生步。长程 MAE 的样本为两端画笔都等待选材料、真实距离至少 18 步的全部可达有序点对。三个后继到长程目标的 MAE 另列。

## 第三轮

完整 play 策略成功率与多种子留出查询实验通过同一入口的 `round3` 子命令运行。[复跑命令与冻结设计](round3/README.md)
