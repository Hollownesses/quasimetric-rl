**日志参考流可行，但当前 d+f 神经原型在固定的 512 步预算内仍未学出可执行到达策略。**

本轮完成离线预检和 QRL / superflow × A/B 四组复验。两组参考流覆盖 100% 的需求；训练后 superflow 的目标吸收仅覆盖约 **0.000303%**，原 19 个固定目标初态均为 **0/19** 到达。QRL 为 **19/19、18/19**。这排除了本轮“经验日志中不存在满足源需求的流”这一解释，暴露出当前流表示的输出尺度及乘子空间分辨不足。不能据此断言无限预算、整个神经函数类或理想总体目标不可行。

主流程耗时 **382.29 秒**，独立交付核验 1.72 秒；无续训、调参或额外 seed。四组共用原 100k checkpoint、seed 2001、batch 256、512 步和相同原离线采样流，只评第 100512 步。旧实现和 [上一轮负结果](/Users/z./Documents/博士/本科毕设/quasimetric-rl-mechanism-diagnostics/results/ogbench_superflow_20261115/report.md) 保持不变。

**预检及训练前固定的验收。** 目标仍为 (8,20)、半径 1；(4,8) 没有训练源需求。源池 C 包含 68,952 个日志状态行（68,945 个不同观察状态），覆盖 275 个 episode，每个源均有同 episode 内不超过 256 步的完整原日志续程首次进入目标圆。A/B 池按原路线独占单元内的起点位置划分，分别含 25,463 / 14,503 行；没有按动作、最短路或模型分数筛选续程。

新需求为 mu_A=.55 Unif(C)+.45 Unif(A)，mu_B 同理，质量各为 1。原探针 .05 与随机源 .50 合并为共同源池 .55，保留 .45 定向重权。A 组落在 A/B 区域的需求为 .653107/.115684，B 组为 .203107/.565684；其余区域均为 .231209。

| 参考流预检 | A | B |
|---|---:|---:|
| 非终点净出流误差 L1 | 4.62e-15 | 4.28e-15 |
| 目标吸收 / 需求 | 1.000000 | 1.000000 |
| 目标出流 | 0 | 0 |
| 总流量＝需求加权日志续程长度 | 120.0292 | 104.3246 |
| 最大密度比 w_ref=f/p | 6460.18 | 9736.96 |
| E_p[w_ref²] | 296589.61 | 291759.92 |
| 有效样本比例 ESS/N | 4.858% | 3.730% |

相同 (s,a,g) 输入共享权重的检查也通过：19 个重复输入行经组内平均后参考权重没有变化。预检证明有限日志上的非负函数流可行，**不证明当前两层 128 单元网络能精确表达参考流**。密度比规模在训练前公开，不设事后规模上限来选择是否运行。

参考流和到达行另存于 `reference_flow.npz`；训练只读取原转移及 `query_distribution.npz` 的源行、mu、目标。没有参考流标签或初始化。两方法在同组读取逐项相同的 131072 个源查询，四组各读取相同 131072 条日志边。边流 SHA256 与历史结果完全一致；其中实际采到 29 条目标入边。

训练前固定通过条件：源集合正部亏损 D_source≤.05、全部非终点正部亏损 D≤.05、目标吸收/需求≥.95，并且原 19 个初态至少 18 个成功且探针成功。完整 [冻结协议](/Users/z./Documents/博士/本科毕设/quasimetric-rl-mechanism-diagnostics/experiments/ogbench_superflow/fixed_goal/PROTOCOL.md) 在参考流计算前写入。本轮只改源分布和目标边际；QRL 保留官方 dynamics、DDPG+BC 及原 future actor goals，新 actor 保留 detached w 加权似然。属于完整算法比较，不能单独归因于 critic。

**真实执行与固定动作诊断。** m=Q_B−Q_A；m>0 偏好动作 A。全部执行使用末步 actor 均值、原物理初态、256 步时域。失败计 256 只用于截断成本，不作为成功到达时间。

| 组 | 固定动作分差 m | 到达数 / 19 | 成功到达步数均值 | 截断步数均值 | 探针实际执行 |
|---|---:|---:|---:|---:|---|
| QRL A | -1.246597 | 19 | 68.42 | 68.42 | B 分支，90 步到达 |
| QRL B | +1.253952 | 18 | 70.72 | 80.47 | A 分支，79 步到达 |
| superflow A | -0.965858 | 0 | — | 256.00 | 未进入 A/B 分支，失败 |
| superflow B | -0.965843 | 0 | — | 256.00 | 未进入 A/B 分支，失败 |

QRL 换查询权重后仍翻转。superflow 未翻转，但两组几乎学成同一个缺流解，不能把“不翻转”当作决策缺陷已修复。QRL B 唯一失败初态是 background_B_4；superflow 的 A/B 背景各 9 个也全部失败。相对配对 QRL，superflow 的平均截断步数分别增加 187.58 / 175.53。

![固定初态真实轨迹：红线为探针，蓝线为其余18个初态，绿圆为目标](/Users/z./Documents/博士/本科毕设/quasimetric-rl-mechanism-diagnostics/results/ogbench_superflow_fixed_goal_20261116/routes.png)

**全日志流验收。** p 为 100 万有效日志边上的均匀分布，f=w/10^6；合并相同实际观察状态后计算净出流。D_source 是所有有需求状态上的正部亏损之和，D 包含全部非终点状态。下表质量单位以总需求 1 为基准，并非连续环境的守恒证书。

| 末步量 | superflow A | superflow B |
|---|---:|---:|
| D_source | 0.999999002 | 0.999999003 |
| D | 1.000027419 | 1.000027401 |
| 目标吸收 / 需求 | 3.030413e-6 | 3.029173e-6 |
| A 区源亏损 | 0.653106914 | 0.203106914 |
| B 区源亏损 | 0.115683886 | 0.565683886 |
| 其他源区亏损 | 0.231208203 | 0.231208203 |
| 全日志 w 均值 / 最大值 | 0.008731 / 0.010945 | 0.008729 / 0.010939 |
| 留出 S | 0.00892443 | 0.00892246 |
| 留出 R | 0.01494237 | 0.01494267 |
| 留出分箱单侧亏损 | 0.999997589 | 0.999997590 |

两组均未通过全部四项验收。8192 条独立验证边仅含 2 条目标入边，所以吸收验收使用全日志扫描。小 S/R 没有对应守恒或到达：当前乘子下的完整 H 仍约为 996.73 / 996.71。

**机制诊断。** 第一，数据可行但密度尺度远未学到。100 万条边中有 308 条从圆外进入圆内，故

\[
M_T(w)=\mathbb E_p[w\mathbf1_{s\notin T,s'\in T}]
\le 0.000308\,\sup w.
\]

要吸收单位需求，必要条件为 sup w≥3246.75。这不是最短路或参考流特有的要求。当前 w 网络最后隐藏操作为 LayerNorm：若其 scale/bias 为 gamma/beta、输出头为 k/b，令 P 去掉向量均值，则在当前参数下

\[
\sup w_\theta\le\operatorname{softplus}
\left(b+k^\top\beta+\sqrt{128}\,\|P(k\odot\gamma)\|_2\right).
\]

两组上界分别为 **5.041114、5.041213**。因此，即使考虑任意输入，当前参数在该日志上最多吸收 **0.15527%** 的单位需求，完整经验亏损至少为 **99.84473%**；实际吸收更低，只有约 0.000303%。这是当前参数的数值证据，不是整个函数类的上界。实际 w 几乎为常数，ESS/N≈99.25%；末层标准化投影的中位数约为 -0.995（理论范围 [-1,1]），输出集中在当前网络下界附近。

第二，乘子更新确实执行，却主要学到了接近常数的上界输出。A/B 的非终点 u 均值约 996.710 / 996.690，标准差仅 .00482 / .00475，所有验证非终点均超过 .99rho；内部边平均 |u(s')−u(s)| 仅 .000178 / .000163。独立 w 坐标的梯度系数

\[
[1+v(s',g)-v(s,g)]_+ + u(s',g)-u(s,g)
\]

在 90.77% / 89.47% 的留出内部边上为正，主要给出缩小内部流的信号。w/u 的 Adam 计数均为 512，参数变化 L2 约 2.85 / 2.97，排除了漏更新；这里不能简单称作“乘子梯度完全消失”。

第三，理想经验目标没有把零流当作最优解：在非参数经验流问题中取 d=0、f=f_ref，R=0、源项和净出流项相消，H 分别等于 120.0292 / 104.3246；零流面对完整 [0,1000] 乘子盒的上确界为 1000。现有神经表示和有限步鞍点更新没有实现这个可行改进。

最后，actor 的留出加权负对数似然确有改善（A：.02946→.02019，B：.02945→.02019，同一末步 w 下比较父/新 actor），但近常数的 w 没有提供到达方向的动作重权，实际策略失败。**小流量本身不必导致归一化策略失败，整体缩放会抵消**；本轮同时观察到尺度不足、流形状近常数、乘子空间差异弱与执行失败，不能把策略失败唯一归因于绝对尺度。

结论限定于本 seed、512 步、现有网络和提取方式：日志支持源需求之后，当前实现仍不能有效学习到达流。后续首先需要解释并解决千量级密度需求与现有鞍点动力学之间的尺度/空间传播问题；本轮没有增加任何修补项来掩盖它。

复现从仓库根目录运行到新目录：

```sh
og_raw='/Users/z./.codex/worktrees/5670/quasimetric-rl-topology-improvements'
env PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  "$og_raw/experiments/ogbench_official_qrl/.venv/bin/python" \
  experiments/ogbench_superflow/fixed_goal/run_all.py \
  /private/tmp/qrl-fixed-goal-reproduction --raw "$og_raw"

env PYTHONDONTWRITEBYTECODE=1 \
  "$og_raw/experiments/ogbench_official_qrl/.venv/bin/python" \
  experiments/ogbench_superflow/fixed_goal/audit_delivery.py \
  /private/tmp/qrl-fixed-goal-reproduction
```

[实现与入口](/Users/z./Documents/博士/本科毕设/quasimetric-rl-mechanism-diagnostics/experiments/ogbench_superflow/fixed_goal/README.md)、[预检原始结果](/Users/z./Documents/博士/本科毕设/quasimetric-rl-mechanism-diagnostics/results/ogbench_superflow_fixed_goal_20261116/precheck.json)、[末步完整指标](/Users/z./Documents/博士/本科毕设/quasimetric-rl-mechanism-diagnostics/results/ogbench_superflow_fixed_goal_20261116/evaluation.json)、[汇总表](/Users/z./Documents/博士/本科毕设/quasimetric-rl-mechanism-diagnostics/results/ogbench_superflow_fixed_goal_20261116/summary.csv)、[独立交付核验](/Users/z./Documents/博士/本科毕设/quasimetric-rl-mechanism-diagnostics/results/ogbench_superflow_fixed_goal_20261116/delivery_audit.json)。独立核验只读已保存产物，重算参考流/净出流/尺度证据，并核对 76 条轨迹、12557 个环境步、原初态、冻结源与 checkpoint 哈希；没有再训练或执行环境。

过程记录：首次预检在写 JSON 时遇到 NumPy 布尔值序列化错误，训练尚未启动。仅修复 bool 类型转换后重跑，协议和源查询逐项一致；原错误记录保存在 `results/ogbench_superflow_fixed_goal_20261116_pretrain_io_error/`。未因结果修改选源、阈值或算法。`audit_delivery.py` 为训练结束后增加的只读交付核验脚本，单独记录哈希。
