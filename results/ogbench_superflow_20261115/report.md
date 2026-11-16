**OGBench 神经 superflow 小预算验证：排序不再翻转，但执行失败，未完成算法修复**

2026-11-15。依据 `QRL_LOCAL_COMPLEMENTARITY.md`（`d67259c`）和表格 `superflow.py`，实现了 IQE + 非负流密度比 + 有界乘子的神经原型。四组从同一 100k checkpoint 开始，各运行 512 步、batch 256，使用相同 seed 2001 和历史离线采样流，固定第 100512 步。未调参、续训或选择中间 checkpoint。

**两个主要问题的答案。** 原 QRL 的固定动作排序仍随 A/B 查询重权翻转；新方案两组的排序均偏向 B，没有翻转。但新 actor 在本次全部 44 个评估初态上均未到达目标，实际执行明显恶化。因此这轮是神经可行性验证的负结果，不能把排序稳定当成成功修复。

固定分差定义为 m=Q_B−Q_A，Q_i=1+d(s'_i,g)，真实后继沿用既有固定动作探针。m<0 表示 B 的估计成本更低。动作、物理初态、目标及 A/B 的 9 个背景查询均未重新选择。

| 模型 | 固定动作分差 m | 固定起点的实际路线与到达 | 19 个查询起点成功 | 25 个官方任务初态成功 |
|---|---:|---|---:|---:|
| 100k 父模型（只评估） | −1.07721 | B，81 步 | 19/19 | 20/25 |
| 原 QRL，A 重 | **−1.41293** | B，79 步 | **19/19** | **20/25** |
| 原 QRL，B 重 | **+1.74640** | A，80 步 | **19/19** | **25/25** |
| 新方案，A 重 | −0.94497 | 进入 B，256 步未到达 | **0/19** | **0/25** |
| 新方案，B 重 | −0.93941 | 进入 B，256 步未到达 | **0/19** | **0/25** |

QRL 的换权分差变化为 −3.15933，新方案为 −0.00556。用同一验证查询距离尺度归一化后，QRL 两组为 −0.02281、+0.02814，新组为 −0.01675、−0.01664。新组没有通过把分差数值压到零而形成“平局”；但相同排序没有带来可用策略。

| 模型 | 查询组平均到达/截断步数（上限 256） | 官方初态成功时平均到达步数 | 官方初态平均到达/截断步数（上限 1000） |
|---|---:|---:|---:|
| 父模型 | 66.21 | 119.00 | 295.20 |
| QRL A 重 | 62.74 | 118.05 | 294.44 |
| QRL B 重 | 69.26 | 110.76 | 110.76 |
| 新方案 A 重 | 256.00 | 无成功样本 | 1000.00 |
| 新方案 B 重 | 256.00 | 无成功样本 | 1000.00 |

失败按各自时域截断计入均值，256/1000 **不是成功到达时间**。官方任务只评估 5 个任务各 5 个冻结 reset，是小预算配对样本，不是完整官方 250 episode 评测。固定探针的两条格心参考轨迹 116/115 步不是最短路标签；actor 可以绕角走不同连续轨迹，实际 79/80 步不与参考记录矛盾。

![固定起点的真实执行轨迹](/Users/z./Documents/博士/本科毕设/quasimetric-rl-mechanism-diagnostics/results/ogbench_superflow_20261115/probe_paths.png)

**联合目标确实训练了哪些量。** w 仅输入 (s,a,g)，用 softplus 保证非负；u(s,g) 用 rho·sigmoid 限制在 [0,1000]。两者均为两层 128 单元网络，另保留原 IQE 和 actor。训练目标为

$$
\min_{d,w}\max_{u}\quad
\mathbb E_\nu\!\left[w[1+v(s',g)-v(s,g)]_+\right]
+R(d)+\mathbb E_\mu u(s_0,g)
+\mathbb E_\nu[w(u(s',g)-u(s,g))].
$$

ν 使用原日志边分布和 μ 的目标边际：一半原随机目标，一半固定目标。μ 仍是原 50% 随机查询、5% 固定探针、45% 对应背景池。原转移分别搭配两类目标，未增加离线边读取。新 actor 使用 −Eν[stop_gradient(w) log π(a|s,g)]，没有额外动作标签、规划器或权重修补。

为遵循环境的成功区域，半径 1 圆内 w=u=0，Bellman 项使用 v(s,g)=1{圆外}d(s,g)。原 IQE 本身及 R=E[relu(d(s,s')−1)²] 保留。这是到达区域适配；点目标表格定理的零损失结论不能直接用于这一连续近似和额外 actor。

原 QRL 对照使用官方全网络损失及原 Adam，只重权推远查询；其 actor 仍使用官方 future goals/DDPG+BC，latent dynamics 也更新。新 actor 按 ν 的流权重拟合，latent dynamics 不参与新目标。这是完整算法和提取方式的配对比较，不能单独归因于一个 critic 项。它与历史冻结 actor/dynamics 的 critic-only 查询实验有区别。

**留出诊断：没有学到覆盖查询需求的候选流。** 以下全部来自事先冻结的 8192 条验证文件转移/查询，不参与更新。

| 诊断量 | 新方案 A 重 | 新方案 B 重 |
|---|---:|---:|
| S | 1.25416 | 1.25704 |
| R | 0.0106837 | 0.0106869 |
| 有限分箱单侧亏损检验 | **1.00881** | **1.00891** |
| 查询注入质量 | 0.989014 | 0.989014 |
| 流入成功区域的质量 | **0.005504** | **0.005511** |
| 总有符号亏损 | **0.983509** | **0.983502** |
| 总流量估计 Eν[w] | 1.26052 | 1.26343 |
| 固定目标条件下 E[w] | 0.142933 | 0.145165 |
| w 中位数 / 最大值 | 0.00941 / 7.49161 | 0.00965 / 7.49214 |
| 当前乘子的归一化正亏损检验 | 0.980230 | 0.980282 |
| 当前 H | 981.495 | 981.550 |

分箱检验是固定 4 单位 (s,g) 分区上的经验值，不能冒充完整连续 D(f)，正部也有抽样偏差。但本例还存在与细分网格无关的整体质量缺口：对所有非终点求和后，内部流抵消，只剩查询注入减去目标吸收流，约为 **0.9835**。其恒等式已逐项核验。当前乘子自己也给出约 0.9802 的归一化正检验，故不能将失败简单解释为“乘子完全没有识别亏损”。

原 QRL 的留出 R 分别为 0.107985、0.115928，均超过名义 eps=.05；这是原乘子 Adam 在固定短续训下的实测结果，没有事后调节。新方案的 R 较低，但 S、净出流及执行结果不支持成功。各组的留出 R 也不是全训练集的一致逐边约束证书。

**事后的一阶机制诊断。** 只读取末步参数和同一留出样本，未追加训练。两组非终点 u 的均值约为 996.664、996.723，标准差只有 0.00972、0.00996。内部转移两端的 |u(s',g)−u(s,g)| 均值约为 **2.19e−4、2.08e−4**，乘子在空间上几乎成为接近上界的常数。

对一条非终点内部边，当前流梯度的系数为

$$
\frac{\partial H}{\partial w(e,g)}\big/\nu(e,g)
=[A_d^g(e)]_+ +u(s',g)-u(s,g).
$$

其留出均值约 **1.0167、1.0165**，约 **92%** 的内部样本为正。当前逐边方向因而主要倾向减少流量，乘子势差没有提供足够的内部输运信号；进入目标的边则可获得明显不同的乘子差。这是末步可观测的一阶障碍，尚不是对全部训练因果的唯一解释。

这一现象也有目标层面的解释。令 r_s=μ_s−(Bf)_s。在完整盒最大化中，r_s>0 时最优 u_s=rho。若一条内部边的两端都处于亏损区，则 u(s')−u(s)=0，单侧 L1 亏损对该边的当前一阶输运奖励为零，只剩非负局部余量。**全局零损失解正确，不自动保证远离可行集时能快速学出长程流。** 本轮近常数乘子与这个困难相符；不能仅凭这一轮断定网络、Adam、乘子参数化或预算中的哪一项单独负责。

actor 也确实更新了：在相同冻结 w 下，其留出归一化加权负对数似然从父模型的约 3.335 降到 2.329/2.330，但实际成功率降为零。固定动作的 w_A、w_B 都只有约 .004，差异很小。拟合了当前流加权动作分布，并不等于拟合了可到达的策略。这轮没有直接测出连续 π_w 与 actor 的提取误差，不能把全部失败单独归因于 actor；净出流条件本身已明显未满足。

**复现与核验。** 四组每组读取 131072 条相同离线转移，附带同一批原 value/actor 查询；每步复用 10 个固定源查询。历史采样流 SHA256 完全匹配。预检的距离/流/乘子鞍点梯度误差均为零；成功区域吸收和 actor 权重梯度隔离通过。四份末步 checkpoint 及新增网络/优化器状态均保存并重载核验；输入和冻结源码未变。父模型只评估，没有额外训练。

主流程约 883.72 秒（训练段含保存约 709.27 秒），低于预定 1800 秒。另有只读事后诊断，独立记录耗时和脚本哈希。未进行超参数重试、多 seed 或在线训练。

```sh
og_raw='/Users/z./.codex/worktrees/5670/quasimetric-rl-topology-improvements'
env PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  "$og_raw/experiments/ogbench_official_qrl/.venv/bin/python" \
  experiments/ogbench_superflow/run_all.py /private/tmp/qrl-neural-superflow-reproduction --raw "$og_raw"
env PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  "$og_raw/experiments/ogbench_official_qrl/.venv/bin/python" \
  experiments/ogbench_superflow/diagnose.py /private/tmp/qrl-neural-superflow-reproduction --raw "$og_raw"
```

[神经核心实现](/Users/z./Documents/博士/本科毕设/quasimetric-rl-mechanism-diagnostics/experiments/ogbench_superflow/superflow.py) · [实现与复现说明](/Users/z./Documents/博士/本科毕设/quasimetric-rl-mechanism-diagnostics/experiments/ogbench_superflow/README.md) · [冻结协议](/Users/z./Documents/博士/本科毕设/quasimetric-rl-mechanism-diagnostics/results/ogbench_superflow_20261115/PROTOCOL.md) · [结果汇总 CSV](/Users/z./Documents/博士/本科毕设/quasimetric-rl-mechanism-diagnostics/results/ogbench_superflow_20261115/summary.csv) · [完整评估](/Users/z./Documents/博士/本科毕设/quasimetric-rl-mechanism-diagnostics/results/ogbench_superflow_20261115/evaluation.json) · [逐案例配对](/Users/z./Documents/博士/本科毕设/quasimetric-rl-mechanism-diagnostics/results/ogbench_superflow_20261115/paired_execution.csv) · [事后机制诊断](/Users/z./Documents/博士/本科毕设/quasimetric-rl-mechanism-diagnostics/results/ogbench_superflow_20261115/posthoc_diagnostics.json)。
