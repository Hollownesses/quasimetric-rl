# AR-QRL

[实验约定](PROTOCOL.md) · [实验报告](../../results/ar_qrl_20261213/report.md) · [数值核验](../../results/ar_qrl_20261213/verified.json)

本目录独立接入仓库锁定的 OGBench QRL。只读旧方法、数据和对照记录。可用 `AR_QRL_OUT` 指定全新的结果目录。

## 优化目标

对正成本转移令 $y_e=h_\theta(s,s')/c_e$，$u_e=[a y_e-1]_+$，$q_0\propto p c^2$，$\rho^2=b/E_p[c^2]$。原版约束 $E_p[(a h-c)_+^2]\le b$ 即 $E_{q_0}u^2\le\rho^2$。OGBench 单位成本下 $b=\rho^2=0.05$。局部约束权重独立于推远查询和策略样本的分布。

固定 $q$ 和线性推远时，理想完备准度量问题的流量代价是 $C(F)+\rho\sqrt{\sum_e(c_e F_e)^2/q_e}$。固定 $F$，归一化的 $cF$ 最小化第二项。内层最优性条件给出 $q u/E_q[u]=cF/C(F)$。因此每一轮使用

$$
q'=(1-\eta)q+\eta q u/E_q[u],\qquad
\eta=\min(0.5,1/\mathrm{CV}_q(u)).
$$

当均值为零时跳过。这样相邻更新的卡方散度至多为 1。神经网络未必达到内层最优，实际更新只利用违反量作为近似信号。只有 [reference.py](reference.py) 的解析验证使用路径流，最短路也只用于图实验评估。不能把完整函数类的恢复结论套用于有限训练或离线未覆盖动作。

## 神经实现

- [graphs.py](graphs.py) 采用原归档网络和学习率，固定权重与自适应权重都按全部真实转移计算局部期望。每 100 步更新权重，小于 $10^{-6}q_0$ 的权重抬升到该值后归一化。长路径只读取对应的原查询批，额外初值 2004、2005 作为重复实验。
- [agent.py](agent.py) 继承官方 QRLAgent，保留网络、优化器、动作执行、actor 的目标采样与准度量推远。固定组和自适应组只在回放分布上有差别。继承的 log-lambda 参数保持初值，不参与优化。
- 每批求解 $R(a)=E[u^2]=b$，上界为 $(1+\sqrt{B b})/\max y$。二分 26 次后利用 $\partial_{\log a}R=2(R+\bar u)$ 注入解析梯度。距离全部接近零时用单位尺度，单独记录退化批。这里最优化的是沿半径到达边界后的形状，校准只对当前批次成立。
- PointMaze 将相同的 $a$ 用于 softplus 全局推远和潜在动力学距离，求导包含两个分支。官方 DDPG+BC 的 Q 除以绝对均值，保留其原实现。Powderworld 用校准后优势计算 AWR，权重上界 100 在取指数前处理，actor 不向价值网络反传。训练时每个批次的尺度会变，执行只读 actor。
- 局部约束前 50 步全用新日志样本，之后每批一半新样本、一半按权重分层重采样。每 50 步用当前网络重新计算 16 批大小的回放池，每轮替换四分之一，按日志行号保存权重。给回放分布混入至少 5% 的均匀质量，同时把有效样本量保持在池大小的 20% 以上。这是有限覆盖下的稳定化近似，理想的任意权重不再都能达到。行号只用于读取缓存。
- 末点用最后 16 个原始批次和回放池等量混合求标量，见 `Replay.endpoint_scale`。新方法的距离推理须用 `result.json` 的 `scale` 乘以原始网络输出，见 [evaluate.py](evaluate.py)。策略执行沿用官方 `agent.sample_actions`。
- [train.py](train.py) 每 250 步保存参数、Adam、网络随机状态、采样摘要和局部权重。重跑相同命令会重放抽样流并续训。3000 步与 10000 步有不同输出目录。长训练从完整 3000 步末点继续。
- [evaluate.py](evaluate.py) 重放官方采样，排除曾作为正样本的日志行。从剩余行抽取 PointMaze 16384 条、Powderworld 4096 条，测量平方风险。不同日志行仍可能共享轨迹或观测。只在诊断中用相同风险再校准并测量全局距离。策略比较使用固定末点的原始 actor。
- [sensitivity.py](sensitivity.py) 用冻结末点在留出行与回放池的混合上模拟 1024 个批次。固定当前模型和尺度，把普通平方预算调到相同风险，再比较局部牵引梯度。Adam 度量只采用冻结二阶矩，余弦不等于实际下一步的方向变化。
- [audit.py](audit.py) 核对权重校验和、批次流、留出行、评估案例、有效样本量和成败计数。其长训筛选依据见 [实验约定](PROTOCOL.md)。

## Powderworld 小批次的补充修正

[panel.py](panel.py) 提供一个可替换更新 `panel_step(agent, replay, raw, step, rng)`，返回更新后的 agent 和诊断。使用单独的 NumPy Generator，断点续训时同时保存该随机数生成器的状态。前 50 步按主实现预热。不改动已完成的 AR 训练。

在当前网络上对最近 16 批与回放池各取一半概率质量，前向求出整个池的标量根。令 $r_e=q_eu_e/\sum_jq_ju_j$，可写出

$$
\nabla a=-a\,\frac{E_r[\nabla h]}{E_r[h]}.
$$

分母用当前池精确计算。反传时只计算分子。活跃样本不超过批量时全部取出，否则按 $r$ 分层抽样。给定参数和池，分子估计无偏，减少了漏掉超限行的风险。代价是额外的前向推理。此处只对单位成本的 OGBench 实现。

补充测试从 Powderworld 的 3000 步 AR 状态各复制一次，重放末尾 16 个训练批，固定 1024 行池和原来的权重。只检查更新前尺度的池风险、梯度和数值稳定性。没有用这些更新后的模型执行主评估或决定是否延长训练。

## 复现

在仓库根目录执行。需要本机两个已有虚拟环境、相邻仓库的锁定 OGBench 与数据，以及 [原图和 1000 步对照归档](../../results/qrl_budget_transfer_20261213/report.md)。复现时另设输出目录以保留原记录。

```sh
export AR_QRL_OUT="$(mktemp -d /private/tmp/ar-qrl.XXXXXXXX)"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 JAX_PLATFORMS=cpu
T=../quasimetric-rl/.venv/bin/python
J=../quasimetric-rl-topology-improvements/experiments/ogbench_official_qrl/.venv/bin/python
pkg=experiments.ar_qrl

"$T" -B -u -m "$pkg.reference"
"$T" -B -u -m "$pkg.graphs" ar
"$T" -B -u -m "$pkg.graphs" fixed
"$T" -B -u -m "$pkg.replicas"
"$J" -B -u -m "$pkg.test"
for env in pointmaze powderworld
do
    "$J" -B -u -m "$pkg.train" "$env" qrl l4 ar fixed
    "$J" -B -u -m "$pkg.evaluate" --env "$env"
    "$J" -B -u -m "$pkg.sensitivity" "$env" ar
    "$J" -B -u -m "$pkg.sensitivity" "$env" fixed
done
"$J" -B -u -m "$pkg.panel"
"$J" -B -u -m "$pkg.audit"
"$J" -B -u -m "$pkg.report"
```

使用 `"$J" -B -u -m "$pkg.extend" pointmaze` 或把环境名换成 `powderworld` 可以重跑筛选。仅当完整核验通过且达到筛选条件时，才依次接续 AR、原版和固定权重校准组到累计一万步，每组完成后评估。状态记录在相应环境的 `extension.json`。
