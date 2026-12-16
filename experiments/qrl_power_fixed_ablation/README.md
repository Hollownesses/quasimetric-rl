# PointMaze 固定幂次和价格上限的四组消融

[结果与判断](results.md) · [百万步原始统计](verification/paired_1m.json) · [消融统计](verification/ablation.json) · [一致性核验](verification/integrity.json)

## 比较对象

使用 PointMaze Medium Navigate 离线数据、种子 13、每批 256 条转移，四组各更新 100,000 次。种子与上一次预条件试验一致。四组都优化阻尼幂次方法的目标。表中的 Adam 是只关闭预条件和方向保护的组。原始 QRL 只出现在另外的 100 万步历史比较中。

| 标识 | 梯度预条件 | 方向保护 |
|---|---|---|
| adam | 关 | 关 |
| pc | 开 | 关 |
| guard | 关 | 开 |
| both | 开 | 开 |

令 $e_i=d_\theta(s_i,s_i')$，$v_i=d_\theta(s_i,g_i)$。每一步读取 $m=p_t-1$ 和 $K=K_t$，取 $R=K^{1/m}$。保留距离损失

$$
L_d=\frac1B\sum_i\left[\frac{\min(e_i,R)^{m+1}}{m+1}
+K[e_i-R]_++100\operatorname{softplus}(5-v_i/100)\right].
$$

原动力学损失通过 critic 编码器反向传播。令 $g=\nabla_\theta(L_d+L_{\rm dyn})$，$D$ 是 Adam 含偏差校正和数值稳定项的对角缩放，$\hat m$ 是校正后的一阶矩。四组都以原梯度更新两阶矩。下面的修正只作用在 critic 的参数步上。

- 开启预条件时，令 $w_i=\min(e_i^{p_t-1},K_t)$，$r=\overline w/\sqrt{\overline{w^2}}$，$h=\tfrac1B\sum_i(w_i-\overline w)\nabla e_i$。取 $P=D-(1-r)(Dh)(Dh)^T/(h^TDh)$。价格权重停止求导，峰值归一化在投影中抵消。关闭时或 $h=0$ 时用 $P=D$。
- 方向保护关闭时，用 $d=P\hat m$。开启时，对 $g\ne0$ 取 $d=P\hat m+[0.1-g^TP\hat m/(g^TPg)]_+Pg$，对 $g=0$ 取 $d=0$。更新为 $\theta\leftarrow\theta-\eta d$。两个开关同时关闭时直接使用原 Optax 给出的更新。
- 保证只适用于当前批次和固定的 $p_t,K_t$，且是一阶性质。记录时另算了真实写入参数后的内积、距离损失变化，以及冻结动力学模块参数后，由 critic 单步位移引起的联合损失变化。

## 共同序列的来源

旧阻尼实验的常规日志每 100 步保存一行。窗口内可能发生多次上限翻倍。首次尝试用 `record.py` 重放早期窗口时，虽然原始权重和采样摘要匹配，3,000、5,000、10,000 步的模型与 Adam 状态均没有逐位复现。该尝试未生成供消融使用的序列。

随后用 `freeze.py` 在同卡按原生阻尼规则重新训练一个参考模型。其唯一用途是逐步记录目标参数。它与消融四组的预算分开计算。记录在四组训练前已经冻结，之后无控制器回写。参考模型和四组在 21 个进度点与旧种子 13 的累计批次摘要相同。独立 GPU 运行没有获得位级一致的模型，原因未查明。

- `schedule.f32` 逐行存储小端 float32 的 $(p_t-1,K_t)$。在 NumPy 中可用 `np.fromfile('schedule.f32',dtype='<f4').reshape(100000,2)` 读取，第一列加 1 即为实际幂次。
- [记录元数据](schedule.json) 包含序列哈希、上限变化位置和参考运行的审计摘要。复现实验请优先使用保存的序列。
- `train.py` 对每一步仅抽一次数据，将相同的批次和参数传给四组。同一份 JAX 编译函数接收动态开关，每组独立持有权重和 Adam 状态。每 100 步汇总诊断。第 3,000 步及每 5,000 步整体原子保存四组模型、随机状态和采样摘要。第 3,001 步用恢复状态重放，比较四组权重、矩、随机状态及数值诊断。
- `score.py` 以两个独立进程评估已保存的模型，使用旧版 `evaluate.py` 的原环境、零温度 actor 和固定的 250 个起点及目标。每个任务 50 回合，每回合上限 1,000 步。参考动作仅用于评测。评估不接触训练随机流。

## 服务器操作

本地目录用相对链接复用固定版本的 `bundle`。服务器的 `~/qrl_power_ablation_s13_100k/` 保存独立副本，使用已有环境 `~/qrl_power_gpu_20261215/.venv` 和原对照目录 `~/qrl_paired_256_extra_20261216/runs/damped/seed13`。启动器绑定 GPU 0 的 UUID 并检查现有任务。仅在新目录操作。

- `python3 -B paired.py` 读取既有的二十个百万步训练，逐个核对配置、采样、模型与逐回合评估。
- 准备新副本时，在子 shell 中运行 `(source ./env.sh cpu && CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu "$V/bin/python" -B verify.py > parity.log) && echo 0 > parity.exit`。正式运行前需要通过 CPU 矩阵和真实批次核验。本机和服务器已保留本次的冻结序列。
- 在已有冻结序列的服务器目录中，`bash launch.sh train` 开始或恢复共同训练。确认出现 `run/replay.json` 后用 `bash launch.sh score` 启动或继续评估。两者都会跳过已完成的任务。进度在 `run/train.log` 和 `run/score{0,1}.log` 中。中断时从最近完整保存点恢复。
- `python3 -B summarize.py` 仅在训练和评估正常退出后输出消融对照。详细模型在 `run/checkpoints/step_0100000/`，每组评估记录位于 `run/<标识>/evaluations/`。

## 解释限制

固定序列控制了四组的逐步数学目标，但它是在原 Adam 参考轨迹上产生的。结果只支持比较给定这条序列时的更新规则。它不能估计放开反馈后的总效果。单种子短实验也无法建立跨种子或百万步后期表现的排序。
