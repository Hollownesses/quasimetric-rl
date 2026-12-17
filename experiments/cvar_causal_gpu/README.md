# PointMaze 的两组受控实验

本目录与历史训练代码分开。实验使用 OGBench 的 pointmaze-medium-navigate-v0、原有 250 个固定案例、原始数据文件、IQE、Adam 和 DDPG+BC。历史模型和原实验目录只读。命令在计算服务器上运行，先把此目录中的 Python 和 shell 文件放在用户主目录下的新目录 cvar_causal_20261216。依赖其同级目录 qrl_batch_gpu_20261215 的 run.py、methods.py、base，以及 cvar_qrl_gpu_20261215 的 .venv 和历史检查点。

## 初始化和采样交叉

I 是全部网络的 CPU 初始化种子。S 控制 NumPy 的转移、目标、回放池抽样、分层重采样和创建网络后的 JAX 训练 key。I 不改变数据流。每组在同一张物理 GPU 1 上训练 50,000 步，B 为 256，样本池为 1024，保留前 50 步预热。每 5,000 步和对应历史 S 的日志核验批次摘要、池索引摘要、NumPy 状态、回放数据和 RNG。

首轮由各进程各自编译。由于同种子重跑出现不同数值轨迹，增加了有共同编译缓存的整组复核。复核的每个进程先用相同的 I1S1 做一次不计入正式训练的 51 步回放。比较第 1、50、51 步网络、Adam、随机状态和输入摘要。随后重新创建全部训练状态，从头跑指定组合。两轮数据单独报告。复核没有增加独立种子的数量。

## 同起点分叉

源模型为同级 qrl_batch_gpu_20261215/runs/cvar1024/seed1/snapshots/step_0100000 的联合训练模型，模型和优化器树摘要为 12aa51b4cb077a6b97626a0f190bcd39381318b49e650c3d4ae42868929bdd7a。使用原程序读取文件并核查摘要、Adam 计数、参数、JAX key、NumPy 以及回放池状态。每组从 100,001 步训练到 200,000 步，不重复预热。

| 组 | 每步的干预 |
|---|---|
| A | 直接复用先前的 CVaR 训练入口与更新 |
| B | 用 10 万步冻结网络在当步新池上计算排序和尾部权重。当前网络求尺度、违反量及其导数 |
| C | 原有 FixedPool 在相同池上设均匀权重，每步重新校准尺度 |
| D | 从相同联合更新提案中只接受 actor 的参数和一二阶矩。推进 Adam 共享计数、JAX key 和采样流。其余参数和一二阶矩逐检查点验证未变 |

D 的初次核验采用单独编译的 actor 更新，首步数值有差别，已中止并隔离到 pilot_actor_kernel。正式版由 forks.py 调用共同的更新内核，并核对首步 actor 摘要。该目录不会被 collect.py 读取。A、B、C 使用 fork_controls.py 的逻辑，forks.py 对三组直接转发。

原始 CVaR 把当步 1024 条转移按未校准距离排序，对尾部 25% 的平方违反量取均值，阈值并列时分摊。设冻结分布为 q0，当前距离为 y。B 仍按 q0 加权求解平方风险为 0.05 的标量 a，其反传系数正比于 q0 乘以 max(ay−1,0)。B 的当前尾部风险用相同尺度重新排序计算，不能再校准一次。C 的训练约束为普通均方风险 0.05。D 的尺度仅用于诊断。

## 运行与复核

启动器检查物理卡 1 的 UUID，拒绝与其他目录中的 GPU 作业重叠。新任务使用自己独立的 tmux socket，关闭 SSH 后仍能执行。原始数据和检查点不写入。以下命令用于在相同目录结构下复现。先运行四组交叉，再运行分叉和检查点评估。A 的首步审计文件生成后才启动 D。若是新 tmux 服务，可在启动 A 前通过环境设置同一 JAX 缓存。

```bash
bash launch.sh start I0S0 I0S1 I1S0 I1S1
tmux -L cvar_causal_20261216 set-environment -g JAX_COMPILATION_CACHE_DIR "$PWD/.cache/common_xla"
tmux -L cvar_causal_20261216 set-environment -g JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS 0.25
bash launch.sh start A
until test -f runs/A/audit/first_0100001.json; do sleep 2; done
bash launch.sh start B C D
bash probes.sh I0S0 I0S1 I1S0 I1S1 A B C D
bash shared.sh start I0S0 I0S1 I1S0 I1S1
```

同一版本的训练可从最近一个完整的 5,000 步检查点续训，单组重启时仅写对应任务名。启动时使用的原始模型、数据和代码摘要需要匹配。终点评估由 measure.py 使用相同的 GPU、同一批 250 个初态和原评估代码逐例运行，不额外训练 actor。trajectory.py 在 CPU 对交叉实验的 1、3、5 万步做全量复测，对四分叉每隔 5,000 步评估 50 个 Task 3 案例。逻辑上两种评估独立，训练不使用其结果。共同 4,096 行来自训练数据，只作同输入诊断。额外 CPU 任务限制在线程和指定 CPU 核上，核编号按本服务器配置。

以下命令复核原始 20 万步模型沿原始 10 万步模型方向的一维目标变化。第一个版本沿用一个连续抽样流，存在回放复用。第二个版本对每个样本池使用独立初始化的采样流，作为主要方向诊断。目标包含按当步尾部校准的 softplus 推远项和动力学误差，未加入 actor 项。每个插值点均重新校准当步尺度。起点导数用 JAX 的方向导数和标量根的隐式导数计算，另列双向差分。

```bash
export CUDA_ROOT="$HOME/cvar_qrl_gpu_20261215/.venv/lib/python3.11/site-packages/nvidia/cuda_nvcc"
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for opt in '' --independent; do
  nice -n 10 taskset -c 88-91 "$HOME/cvar_qrl_gpu_20261215/.venv/bin/python" -B -u landscape.py $opt
done
python3 -B collect.py
```

汇总前等待全部 start.exit 和 cpu.exit 返回成功。collect.py 复核 A 的 20 个检查点和终点历史逐例结果、B 的冻结选择器、D 的冻结状态、组间配对和交叉复核的一致性。仅把 export 下的轻量表格和汇总数据复制到本地。用 Python、Pillow 和中文字体执行 `python3 figures.py <本地汇总目录>` 重绘图形。所有大模型保留在服务器。

## 输出

- results.json 保存运行身份、每个检查点的配对摘要、成功案例编号、两次方向诊断和终点结果。
- fork.csv 保存各分支的 CPU 成功数、保留数、左右方向和风险。计算当前尾部风险沿用对应模型训练时的尺度，D 的尺度仅供测量。
- metrics.csv 保存训练窗口指标。B 的 current_tail_risk 为各更新在各自当步池上的均值，和 fork.csv 单检查点读数不同。
- cross.csv 区分种子组合、编译方式、步数和 CPU、GPU 评估来源。
- paired.csv 为四个分支各 250 个起点的前后逐例配对结果。
