# PointMaze 最大值方法：一致的风险导数和完整恢复

正式运行目录：`results/ogbench_calibrated_max_v3_20261124`。正式终点为100,000次Adam更新；验证权重不用于正式训练。

## 11605 的故障与修复边界

v2先在256条候选边上计算JAX前向，取出一条边，再在另一种批量形状和包含反向传播的编译上下文中复算。数学表达式相同，不意味着float32的两个可执行程序逐位一致。断言在Adam更新返回之后执行，且没有外围异常处理，导致进程退出时没有保存状态，`progress.json`仍为running。

旧运行最后日志为7300，断言发生在7301—7400之间；最近完整模型仅为初始化。精确出错步、边和数值没有记录，不能事后重建。原始日志、进度、配置、运行时间和哈希保留在v2的`jax_failure_11605`。已有固定50k模型上可以复现两条JAX计算路径数值不同，但这不等于重放了11605的具体崩溃。

新实现不放宽旧断言来继续训练。`maximum_value_and_grad`是一个独立的JIT编译入口，未嵌入其他外层JIT；候选选择、距离、风险和导数来自同一次256边前向和反向。审计调用同一个入口。选中的风险导数与原查询、官方actor和共享动力学导数相加，然后执行一次原Adam更新：

\[
g=\nabla_\theta(L_{query}+L_{dynamics}+L_{actor})
  +5\nabla_\theta\max_{e\in C(\theta)}[d_\theta(e)-1]_+^2.
\]

有限最大值在当前最大边上的导数是一个合法次梯度；候选索引不反传。每步仍以当前参数在Metal上搜索全部百万条有效边。没有累积对偶、最短路标签或动作偏好监督。浮点求和/编译路径调整可能改变训练轨迹；不声称与v2逐位相同。

独立原JAX全量扫描在0、1、100、500及每1000步执行。现在同时检查：(a)同一次全量扫描中候选集合是否遗漏最大值；(b)实际canonical风险与全量扫描中候选最大值的数值差；(c)全局风险减实际canonical风险。三者都不得超过原门限`1e-4 + .01 * global_max_risk`，否则立即失败；没有将审计找到的边偷偷加入候选使检查通过。

共享动力学梯度保持官方实现，因此不能声称满足纯距离恢复定理。内层数值门控也不证明非凸网络已全局收敛。仍在固定查询样本上报告目标与校准距离变化，固定100k终点评价，不按中间成功率选择模型。

## 保存、异常和恢复

- 每500个已提交更新先写完整检查点，再进行该步的审计/评估。`phase=post_update`表示恢复后应先完成该步审计，而不是再执行一次Adam。
- 一个pickle包含模型、Adam全部状态及计数、JAX RNG、NumPy/Python/环境/动作空间/观测空间随机流、步数与阶段、实际访问计数、批次摘要、固定查询诊断状态、日志位置。
- 临时文件写完并fsync后原子替换；完整文件和校验清单落盘后才原子发布`latest_checkpoint.json`。临时文件不会被当作可恢复检查点。
- 计算结果与模型/Adam全有限才提交新状态。任何捕获的异常先写`FAILED`、`failure.json`和failed进度，再尝试保存一致的紧急状态。记录尝试步、已提交步、边号、两端坐标、256个候选距离、选中距离/风险、标量检查误差与容差、计算阶段和异常堆栈。
- 独立监督进程在子进程非零退出、信号退出或没有完成/有意停止标记的零退出时，立即写失败状态，随后才生成报告。SIGKILL不能在训练进程内部保存；监督进程会保留最近已落盘的完整状态并记录最后的在途计算。
- `--resume`明确恢复完整状态，检查源文件/配置/数据和checkpoint哈希。日志超过恢复点的部分归档，然后恢复日志位置，避免重复评价行。异常历史保留在`attempts`和`launches`。
- 检查点位于训练迭代或评估阶段边界，不承诺在单个MuJoCo rollout中途恢复；未完成的评估阶段从保存的随机状态重做。

## 实际验收

`verify.py`运行真实网络与完整数据，跨过500步定期保存，继续到502后让进程退出。另一进程从500步检查点恢复，在501步注入异常，验证失败先于紧急保存发布且坏更新未提交；再次恢复后到502，与原来连续执行的502步模型、Adam、JAX/NumPy/Python/环境随机状态及采样摘要逐位比较。再独立测试训练子进程SIGKILL及监督失败标记，恢复到503。实际失败重试的数据访问计入开销。

全部验证通过且测试源文件哈希等于正式源码后，才能冻结正式100k配置。

## 运行入口

从仓库根目录执行。`RAW` 指向提供固定版本官方 QRL 运行环境、PointMaze 训练与验证数据、seed 0 基线 `flags.json` 和 100k 检查点的目录。训练使用这一环境的 CPU JAX。Metal 子进程使用冻结配置 `torch_python` 指定的独立 PyTorch MPS 环境。

`run freeze` 读入 `results/ogbench_calibrated_max_v2_20261123` 中的冻结配置、固定配对起点、基线复用记录和诊断样本。启动时按冻结配置核对数据、基线权重与配对汇总的哈希。新运行的输出目录需要预先提供 `verification/verification.json`，其中的源码哈希须与当前代码一致。重新做保存恢复验收时，`verify.py` 读取该目录下的 `verification/numerics/numerics.json` 作为数值检查先决记录。这些生成文件和基线权重是本地输入。正式训练入口为 `ogbench_calibrated_max_v3.launch`，归档保留其全部本地源码依赖和冻结清单中的源文件。

```bash
RAW=/Users/z./.codex/worktrees/5670/quasimetric-rl-topology-improvements
PY="$RAW/experiments/ogbench_official_qrl/.venv/bin/python"
OUT=results/ogbench_calibrated_max_v3_reproduction

# 准备好本地输入后，在可访问 Apple GPU 的终端启动。
"$PY" -m experiments.ogbench_calibrated_max_v3.run freeze --raw "$RAW" --output "$OUT"
"$PY" -m experiments.ogbench_calibrated_max_v3.launch --raw "$RAW" --output "$OUT"
```

已有运行中断后，可在同一输出目录恢复。报告也可单独重新生成。

```bash
"$PY" -m experiments.ogbench_calibrated_max_v3.launch --raw "$RAW" --output "$OUT" --resume
"$PY" -m experiments.ogbench_calibrated_max_v3.report --output "$OUT"
```

原QRL100k模型与固定250例配对结果直接复用，任务、数据、seed0、512×3网络、batch1024、Adam3e-4、每10k五任务各50episode及100k终点保持不变。保存间隔改成500。额外全量搜索、候选前向/反向、全量审计和保存开销单独列出，不视为等计算资源对比。
