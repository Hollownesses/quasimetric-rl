# 平方松弛错选的神经诊断套件

本套件检验针对 QRL 平方松弛路径偏好的改进是否纠正了实际错选。主流程是：**核验当前图的目标偏差 → 测量神经基线的复现与优化误差 → 配对评价纠错及新增错误 → 检查完整执行**。到达率、流亏损或训练损失不能单独替代这一证据链。

第一版已实现共享 MLP+IQE 的线性推远 QRL、较紧预算配置、当前局部互补/单侧净出流的神经鞍点方法，以及两类中大规模任务。它不是 OGBench 官方完整训练器，也不将短预算运行当作算法有效性结论。完整设计见 [设计文档](../NEURAL_MECHANISM_SUITE_DESIGN.md)。

## 环境与快速验证

从仓库根目录运行。独立依赖见 [requirements.txt](requirements.txt)，不需要根目录旧版 Gym、D4RL 或 MuJoCo 依赖。已使用 Python 3.9、PyTorch 2.8.0、torchqmet 0.1.0、NumPy 2.0.2、SciPy 1.13.1 验证。torchqmet 固定到实际验证的上游提交 `43687c5a1d7567fe84874c9993bf0f94318b25ff`，避免只靠复用的版本号定位源码。每个运行另保存实际版本和 torchqmet Python 源码哈希。

本工作区已有的可用解释器为相邻项目的 `../quasimetric-rl/.venv/bin/python`。这只是本机命令示例，套件代码没有历史工作树绝对路径依赖。新机器可建立自己的虚拟环境并安装上述依赖。

```sh
SUITE_PY=../quasimetric-rl/.venv/bin/python
$SUITE_PY -m pytest mechanism_suite/tests -q -p no:cacheprovider
$SUITE_PY -m mechanism_suite run \
  --config configs/mechanism_suite/smoke.json \
  --out results/mechanism_smoke_new
```

输出目录必须不存在，避免覆盖原结果。smoke 固定为 256 节点、三种查询条件、三种方法配置、单训练 seed，每组 128 步；共 9 个运行。它验证工程与统计判读，不要求训练达到机制参考的最优值。

开发与扩规模模板分别为 [development.json](../configs/mechanism_suite/development.json) 和 [scaling.json](../configs/mechanism_suite/scaling.json)。它们需要更长时间，属于待选定/冻结的实验配置，不会随测试自动运行。扩规模模板保持方法超参数固定，参考机制强度会随规模重新计算。

## 先验收神经基线，再比较新方法

128 步 smoke 不足以验证预算响应。采用 [baseline_qualification.json](../configs/mechanism_suite/baseline_qualification.json) 在同一张 256 节点图上从头训练两个预算；该配置保持图、共享 MLP+IQE、线性推远和平方风险目标不变。两预算只改 `risk_budget`，训练初始化与采样流成对相同。

已完成的 [基线修复报告](../results/neural_baseline_repair_20261119/report.md) 保留了定位实验与首次失败验收。最终 5 个种子、10 次训练全部通过，原始输出均满足风险预算，缩放系数全部为 1；新种子 2006/2007 未参与此前调参。该结果仅认证报告列出的同图设置。

```sh
$SUITE_PY -m mechanism_suite run \
  --config configs/mechanism_suite/baseline_qualification.json \
  --out results/baseline_qualification_new
$SUITE_PY -m mechanism_suite qualify-baseline --root results/baseline_qualification_new
```

该配置固定 15,000 次更新、batch 512、分层随机采样；前 5,000 步使用距离学习率 `3e-4`、乘子学习率 `3e-3`，随后同步余弦衰减到 `1e-6`、`1e-5`。仅衰减距离学习率而保持乘子学习率不变会导致末段时间尺度失配，首次验收已保留这一失败记录。分层采样保持每个训练期望不变，不向网络提供整图需求或 oracle 标签。默认 `iid` 与无衰减模式仍保留，用于复现旧运行。

`feasible_output=true` 在固定训练终点读取一次日志中的全部一步约束。如风险轻微超限，求统一正系数 `alpha<=1`，使 `E[(alpha*d-c)_+^2]` 落回**原预算**；不改变预算或选择 checkpoint。正缩放保留 quasimetric 性质；在本等首步成本图上也保留分支排序。`run.json`、checkpoint 和独立评价都记录原始风险、缩放系数、最终风险和额外边访问量。可行化耗时与训练耗时分开记录；恢复训练先回到原始网络输出，再按固定规则重新可行化。没有启用时不执行这一操作。

`qualify-baseline` 写出 `baseline_qualification.json/.md`，未通过时退出码为 1。默认要求每图至少 3 个初始化种子全部满足：宽预算与紧预算的原始/最终决策分差分别不高于 `-0.01` 和不低于 `0.01`、实测风险不超过各自预算、完整函数类目标相对差不超过 2%、缩放不低于 0.99、执行可到达，且两个方法除风险预算外配置相同。只有机制参考标签正确而网络尚未优化好的运行会被拒绝。该验收不宣称神经网络达到全局最优，也不认证其他规模或 OGBench。

本机的隔离进程验收脚本可用相同配置以两个 CPU 进程执行，并自动重载全部 checkpoint：

```sh
$SUITE_PY -m experiments.neural_baseline_repair.qualify \
  --config configs/mechanism_suite/baseline_qualification.json \
  --out results/baseline_qualification_parallel_new --workers 2
```

该脚本同时归档当时的 `source/mechanism_suite/*.py`。后续修改实现后，应在归档的 `source` 目录使用同一依赖环境运行评价命令，以匹配 checkpoint 的源码哈希；不修改旧 checkpoint 的版本记录来绕过检查。

## 新方法的优化器与预算

局部互补方法现已支持相同的 `lr_decay_start/end`、`lr_final_ratio` 和 `dual_lr_final_ratio`。距离与流网络一起按 primal 比例衰减，乘子网络按 dual 比例衰减；每次更新记录实际学习率。新方法不执行 QRL 的输出可行化，也没有硬平方风险预算。

可选 `saddle_optimizer="extraadam"`、`saddle_beta1=0.0` 使用两次梯度的预测—校正更新：两次 Adam 矩更新均保留，校正增量施加到本轮原参数。一个参数更新计为 `steps=1`、`gradient_evaluations=2`；两个梯度使用同一批数据，所以抽样计数只增加一次。独立 NumPy 鞍点检查和断点恢复测试覆盖了这些语义。

矩阵方法条目可提供 `training` 覆盖，例如 `{ "steps": 7500 }`，在 QRL 使用 15,000 次更新时使 ExtraAdam 同样使用 15,000 次联合梯度计算。该比较不等于相同 FLOPs：新方法还计算额外网络，报告必须同时保留更新次数、梯度次数、抽样与参数量。

新方法的本轮开发与配对比较协议见 [实验协议](../results/neural_local_optimization_20261119/PROTOCOL.md)，冻结运行配置见 [local_comparison.json](../configs/mechanism_suite/local_comparison.json)。优化配置需要用真实策略纠错和完整执行验证，不能只凭 H 降低选出“有效”方法；完整 S/R/D/P/H 一并保留。

已完成的 [对比报告](../results/neural_local_optimization_20261119/report.md) 显示：选定诊断配置在五个配对种子上均能完整执行，但纠错为 0/5，相对紧预算 QRL 新增错误为 5/5。四个开发优化配置全部保留。这是当前神经求解器与预算下的负结果，不能把该配置写成已验证有效的新方法。

## 单个任务、方法与独立评价

31/33 步和 63/65 步的双路线 `cheap` 图可以用保存的生成器配置单独创建。产物含训练日志、图结构和独立计算的评价参考。[31/33 图配置](../configs/mechanism_suite/tasks/two_route_31_33_cheap.json) · [63/65 图配置](../configs/mechanism_suite/tasks/two_route_63_65_cheap.json)

```sh
$SUITE_PY -m mechanism_suite prepare --out results/case_31_33_new \
  --task-config configs/mechanism_suite/tasks/two_route_31_33_cheap.json
```

```sh
$SUITE_PY -m mechanism_suite prepare --out results/case_256_new \
  --nodes 256 --family shared_suffix --arm cheap --task-seed 11
$SUITE_PY -m mechanism_suite train --task results/case_256_new \
  --out results/local_complementarity_new --method local_complementarity \
  --steps 2000 --batch-size 256 --seed 2001 --wall-seconds 300
$SUITE_PY -m mechanism_suite evaluate --run results/local_complementarity_new \
  --out results/local_complementarity_new/recheck.json
$SUITE_PY -m mechanism_suite report --root results/local_complementarity_new
```

`train --method-config path.json` 接收该方法的配置覆盖。例如 QRL 的 `{ "risk_budget": 0.0001 }`，或当前方法的 `{ "rho": 512.0, "flow_scale": 10.0 }`。允许调整不代表这些值已经被验证为更优。未识别的内置方法参数会报错。

`wall_seconds` 限制训练循环，在更新边界检查，初始化和独立评估另计。矩阵总时限会阻止启动剩余运行并缩短当前训练限额；任务准备和最终报告不属于硬实时截止。所有超时项保留，不能与完成完整步数的运行混算。

```sh
$SUITE_PY -m mechanism_suite resume --run results/local_complementarity_new \
  --wall-seconds 300
```

恢复保持数据、源码、方法、批次大小和采样流一致。显式 `--steps` 可以延长预算，但会留下预算变更记录；该结果不再是原固定预算结果。checkpoint 包含网络、优化器、采样 RNG、PyTorch RNG 和计数。加载使用完整 PyTorch checkpoint，仅加载可信的本地文件。

## 当前任务与机制参考

- `two_route`：两条长度不同、内部不能绕行的完整路线。
- `shared_suffix`：两条路线汇合后共享一个长后缀。
- `cheap / balanced / expensive`：固定图、真实成本、探针源质量和数据支持，只移动背景查询质量。
- 所有边成本为 1，默认真实路线差为 2 步；含一条回到源节点的日志边以保证原始图强连通，执行到目标即停止。
- 默认大小可用 128、256、512、2048；需要满足配置中的整数长度条件。每个状态都位于实际可达路线，不添加无关节点凑规模。
- 观测是随机旋转后的连续坐标，节点 ID 也会置换。共享 MLP 不接收节点 embedding、最短路、最优动作或参考流标签。

参考解利用该完整图的强制后缀结构，把线性推远的流对偶约化为一个严格凸的一维分流问题。每张图重新计算反序阈值、最优流膨胀、真实/参考动作分差及 FP64 原始—对偶一致性。规模扩展不会沿用六节点阈值。数值核验不是区间算术，也不是神经网络全局最优证书。

`risk_frequency_ratio` 只改变风险测度中便宜分支后缀的权重，并重新归一化；日志采样分布不变。风险估计使用重要性权重，密度比基准保持不变。这一协议隔离目标权重变化；它不能直接冒充行为数据收集分布整体变化的实验。

第一版有一个目标、一个明确的两动作主探针。它已经支持中大图与长路线，但状态数和路径长度尚未完全解耦；多目标、串联多分叉、连续动作、额外 actor 与 OGBench 接入属于后续生成器/方法扩展。线性推远有匹配的参考，当前不提供 softplus shaping 的参考认证。

## 信息和测度

每个任务保存：

```text
train/log.npz                 普通转移的加权记录、状态/动作特征、采样测度
evaluation/structure.json     只供评估使用的分支、探针与图结构说明
evaluation/references.json    原始/对偶参考、动作差与机制标签
evaluation/protocol.json      固定探针、时域、并列与纠正阈值
manifest.json                 版本、信息协议与每个文件的 SHA256
```

当前协议是有限日志、已知测度版本。每条确定性 `(s,a)` 转移存一条记录，用权重表达重复频率，不将它称为独立轨迹采集的数据集。`p_log` 是日志提议/密度比基准，`p_risk` 是风险目标测度，`mu` 是训练源—目标联合需求，`goal_mass` 是固定目标基准。主探针评估分布保持不变。

采样器将记录转换为局部状态、动作、后继、成本、目标和查询特征。算法 `update` 看不到完整 `mu`、参考值和节点 ID。精确采样器知道分布并不意味着算法接收这些分布的全量表。评价模块在训练后才导入，任务哈希核验失败则拒绝继续。

QRL 从 `c+d(next_s,g)` 提取策略；当前方法从 `p_log(e)*goal_mass(g)*w(e,g)` 在状态内归一化。整体流缩放不会改变该策略。零流不会自动回退到 oracle 或默认正确动作。

## 如何阅读结果

矩阵根目录生成：

- `report.md`：机制分层、基线复现、纠错、新增错误和逐运行结果。
- `summary.csv`：训练/计算计数、风险、动作与执行指标。
- `paired.json`：完整条件分母、未复现/未完成项及采样流配对核验。
- `decisions.png`：逐运行的次优分支概率，不伪装成多 seed 置信区间。
- `matrix.json`：包括尚未启动、超时和失败项的完整运行清单。

每个运行保存 `run.json`、`history.jsonl`、`checkpoint.pt` 和 `evaluation.json`。运行状态与评价状态独立；异常另保存完整 traceback。进程峰值内存是进程级高水位，顺序矩阵运行共享该记录，不解释为每个方法独立的峰值。

主要阈值在任务准备时固定：真实动作并列容差为 `1e-7`，次优动作概率不超过 `0.1` 才标记纠正。连续的次优概率和期望动作 regret 同时完整报告，不能仅用 argmax 正确替代随机策略的质量。

必须区分：

1. 参考的平方松弛目标是否反序。
2. 神经模型是否实际反序、预算是否可行、距参考目标还有多远。
3. 新方法是否纠正，以及是否新增错误。
4. 首决策修正是否成为完整可到达的路线收益。

“主参考”使用矩阵中原 QRL 的预算；“本方法参考”使用 QRL 对照自身的预算。紧预算理论上已不反序、网络仍错选，或者完整函数类目标差仍很大，都提示神经机制归因尚未完成。报告没有自动宣布“机制已修复”的总开关。

闭合非目标循环先用强连通分量识别，再求解瞬态系统。不可到达的无限时域成本不会被截断成本替代，零流导致的未定义执行也不会获得便宜的虚构成本。最短路对平行边取最小成本，执行评价保留每个动作。

当前方法的额外诊断包括完整 `S/R/D/P/H`、目标吸收、密度比分位数、乘子饱和、内部势差等。`P-H` 反映当前乘子检验与完整有限罚目标的差距。候选流与训练需求下的实际占用分别保存；superflow 可以大于实际占用，不要求两者相等。

## 接入以后提出的方法

在独立模块注册方法，CLI 用 `--plugin your_package.method` 导入；矩阵配置用 `plugins` 列表。插件可以继承内置 `Method`，也可以自己实现以下接口：

```python
from mechanism_suite.methods import register

@register("my_method")
class MyMethod:
    def __init__(self, spec, config, seed): ...
    def update(self, batch): ...                # 自行更新 steps，返回训练日志和梯度计算次数
    def export_policy(self, data, goal_index=0): ...  # 返回每条日志动作边的概率
    def capabilities(self): return []
    def state_dict(self): ...                  # 必须含 steps 与恢复所需状态
    def load_state_dict(self, state): ...
```

`spec` 只包含观测/动作维度、日志状态数和最大一步成本。`export_policy` 的 `data` 只含训练日志，支持枚举已记录的一步后继；不存在额外全局最短路访问许可。`update` 可以采用不同损失、优化器、交替更新或内层求解。辅助网络和所有梯度计算应计入返回日志。

可选 `resolved_config()`、`parameter_count()` 提供配置和资源信息；`distance()` 与 `capabilities=['distance']` 开启距离诊断。只有声明匹配 `reference_spec()` 的方法才计算特定目标参考差；只有声明匹配 `flow_diagnostic_spec()` 的方法才计算当前局部互补目标的内部指标。没有距离或流的插件仍能完成公共决策评价，测试中覆盖了这一接口。

新增方法应添加自己的更新语义测试；不要改公共真值、主探针、纠错阈值或分母逻辑以适配方法结果。

### 精确最大值插件所需的完整局部支持

插件可选实现 `bind_transition_support(support)`。`create_method` 在构造后、加载 checkpoint 前调用它，只提供全部已记录转移的 `s`、`next_s`、`cost` 特征数组；不提供节点 ID、完整 `mu`、路径、参考流或最优动作。没有该钩子的已有方法保持原来的初始化与批次更新。该接口允许精确最大值、逐约束优化等方法保留自己的训练语义，不能把“完整支持”暗换成随机批次。

可选 `data_access()` 返回累计数据使用计数，runner 将其写入 `run.json`；计数需随 checkpoint 恢复。配对 `transition_samples` 仍表示采样器实际读取的记录数，不代表每条都被方法损失使用。额外完整支持扫描、重复梯度使用、诊断前向和末点扫描应分别披露。公共配对报告会保留这些附加字段。

### 最大相对平方松弛与尺度校正

独立插件 `mechanism_suite.plugins.calibrated_max` 注册方法 `calibrated_max`，使用套件原有 MLP+IQE。其目标为 `-E_mu d + penalty * max_e relu(d(e)/c_e-1)^2`，默认 `penalty=5`。查询沿用原采样器，每次精确评估完整日志支持上的最大值；没有平方风险预算、额外乘子或排序标签。插件配置拒绝无效的 `risk_budget` 等 QRL 专用参数，避免误以为它们改变了新目标。

末点 `finalize` 计算 `alpha=max(1,max_e d(e)/c_e)`，`distance` 返回 `d/alpha`，然后通过现有贪心策略及公共执行评估。校正尺度、Adam 状态、步数、训练计数与距离快照均保存到 checkpoint；恢复训练使用原始距离参数。快照默认每 100 步前向记录一次，最短路、完整查询质量和解析最优值只在训练后的独立评估中使用。

`reference_spec` 的新目标类型 `objective="calibrated_max"` 与原 QRL 预算参照分开处理。结果 `diagnostics.calibrated_max` 包括真实查询平均成本 `C*`、解析最小损失 `-C*-C*²/(4*penalty)`、实际目标差、校正查询最大/加权误差，以及 `delta=alpha*E_mu[D-d/alpha]+penalty*(alpha-alpha*)²` 的误差分解。该参照属于完整准度量类，不假定 IQE 已经达到该最优值。公共距离风险仍计算，但不把新方法标成满足某个 QRL 训练预算。

冻结比较配置为 [calibrated_max_comparison.json](../configs/mechanism_suite/calibrated_max_comparison.json)。运行流程和开发选择协议见 [最大值方法协议](../experiments/suite_calibrated_max/PROTOCOL.md)。配置中的 `plugins` 由矩阵入口自动导入；单运行、恢复和独立评价需显式传入插件：

```sh
$SUITE_PY -m mechanism_suite run \
  --config configs/mechanism_suite/calibrated_max_comparison.json \
  --out results/calibrated_max_matrix_new
$SUITE_PY -m mechanism_suite evaluate \
  --plugin mechanism_suite.plugins.calibrated_max \
  --run results/calibrated_max_matrix_new/runs/two_route_n256_cheap_g0__calibrated_max_s2001 \
  --out results/calibrated_max_matrix_new/max_recheck.json
```

上面矩阵命令会从头训练所有方法。若复现本轮“复用已有 15 个对照，只新增最大值训练”的工作流，使用 `experiments.suite_calibrated_max.run` 的 `screen`、`freeze`、`compare` 三个入口。保留旧 checkpoint 的源码和任务哈希，独立复核时使用其原归档实现，不修改旧版本记录来绕过一致性检查。

## 代码布局

当前首版采用小型平铺模块，避免过早拆分大量目录：

- `tasks.py / references.py`：任务和独立机制参考。
- `data.py`：训练数据、测度、配对随机数和恢复。
- `models.py / methods.py`：共享神经模型、内置方法与插件注册。
- `evaluation.py / assessment.py`：通用策略评价和能力相关诊断。
- `runner.py / cli.py`：固定预算、原子 checkpoint、恢复与命令入口。
- `report.py`：含所有计划项的配对报告。
- `tests/`：机制参考、极端策略、归一化、梯度语义和恢复检查。

历史实验及结果没有改写。已有六节点仅被用作单元回归，没有开展新的六节点训练。
