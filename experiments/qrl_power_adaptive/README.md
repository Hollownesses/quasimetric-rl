# 幂次和边际价格的在线控制

[结果报告](../../results/qrl_power_adaptive_20261214/report.md) · [数学推导](../../results/qrl_power_adaptive_20261214/theory.md)

默认训练用 `Controller(local=True, coupled=True)`，两个参数均按窗口记录。单独实例化 `Controller()` 对应第一版消融。核心模块只依赖 NumPy。每步使用同一批样本在实际 Adam 更新前后的输出，控制器不需要反向图。输入是非负一维数组，`edge` 为单步预测距离，`query` 为重标记的状态到目标距离，`cost` 为正成本。主方法不要求全日志重新打分。

```python
from experiments.qrl_power_adaptive.controller import Controller
from experiments.lift32_graph_audit.train import power

ctl = Controller(local=True, coupled=True)
for batch in loader:
    cost = batch["cost"]
    edge, query = predictions(model, batch)
    loss = power(edge, cost, query, limit=ctl.k, p=ctl.p)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    with torch.no_grad():
        post, after = predictions(model, batch)
    ctl.observe(*(v.detach().cpu().numpy() for v in (edge, post, query, after, cost)))
```

上面是接入示例，`predictions`、`loader`、`optimizer` 由训练器提供。完整可运行的 PyTorch 实现为 [train.py](train.py)。[pointmaze.py](pointmaze.py) 使用现有 JAX 训练器，将 $m=p-1$ 和 $K$ 作为动态输入，保留 actor、潜在动力学、Adam 和 `lift32` 的首层变换。导出模型用于评估，恢复训练使用原始权重及控制器状态。日志窗口的 `p` 和 `K` 是本次调幂决策前的数值，已包含该窗口内的快速调价。`p_used`、`K_used` 是窗口内实际使用的均值，`next_p`、`next_K` 应用于下一次更新。

## 复现

从仓库根目录运行，依赖先前保存的图基线、PointMaze 模型和两个本地虚拟环境。图训练跳过已有末点，PointMaze 从同一目录的完整检查点继续。复现原始训练可在保留历史依赖的仓库独立副本中使用空的本实验输出目录。

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLCONFIGDIR=/private/tmp/qrl_projected_mpl
T=../quasimetric-rl/.venv/bin/python
J=../quasimetric-rl-topology-improvements/experiments/ogbench_official_qrl/.venv/bin/python
M=experiments.qrl_power_adaptive
"$T" -B -m "$M.checks"
for variant in main fast coupled damped
do
  "$T" -B -u -m "$M.train" u_heavy v_heavy rare uniform --run "$variant" --seeds 0 1 2 3 4
  "$T" -B -u -m "$M.train" long --run "$variant" --seeds 2001 2004 2005 2006 2007
done
for sampler in iid price rms fresh
do
  "$T" -B -u -m "$M.sampling" "$sampler"
done
"$T" -B -m "$M.evaluate"
"$J" -B -u -m "$M.pointmaze" --steps 1000
"$J" -B -u -m "$M.rollout" qrl cap32 lift32 adaptive compare
"$J" -B -m "$M.plot"
```

- `main` 每 100 步反馈一次，全局最坏曲率。`fast` 每步调价，使用局部曲率。`coupled` 额外采用保守尾项和半径约束。`damped` 在联动版上加入对数幂次的割线阻尼，只做图对照。
- [sampling.py](sampling.py) 从 60 万行离线数据中每次抽 256 条。`iid` 为普通随机，`price` 为每 100 步重算一次当前价格，`rms` 为每 100 步更新一次按 Adam 二阶矩衰减率累计的价格均方根，`fresh` 每步重算。重复记录只作等价计算压缩。后两组按压缩后的类别顺序抽样，和前两组使用相同随机数，但转移序列不相同。重要性权重在训练损失中不做自归一化。
- [evaluate.py](evaluate.py) 在训练后加载 120 个图模型，验证权重、配对初值、采样哈希和末点重算，独立调用无参数限制的最优解求解器。`windows.csv` 包含联动和阻尼两组按百步统计的记录。
- [rollout.py](rollout.py) 仅在评估阶段读取冻结模型和环境初态。每个模型复用前 50 回合，补齐 200 个初态，逐一配对。它不会修改此前的训练文件。
