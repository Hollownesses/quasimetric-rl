**六节点图：最大相对平方松弛的四组端到端神经训练**

2026-11-19。四组实际训练全部完成，共 40,000 次 Adam 更新，一个共同随机初态。固定末点结果：均值组复现查询分布改变引起的动作反序；最大值组两次均走成本 3 的路线，但两次距离精度均未达到预定的 0.025。因此，决策部分通过，完整验收未通过。没有延长训练、换种子或改用较好的中途模型。

**实验设置与评价。**

节点顺序为 `(s,a,u,b,v,g)`，二维观测为 `(0,0),(1,1),(2,1),(1,-1),(2,-1),(3,0)`。七条等权边为 `s→a,a→u,u→g,s→b,b→v,v→g,g→s`；仅 `v→g` 成本为 1.25，其余为 1。执行到首次抵达 g 停止，返回边仍参与风险计算。

共享编码器为 `2→128→128→64`，两个隐藏层使用 ReLU、输出层线性，共 25,152 个参数。距离为 $d(x,y)=[\max_j(f_j(x)-f_j(y))]_+$。四组复制同一 seed=0 的初始 state dict，全部网络层参与端到端更新。使用 CPU float32、单线程、Adam（lr=0.001，betas=(0.9,0.999)，eps=1e-8），每次全量使用七条边和五个查询，每组恰好 10,000 步，无学习率调度或参数平均。

按 `(s,a,u,b,v)` 排列，U 重权为 `(0.05,0.01,0.92,0.01,0.01)`，V 重权为 `(0.05,0.01,0.01,0.01,0.92)`。目标为

$$
L=-\mathbb E_\mu d+5\operatorname{Agg}_{e}\left[\frac{d(e)}{c_e}-1\right]_+^2,
\qquad \operatorname{Agg}\in\{\mathrm{mean},\mathrm{max}\}.
$$

训练入口不计算最短路、最优动作或解析最优值。四组完成后，独立评估入口才计算这些参考量，并回放保存的全部 0–10,000 步输出。所有模型按 $\alpha=\max\{1,\max_e d(e)/c_e\}$ 校正，使用 $c+\bar d(s',g)$ 贪心执行。距离误差为五个正质量查询上 $\max_x|\bar d(x,g)-D_c(x,g)|$；目标差距为 $\delta=L(\theta_{10000})-L^*$，四组分别对照自身目标的解析最小值。

**第 10,000 步的固定末点。**

| 聚合 / 查询 | $\alpha$ | 校正距离最大误差 | $Q_b-Q_a$ | 实际路线成本 | 目标差距 $\delta$ |
|---|---:|---:|---:|---:|---:|
| 均值 / U 重权 | 1.652061 | 0.938017 | −0.175203 | 3.25 | 0.000003190 |
| 均值 / V 重权 | 1.814180 | 1.275158 | +0.651557 | 3.00 | 0.000003473 |
| 最大值 / U 重权 | 1.101997 | 0.040050 | +0.216261 | 3.00 | 0.002751864 |
| 最大值 / V 重权 | 1.129920 | 0.068101 | +0.277185 | 3.00 | 0.005250467 |

第一组实际走 `s→b→v→g`，另外三组实际走 `s→a→u→g`。预定的三个判据分别为：均值组符号翻转，通过；最大值组两次选择成本 3 的路线，通过；最大值组两次距离误差均小于 0.025，未通过。

上述顺序下，解析 $L^*$ 分别为 −1.4450646875、−1.8293771875、−1.1882812500、−1.4439628125；实际 $L$ 分别为 −1.4450614975、−1.8293737142、−1.1855293855、−1.4387123454。均值组的解析动作差为 −0.175310418、+0.652343212；神经末点对其自身解析校正距离的最大偏差仅为 0.000468、0.001341。其对真实距离的大误差和反序出现在已经非常接近自身最优目标的状态，不能解释为单纯没有学好该目标。

两条首步边的成本都为 1，因此正的全局尺度校正不会改变动作差符号。本次最大值组避免反序的证据来自目标变化；校正的作用另外通过距离数值评价，不能把避免反序归功于缩放本身。

**最大值组为何未达到距离精度。**

此时 $C^*$ 分别为 1.125、1.3525，$\alpha^*=1+C^*/10$ 分别为 1.1125、1.13525。使用主分析的恒等式

$$
\delta=
\underbrace{\alpha\mathbb E_\mu[D_c-\bar d]}_{\text{几何项}}
+\underbrace{5(\alpha-\alpha^*)^2}_{\text{尺度项}}.
$$

| 最大值组 | 几何项 | 尺度项 | 几何项占比 |
|---|---:|---:|---:|
| U 重权 | 0.002200314 | 0.000551551 | 79.96% |
| V 重权 | 0.005108443 | 0.000142024 | 97.30% |

五个查询的末点低估量 $D_c-\bar d$ 为：

| 最大值组 | s | a | u | b | v |
|---|---:|---:|---:|---:|---:|
| U 重权 | 0.024744 | 0.006312 | 0.000000 | 0.040050 | 0.029584 |
| V 重权 | 0.068101 | 0.053844 | 0.031099 | 0.026658 | 0.000000 |

两个重权末端节点分别精确达到校正边上界，但较小质量查询仍低估。加权目标差距达到千分量级，并不意味着每个低质量查询都满足 0.025 的最大误差要求。这也说明误差不能只靠调整一个全局尺度消除。

末 1,000 次更新（第 9,001–10,000 步）呈现持续波动：

| 最大值组 | 距离最大误差范围 | 距离误差 <0.025 的比例 | 正确动作比例 | 最大违反边切换次数 |
|---|---:|---:|---:|---:|
| U 重权 | 0.004470–0.085098 | 36.4% | 100% | 227 / 999 |
| V 重权 | 0.002216–0.077028 | 32.5% | 100% | 243 / 999 |

同一窗口的动作差始终为正，分别位于 [0.185884,0.255427]、[0.232908,0.292002]。均值组的动作差则始终分别为负、正。中途存在更精确的最大值模型，但不用于替换末点或改变验收结论。

还有一个可核查的优化现象：最优最大值目标需要多个边约束同时活跃，其有效次梯度分布为 $q_e^*=c_eF_e^*/C^*$。U 重权组末段最大边的出现频率按七条边顺序为 `(0.044,0.054,0.872,0,0.009,0.021,0)`，与理论分布 `(0.044444,0.053333,0.871111,0,0.008889,0.022222,0)` 的 $L^1$ 差为 0.003333；V 重权组对应差为 0.005449。该窗口没有精确最大边平局，七条边各自使用的编码器最大维索引均未改变，但风险项的最大边持续切换。

这些日志与固定步长 Adam 在多个活跃约束交点附近振荡的解释一致；平均约束曝光接近理论分配，并没有保证单个末点同时贴合全部约束。这里是基于轨迹的诊断，不将它当作对非凸 Adam 动力学的收敛定理或唯一因果证明。

**解析最优值可由这个网络表示。**

这不是将表格最优值直接当作不可达的神经目标。取投影 $t=x+0.1y$，六个观测得到六个不同取值；五个 ReLU 折点加输出常数可以逐坐标插值任意六个指定编码向量，第二个隐藏层可作恒等传递。对任一目标准度量 $D$，选择前六维 $f_j(x)=D(x,j)$，其余维恒为零，则三角不等式及 $j=y$ 给出 $[\max_j(f_j(x)-f_j(y))]_+=D(x,y)$。因此四组解析最优场都在所用实数网络类中。

独立的事后插值构造核验了这点：四组全点对距离误差在 float64 下均小于 $10^{-14}$，转成 float32 后均小于 $10^{-5}$。这个使用解析解的构造只是表示能力证书，没有用于四组模型的初始化、训练、模型选择或执行。因此本次距离精度未通过不能归因于网络宽度不足；它反映了指定优化过程在固定预算末点留下的误差。

**产物与复现。**

共同初态、四个完整模型与 Adam 末点、全部逐步输出及配置已保存。核验确认共同初态哈希一致，各参数张量的优化器计数均为 10,000，三个线性层权重均确实改变，重载末点与轨迹末点逐位一致。四组全部轨迹的最大三角不等式数值违反为 $2.3842\times10^{-7}$；最大值误差分解残差小于 $5\times10^{-16}$。均值轨迹偶有约 $10^{-8}$ 的负目标差距，处于 float32 数值误差量级，未改写成超越解析最优值的结论。

- [固定协议](/Users/z./Documents/博士/本科毕设/quasimetric-rl-mechanism-diagnostics/results/neural_calibrated_max_20261119/PROTOCOL.md)、[训练入口](/Users/z./Documents/博士/本科毕设/quasimetric-rl-mechanism-diagnostics/experiments/neural_calibrated_max/train.py)、[独立评估](/Users/z./Documents/博士/本科毕设/quasimetric-rl-mechanism-diagnostics/experiments/neural_calibrated_max/evaluate.py)、[事后诊断](/Users/z./Documents/博士/本科毕设/quasimetric-rl-mechanism-diagnostics/experiments/neural_calibrated_max/diagnose.py)。
- [结果 CSV](/Users/z./Documents/博士/本科毕设/quasimetric-rl-mechanism-diagnostics/results/neural_calibrated_max_20261119/summary.csv)、[完整评估 JSON](/Users/z./Documents/博士/本科毕设/quasimetric-rl-mechanism-diagnostics/results/neural_calibrated_max_20261119/evaluation.json)、[表示能力与优化诊断](/Users/z./Documents/博士/本科毕设/quasimetric-rl-mechanism-diagnostics/results/neural_calibrated_max_20261119/diagnostics.json)。
- [训练曲线 PNG](/Users/z./Documents/博士/本科毕设/quasimetric-rl-mechanism-diagnostics/results/neural_calibrated_max_20261119/training.png)、[可导出 PDF](/Users/z./Documents/博士/本科毕设/quasimetric-rl-mechanism-diagnostics/results/neural_calibrated_max_20261119/training.pdf)。前四个面板每十步显示一点，最后两个面板显示末段每一步；原始记录未抽稀。对数图将不高于 $10^{-10}$ 的目标差距画在 $10^{-10}$，原始数值保留在 CSV/NPZ。

环境为 Python 3.9.25、PyTorch 2.8.0、NumPy 2.0.2、Matplotlib 3.9.4。以下从仓库根目录运行，输出目录必须尚不存在；不需要加载其他实验的 checkpoint 或参考标签。

```bash
env PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ../quasimetric-rl/.venv/bin/python experiments/neural_calibrated_max/train.py --output /private/tmp/neural-calibrated-max-reproduction
env PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/private/tmp/qrl-max-mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ../quasimetric-rl/.venv/bin/python experiments/neural_calibrated_max/evaluate.py --output /private/tmp/neural-calibrated-max-reproduction
env PYTHONDONTWRITEBYTECODE=1 ../quasimetric-rl/.venv/bin/python experiments/neural_calibrated_max/diagnose.py --output /private/tmp/neural-calibrated-max-reproduction
```

本轮结论限定于这个图、这组坐标、这个共同初态和四组固定预算运行：均值目标的解析反序迁移到了完整神经模型，最大值目标在这两种查询分布下保持了正确动作，但“理论精确恢复”尚未变成所指定 Adam 配置下通过精度验收的神经末点结果。
