# 六节点最大相对松弛：四组端到端神经训练

2026-11-19，运行前固定协议。仅运行以下四组，不调整超参数、不换种子、不选最佳 checkpoint。

节点顺序 `(s,a,u,b,v,g)`，观测依次为 `(0,0),(1,1),(2,1),(1,-1),(2,-1),(3,0)`。有向边 `s→a,a→u,u→g,s→b,b→v,v→g,g→s`，七条边等权；只有 `v→g` 成本 1.25，其余成本 1。执行到首次抵达 g 停止，返回边仍参与训练风险。

五个到 g 的查询，按 `(s,a,u,b,v)` 排列，两种权重为 `(.05,.01,.92,.01,.01)` 和 `(.05,.01,.01,.01,.92)`。四组是两种查询分布与 `mean` / `max` 相对平方松弛聚合的笛卡尔积。

共享编码器为 `Linear(2,128)→ReLU→Linear(128,128)→ReLU→Linear(128,64)`，所有层均训练，距离为 `relu(amax_j(f_j(x)-f_j(y)))`。四组复制同一 seed=0、PyTorch 默认初始化的完整 state dict。CPU float32，单线程，确定性算法；`amax` 在精确平局处平均分配梯度。没有距离表参数、标签蒸馏、预训练或辅助目标。

每次全量使用七条边和五个查询，最小化 `L=-sum(mu*d)+5*Agg(relu(d_edge/c-1)^2)`。Adam，lr=.001，betas=(.9,.999)，eps=1e-8，weight_decay=0，foreach=False；无调度、裁剪、平滑、早停，每组恰好 10,000 次更新。主结果是第 10,000 次更新后的原始参数；不做参数平均。

训练入口只导入 NumPy / PyTorch，不计算最短路或解析最优值。先完成全部四组训练，再由独立评估入口读取固定末点及轨迹。完整保存 0–10,000 步的距离矩阵、损失、七条边的最大维索引，以及每次梯度的逐参数张量范数。保留共同初态、四个模型和优化器末点、代码及配置哈希。

四组统一使用 `alpha=1+max(relu(d_edge/c-1))` 校正，按 `c+d(next,g)/alpha` 执行贪心策略。预定验收：均值组动作差符号分别为负、正；最大值组两次均选择成本 3 的路线，且五个正质量查询的校正距离最大绝对误差均小于 .025。均值组解析校正动作差为约 -.175310、+.652343；最大值组均为 +.25。理论量只用于评估。

逐组报告固定末点 alpha、对真实最短路的校正距离误差、动作差、实际首达路线成本、相对各自解析最优值的目标差距。另报告均值组对其自身偏差最优几何的误差。最大值组用 `delta=alpha*E_mu[D-d/alpha]+5*(alpha-alpha_star)^2` 分开几何与尺度误差。末 1,000 次更新的范围及通过率仅用于解释收敛情况，不能替换固定末点。单种子四组结果不外推至其他种子、图或连续环境。

复现（输出目录必须不存在）：

```bash
env PYTHONDONTWRITEBYTECODE=1 ../quasimetric-rl/.venv/bin/python experiments/neural_calibrated_max/train.py --output /private/tmp/neural-calibrated-max-reproduction
env PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/private/tmp/qrl-max-mpl ../quasimetric-rl/.venv/bin/python experiments/neural_calibrated_max/evaluate.py --output /private/tmp/neural-calibrated-max-reproduction
```
