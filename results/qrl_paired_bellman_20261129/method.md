# 成对 Bellman 校正 · 冻结目标与同一岔路口的后继距离差

这个方案保留有向准度量网络 $d_\theta(s,g)$，用拟合值迭代替换 QRL 的推远与平方松弛目标。每轮先冻结旧网络，用即时成本和该网络的后继距离构造一步 Bellman 目标。新网络既拟合单个状态到目标的成本，也拟合同一岔路口两个动作后继到该目标的成本差。后者直接进入动作排序。

## 1. 问题设定与训练数据

设 $G=(V,E)$ 是有限、确定性、强连通的有向图。在状态 $s$ 采取动作 $a\in\mathcal A(s)$ 后转移到 $T(s,a)$，单步成本 $c(s,a)\ge c_{\min}>0$。任务在首次到达指定目标 $g$ 时终止。$D_c(s,g)$ 表示最小到达成本，$D_c(g,g)=0$。$d_\theta$ 非负、零对角、满足三角不等式，允许方向不对称。理论中也可逐目标只考虑一个对候选后继封闭、且每个状态都能到达 $g$ 的有限子图。

给定一次决策 $(s,g)$，令 $u=T(s,a)$、$v=T(s,b)$。真实动作成本与距离网络给出的评分为

$$
Q^*(s,a,g)=c(s,a)+D_c(u,g),\qquad
\widehat Q(s,a,g)=c(s,a)+d_\theta(u,g).
\tag{1}
$$

成本越小越好。约定 $\Delta_{ba}=Q^*(s,b,g)-Q^*(s,a,g)$，预测差 $\widehat\Delta_{ba}$ 同方向定义。正值表示 $a$ 更优。首步成本从两种动作差的误差中抵消，即使 $c(s,a)\ne c(s,b)$，仍有

$$
\widehat\Delta_{ba}-\Delta_{ba}
=\big[d_\theta(v,g)-D_c(v,g)\big]-\big[d_\theta(u,g)-D_c(u,g)\big].
$$

训练采用两组权重，各自归一化。$\nu_{xg}$ 决定基本距离项如何采样非终点状态与目标。$\omega_{uvg}$ 决定哪些后继成对参与比较。构造 $\omega$ 时从训练转移中选取同一源状态的两条不同动作边，取其不同后继 $u,v$ 和共同目标 $g$。交换 $u,v$ 不改变差分损失。若整张训练图都没有这种后继对，训练只保留基本项。已知的便宜路线、最短路长度和评估反序标签均留作独立核验。

## 2. 一轮冻结目标的训练算法

定义无折扣的最小成本 Bellman 算子

$$
(\mathcal T d)(x,g)=
\begin{cases}
0, & x=g,\\
\displaystyle\min_{a\in\mathcal A(x)}
\{c(x,a)+d(T(x,a),g)\}, & x\ne g .
\end{cases}
\tag{2}
$$

第 $k$ 轮冻结旧网络 $d_k$，计算一步目标 $y_k(x,g)=(\mathcal T d_k)(x,g)$。对一组岔路口后继 $(u,v,g)$，要在 **$u$ 和 $v$ 各自的出边**上计算 $y_k(u,g)$、$y_k(v,g)$。两条父状态出边用来确定比较谁，两侧后继自己的出边用来估计还需走多远。若一侧直接到达 $g$，该侧目标为零。

令 $\varepsilon_k(x,g;\theta)=d_\theta(x,g)-\operatorname{sg}(y_k(x,g))$，其中 $\operatorname{sg}$ 表示目标端停止梯度。取差分权重 $\zeta\ge0$，最小化

$$
\boxed{
\mathcal F_k(\theta)=
\mathbb E_\nu\!\left[\varepsilon_k(x,g;\theta)^2\right]
+\zeta\,\mathbb E_\omega\!\left[
  \big(\varepsilon_k(u,g;\theta)-\varepsilon_k(v,g;\theta)\big)^2
\right].}
\tag{3}
$$

第二项把 $d_\theta(u,g)-d_\theta(v,g)$ 拟合到 $y_k(u,g)-y_k(v,g)$。若该目标差不准，校正也会受影响。基本项同时锚定各查询距离的绝对水平。实现时可直接采用以下循环。

1. 初始化在线网络，将参数复制到目标网络。比较不同损失时复用相同初态，若使用已有检查点则记录来源。
2. 按 $\nu$ 取状态与目标，按 $\omega$ 取同一岔路口的后继对。在同一份冻结参数下计算本轮需要的全部 $y_k$。
3. 在预设的内层更新步数内，用式（3）更新在线网络。值项对在线的 $d_\theta(x,g)$ 求导，差分项对在线的 $d_\theta(u,g)$ 和 $d_\theta(v,g)$ 同时求导。目标端的两个值保持冻结。
4. 将更新后的在线参数复制到目标网络，开始下一轮。记录 $\zeta$、两种采样权重、目标刷新间隔和总参数更新次数，以便重现价值沿路径传播的过程。
5. 决策时使用在线网络的原始距离，按式（1）选取评分最低的动作。首步成本与后继距离使用同一单位。

在在线网络可微处，简写 $\varepsilon_x=\varepsilon_k(x,g;\theta)$、$d_x=d_\theta(x,g)$，则

$$
\nabla_\theta\mathcal F_k
=2\mathbb E_\nu[\varepsilon_x\nabla_\theta d_x]
+2\zeta\,\mathbb E_\omega[(\varepsilon_u-\varepsilon_v)
(\nabla_\theta d_u-\nabla_\theta d_v)].
$$

冻结目标能避免一种具体的梯度抵消。设 $s$ 有成本为 1 的自环，以及成本为 100 的直接到达动作。当 $d(s,g)<99$ 时，用同一参数对 $d(s,g)-(\mathcal T d)(s,g)$ 的两端求导，残差恒为 $-1$，梯度为零。冻结旧值后，回归目标为 $1+d_k(s,g)$，当前估计会收到向上调整的信号。这是拟合值迭代的更新方式。[Tedrake，动态规划与拟合值迭代](https://underactuated.csail.mit.edu/dp.html)

## 3. 当前模型的残差与精确恢复

评估一个固定的 $d$ 时，用它自己重新扫描各状态的完整动作集，定义

$$
r_d(x,g)=d(x,g)-(\mathcal T d)(x,g),\qquad
\eta(d)=\sum_g\sum_{x\ne g}\nu_{xg}r_d(x,g)^2
+\zeta\sum_{u,v,g}\omega_{uvg}\big[r_d(u,g)-r_d(v,g)\big]^2 .
\tag{4}
$$

第一项对所有目标及其非终点状态求和，且 $r_d(g,g)=0$。$\mathcal F_k$ 衡量新网络拟合**旧目标**的程度，$\eta$ 衡量**当前网络**是否自洽。一次内层训练即使把 $\mathcal F_k$ 降到零，刷新目标后仍可能产生残差。下文的误差保证使用完整图上的 $\eta$。

**定理 1（精确恢复）。** 对所讨论的每个目标 $g$，设所有非终点状态均有 $\nu_{xg}>0$。在能表示 $D_c$ 的函数类中，$\min_d\eta(d)=0$。每个达到零的 $d$ 都在这些目标上满足 $d(x,g)=D_c(x,g)$，由式（1）恢复最优动作及真实平局。

**证明。** $D_c=\mathcal T D_c$，故两项都为零。反之，$\eta=0$ 蕴含每个受覆盖状态均满足 $d=\mathcal T d$。沿任一贪心边，$d(x,g)-d(T(x,a),g)=c(x,a)>0$。有限图上的贪心路径因而无环，并最终到达 $g$。沿此路累加等式，得到 $d(x,g)$ 等于该路成本，故 $d(x,g)\ge D_c(x,g)$。沿真实最短路累加 $d(x,g)\le c(x,a)+d(T(x,a),g)$ 又得反向不等式。

对每轮能精确表示并拟合 $y_k$ 的距离表，式（3）的解都是 $d_{k+1}=\mathcal T d_k$，对 $\zeta=0$ 和 $\zeta>0$ 均成立。**差分项的作用发生在表示受限或拟合不充分时**，它改变哪些误差会被优先修正。单位成本图上若从零表开始精确更新，第 $h$ 轮恰有 $d_h(x,g)=\min\{D_c(x,g),h\}$，由式（2）归纳即得。因此真实剩余距离为 126 与 128 的两个后继，在前 126 轮都可拥有相同目标值。目标刷新的轮数和优化器的更新次数应分别记录。

对固定网络类，$\eta(d_\theta)=\inf_{\vartheta}\eta(d_\vartheta)+[\eta(d_\theta)-\inf_{\vartheta}\eta(d_\vartheta)]$。第一项是该类可达到的残差下限，第二项是当前模型到这个下限的差距。定理 2 使用两项之和。一次冻结拟合的收敛只涉及当轮的 $\mathcal F_k$。

## 4. 有限残差下的长程距离与动作排序

固定目标 $g$，记 $\eta=\eta(d)$，并使用式（4）的原始查询权重定义

$$
\nu_{\min,g}=\min_{x\ne g}\nu_{xg}>0,\qquad
K_g=\left(\sum_{x\ne g}\frac{1}{\nu_{xg}}\right)^{1/2}.
$$

**定理 2（有限精度）。** 假设 $\sqrt{\eta/\nu_{\min,g}}<c_{\min}$。每个贪心动作都会使到目标的预测距离严格下降。对任一状态 $x$ 和同源候选 $a,b$，有

$$
\lvert d(x,g)-D_c(x,g)\rvert\le K_g\sqrt{\eta},
\qquad
\boxed{\lvert\widehat\Delta_{ba}-\Delta_{ba}\rvert\le K_g\sqrt{\eta}.}
\tag{5}
$$

若存在唯一最优动作且它与各竞争动作的最小真实成本差为 $\Delta_{\min}>0$，则

$$
\eta<\min\!\left\{\nu_{\min,g}c_{\min}^2,\ \Delta_{\min}^2/K_g^2\right\}
\tag{6}
$$

足以保证选中它。有限精度下，式（5）也限制了本应等成本的分支之间可能出现的分差。查询权重很小或路径很长时，这个充分条件可能较松。

**证明。** 由基本项可知 $\lvert r_d(x,g)\rvert\le\sqrt{\eta/\nu_{\min,g}}$。沿贪心边有 $d(x,g)-d(x',g)=c(x,a)+r_d(x,g)>0$，所以贪心路径无环并到达 $g$。记 $e_x=d(x,g)-D_c(x,g)$，$P_x^\pi$、$P_x^*$ 分别为当前贪心路径和一条真实最短路。只对路径上的非终点求和，可得

$$
\sum_{w\in P_x^\pi}r_d(w,g)\ \le\ e_x\
\le\ \sum_{w\in P_x^*}r_d(w,g).
\tag{7}
$$

左侧来自贪心路径上的等式与该路径成本至少为 $D_c$，右侧来自最短路各边上的 Bellman 不等式 $d(w,g)\le c(w,a)+d(w',g)+r_d(w,g)$。对单条简单路径，或一条简单路径的节点指示向量减去另一条的指示向量，记结果为 $z$。每个分量的绝对值至多为 1。加权 Cauchy–Schwarz 不等式给出

$$
\lvert z^\top r_g\rvert
\le \left(\sum_{w\ne g}\nu_{wg}r_d(w,g)^2\right)^{1/2}
     \left(\sum_{w\ne g}z_w^2/\nu_{wg}\right)^{1/2}
\le K_g\sqrt{\eta}.
$$

式（7）给出单状态界。把两侧后继的误差相减，上下界各对应两条路径的节点指示向量之差，共同节点的残差抵消。结合式（1）即得动作差界。

**差分权重如何进入误差界。** 令 $r_g$ 收集所有非终点残差，$\mathbf e_x$ 是对应的坐标向量，并约定 $\mathbf e_g=0$。记

$$
M_g=\operatorname{diag}(\nu_{\cdot g})
+\zeta\sum_{u,v}\omega_{uvg}
(\mathbf e_u-\mathbf e_v)(\mathbf e_u-\mathbf e_v)^\top .
$$

于是 $\eta=\sum_g r_g^\top M_g r_g$。正的基本项权重保证 $M_g$ 正定。对证明中的路径差 $z$，还可用 $\lvert z^\top r_g\rvert\le\sqrt{\eta}\sqrt{z^\top M_g^{-1}z}$。这个式子说明了配对权重具体约束哪些误差方向。一个完全相同的偏差若同时出现在两个后继上，差分项就感受不到它，仍须靠基本项校正。对不同的训练权重，网络达到的 $\eta$ 也会变化。

## 5. 受限表示反例与必要对照

沿用四节点图 $s,u,v,g$。起点到 $u,v$ 的成本均为 1，$u\to g$ 成本为 1，$v\to g$ 成本为 3，其余非对角边成本为 10。真实动作差是 $+2$。令 $d_\theta$ 为一族修改边权后的最短路距离表，其中只有两条到目标边的成本改为

$$
d_\theta(u,g)=0.2+0.8\theta,\qquad
d_\theta(v,g)=0.4+0.1\theta,\qquad 0\le\theta\le1 .
$$

这一族距离都满足原始单步成本上界，但其预测动作差是 $0.2-0.7\theta$。取 $s,u,v$ 的基本查询权重各为 $1/3$，比较对 $(u,v,g)$ 的权重为 1。按真实边成本更新时，两侧的一步目标恰为 1 和 3，$s$ 的自洽残差为零。因此式（4）化为

$$
\eta(\theta)=
\underbrace{\frac{0.64(1-\theta)^2+(2.6-0.1\theta)^2}{3}}_{B(\theta)}
+\zeta(1.8+0.7\theta)^2,\qquad
\theta_\zeta^*=\operatorname{clip}_{[0,1]}
\!\left(\frac{90-378\zeta}{65+147\zeta}\right).
\tag{8}
$$

对这个特定的一维族，冻结 $\theta_k$ 后的式（3）等于 $\eta(\theta)+[d_\theta(s,g)-d_{\theta_k}(s,g)]^2/3$。因此表中的成对最优解也确实是这张图上精确冻结拟合的固定点。

| 距离训练目标 | 最优 $\theta$ | 预测动作差（真值 $+2$） |
|---|---:|---:|
| 普通 Bellman，$\zeta=0$ | 1 | $-0.5000$ |
| 对同一对后继分别增加逐点平方误差权重 | 1 | $-0.5000$ |
| 成对 Bellman，$\zeta=0.20$ | 0.152542 | $+0.09322$ |
| 成对 Bellman，$\zeta=0.25$ | 0 | $+0.2000$ |

这里两个逐点平方误差都随 $\theta$ 增大而下降，给它们各自增加正权重仍选 $\theta=1$。差分项在 $\zeta>25/147$ 时纠正反序。该函数类能表达的最大动作差只有 $+0.2$，因此修复排序与恢复真实分差在此例中是两个不同结果。表中的 $\zeta$ 是解析例子的取值。[四节点有限表示反例](../objective_flow_20261105/report.md)

神经实验应复用同一批后继对、冻结目标和更新预算，比较以下三组。记 $B_k=\mathbb E_\nu[\varepsilon_k^2]$，并以 $\varepsilon_u,\varepsilon_v$ 简写一对后继的冻结拟合误差。

| 组别 | 实际优化的损失 |
|---|---|
| 普通冻结 Bellman | $B_k$ |
| 同样增加两个后继的训练权重 | $B_k+\zeta\,\mathbb E_\omega[\varepsilon_u^2+\varepsilon_v^2]$ |
| 显式拟合两个后继的差 | $B_k+\zeta\,\mathbb E_\omega[(\varepsilon_u-\varepsilon_v)^2]$ |

后两组的逐点平方项权重相同，差别是交叉项 $-2\zeta\,\mathbb E_\omega[\varepsilon_u\varepsilon_v]$。这样可以辨别收益来自稀有后继得到更多训练，还是来自显式校正两者的相对误差。相关的 Relative Value Learning 也研究成对的 Bellman 关系。本方案从同一个目标条件准度量中取出两个后继的距离，检验的对象是这些后继在受限表示下的决策误差。[Höftmann 等，Relative Value Learning](https://proceedings.iclr.cc/paper_files/paper/2026/hash/42e8c1906c534770b5330aaf39db0d84-Abstract-Conference.html)

## 6. 有限图验证与离线环境的适用范围

**有限图。** 完整距离表用来核验 $D_c$、真实平局和式（4）至（7），受限四节点例用来区分三种训练目标。沿用六节点 U/V 重权图时，关注改变背景查询权重后，真值为 $+0.25$ 的分叉是否反序。沿用 256 状态图时，分别报告短、长路线首个后继的估计距离（真值 126、128）、有符号动作差（真值 $+2$）、执行成本、最大查询误差与加权平均绝对误差，同时单列 $\mathcal F_k$ 和 $\eta$。比较组使用相同初始化、查询流、后继候选和目标刷新日程。[六节点参考协议](../../experiments/qrl_exact_hinge/six_protocol.md) · [256 状态参考协议](../../experiments/qrl_exact_hinge/long_protocol.md)

已有一个一步目标的数值例子。在方案 B 留存的五个 256 状态末点上，两个后继的原始距离差为 $+0.0673$ 至 $+0.0985$。固定这些输出，仅按训练日志中的 257 条边应用一次式（2），得到的目标差为 $+0.1342$ 至 $+0.1936$。这个计算说明五个旧模型都能产生朝正确方向的局部目标。新网络能学到多大改善，需要比较上述三组的实际训练末点。[五个原始末点与图结构](../qrl_exact_hinge_20261129/long_path_256/report.md)

**离线后继的来源。** 若训练日志已覆盖有限图中每个状态的动作边，就能用日志精确计算式（2）。若只覆盖部分动作，则最小化发生在已记录动作集上，定理针对这张可达支持图。对确定性真实转移，单条记录 $(s,a,s')$ 只给出 $D_c(s,g)\le c(s,a)+D_c(s',g)$。把该动作直接写成最优等式，需要它确实是最优动作。

PointMaze 的 100 万条训练转移按 critic 的二维观测精确匹配，只有 323 个源观测记录了两个不同后继，观测相同也未必代表模拟器的完整状态相同。actor 可提议其他动作，得到其后继还需要动力学预测或额外的环境转移。若用预测后继或有限候选集构造近似算子 $\widetilde{\mathcal T}$，训练和评估应说明候选从哪里来、最小化覆盖了哪些动作。[PointMaze 数据覆盖审计](../decision_intervals_20261103/report.md)

例如，若能在全部相关状态和目标上验证 $\lvert(\widetilde{\mathcal T}d)-(\mathcal T d)\rvert\le\epsilon$，并以 $\widetilde\eta$ 表示在式（4）中替换为近似算子得到的残差，则

$$
\sqrt{\eta}\le\sqrt{\widetilde\eta}+\epsilon\sqrt{1+4\zeta}.
$$

原因是单个残差至多改变 $\epsilon$，一对残差之差至多改变 $2\epsilon$，再对两组归一化权重应用三角不等式即可。这明确了将有限图证书推广到环境所需的额外信息。式（5）本身使用真实后继评分。若执行时每个候选动作的评分还有至多 $\delta$ 的额外绝对误差，则动作差的上界再加 $2\delta$。缺少统一误差上界时，可分别报告经验图残差和独立测量的候选动作评分误差。若用模拟器补采后继，应注明它们是训练输入还是仅用于评估。
