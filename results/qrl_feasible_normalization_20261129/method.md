# 方案 A · 归一化后再推远的准度量学习

方案 A 学习从状态到目标的最小到达成本。每次更新时，先用全图的单步成本把原始准度量 $d_\theta$ 归一化为满足所有单步上界的距离 $\bar d_\theta$，再最大化 $\bar d_\theta$ 在训练查询上的均值。控制器也使用 $\bar d_\theta$。在下述有限图模型中，这个训练目标的全局最优性差距，恰好等于交付距离的加权平均绝对误差。

## 1. 问题设定

设 $G=(V,E)$ 是有限、强连通的确定性有向图。在状态 $s$ 采取动作 $a$，真实后继为 $T(s,a)$，对应边 $e=(s,a,T(s,a))$ 的成本为 $c_e=c(s,a)>0$。$E$ 固定，每条图边计一次。$\mu_{ug}\ge 0$ 是从状态 $u$ 到目标 $g$ 的查询权重，满足 $\sum_{u,g}\mu_{ug}=1$。定义真实最短路距离与线性推远目标

$$
D_c(u,g)=\min_{P:u\leadsto g}\sum_{e\in P}c_e,
\qquad
\Phi(d)=\sum_{u,g}\mu_{ug}d(u,g),
\qquad C^*=\Phi(D_c).
$$

$D_c(g,g)=0$。候选函数属于有向准度量类 $\mathcal Q$，即 $d\ge 0$、$d(u,u)=0$，且 $d(u,g)\le d(u,v)+d(v,g)$。允许 $d(u,v)\ne d(v,u)$。记 $d(e)=d(s,T(s,a))$。

硬约束 QRL 最大化 $\Phi(d)$，并要求每条边满足 $d(e)\le c_e$。若将这些约束放宽为平均平方预算 $\sum_e p_e[d(e)-c_e]_+^2\le\varepsilon^2$，不同边可以分配到不同的超额成本。因而即使精确求解，边的采样频率 $p_e$ 和共享后缀的查询量也可能改变动作排序。方案 A 恢复逐边上界，同时保留从普通单步转移学习长程距离的设定。[QRL 原论文，式 (9) 与定理 2](https://proceedings.mlr.press/v202/wang23al/wang23al.pdf) · [平方松弛与路径偏好的推导](../objective_flow_20261105/report.md)

## 2. 可行归一化与训练目标

令 $[x]_+=\max(x,0)$。对当前准度量计算每条边的**相对超限量**，再汇总为一个全图共用的尺度

$$
r_e(d)=\left[\frac{d(e)}{c_e}-1\right]_+,\qquad
R(d)=\sqrt{\sum_{e\in E} r_e(d)^2},\qquad
\alpha(d)=1+R(d).
\tag{1}
$$

同一模型的所有状态对使用同一个分母。定义距离输出和推远目标

$$
\boxed{\bar d(u,g)=\frac{d(u,g)}{\alpha(d)}},
\qquad
\boxed{J_A(d)=\Phi(\bar d)=\frac{\Phi(d)}{1+R(d)}}.
\tag{2}
$$

训练在 $d\in\mathcal Q$ 上最大化 $J_A(d)$。分子鼓励查询距离增大，分母给出足以满足全部单步上界的缩放量。多条边同时超限时，这个尺度可以大于满足约束所需的最小尺度。目标的输入是图边、单步成本及查询分布。$D_c$ 只用于定义真值与证明。

**引理 1（可行性）。** 任意 $d\in\mathcal Q$ 的输出 $\bar d$ 都满足 $0\le\bar d(u,g)\le D_c(u,g)$。每个已经满足单步上界的准度量都由该映射原样输出。

**证明。** 对每条边，$d(e)/c_e\le 1+r_e(d)\le 1+R(d)$，所以 $\bar d(e)\le c_e$。除以同一正常数保留三角不等式。对任一路径 $P:u\leadsto g$，有

$$
\bar d(u,g)\le\sum_{e\in P}\bar d(e)\le\sum_{e\in P}c_e .
$$

取最便宜的路径即得结论。若 $d$ 已满足所有上界，则 $R(d)=0$，$\bar d=d$。因此归一化输出的集合恰好是硬约束可行集。

## 3. 训练更新与动作选择

1. 从保证 $d_\theta\in\mathcal Q$ 的模型类中初始化参数 $\theta$。
2. 在同一组当前参数下，按式 (1) 计算全部图边的 $r_e$、$R$ 和 $\alpha$。
3. 计算 $\Phi(d_\theta)$，以 $-\Phi(d_\theta)/\alpha(d_\theta)$ 为距离损失，同时对分子和分母求导并更新参数。查询较多时可从 $\mu$ 抽样，以查询均值估计分子。分母及其梯度仍在当前全边集上计算。
4. 重复第 2、3 步。固定最终参数后，重新计算一次 $\alpha(d_\theta)$，将它与该组参数一起用于决策。

具体地，令 $R=R(d_\theta)>0$、$\alpha=1+R$、$J=J_A(d_\theta)$。在 $d_\theta$ 可微处，商法则给出训练的上升方向

$$
\nabla_\theta J=
\frac{1}{\alpha}\left[
\sum_{u,g}\mu_{ug}\nabla_\theta d_\theta(u,g)
-\frac{J}{R}\sum_{e\in E}
  \frac{r_e(d_\theta)}{c_e}\,\nabla_\theta d_\theta(e)
\right].
\tag{3}
$$

当 $R=0$ 时使用 $J_A$ 的原定义。若所有边都严格低于上界，分母局部恒为 $1$。若有边正好达到上界，则按非光滑边界处理，例如对 $R$ 取零次梯度。固定分母并截断其梯度会漏掉式 (3) 的第二项。

对给定的非终止状态 $s$ 和目标 $g$，以**真实单步成本加归一化后继距离**选取动作

$$
\widehat Q(s,a,g)=c(s,a)+\bar d_\theta(T(s,a),g),\qquad
\widehat a\in\arg\min_{a}\widehat Q(s,a,g).
\tag{4}
$$

这里 $Q$ 按成本定义，越小越好。若各动作首步成本相同，对一个固定的 $d_\theta$，统一缩放保留后继距离的排序。要纠正这种分叉上的反序，必须通过式 (2) 的训练改变不同后继到目标的相对距离。首步成本不同时，式 (4) 的尺度还决定即时成本与剩余成本之间的权衡。

## 4. 距离恢复与长程误差

**定理 1（精确恢复及有限精度）。** 在完整准度量类上，$\max_d J_A(d)=C^*$。任意全局最优解经归一化后，都在每个 $\mu_{ug}>0$ 的查询上恢复 $D_c(u,g)$。对任意候选准度量，令 $E(u,g)=D_c(u,g)-\bar d(u,g)$、$\eta=C^*-J_A(d)$，则

$$
\boxed{\eta=\sum_{u,g}\mu_{ug}E(u,g)
            =\sum_{u,g}\mu_{ug}\lvert D_c(u,g)-\bar d(u,g)\rvert},
\qquad
0\le E(u,g)\le\frac{\eta}{\mu_{ug}}\quad(\mu_{ug}>0).
\tag{5}
$$

**证明。** 引理 1 给出 $E\ge 0$，因而 $J_A(d)\le\Phi(D_c)$。对每条边，$D_c(e)\le c_e$，故 $\alpha(D_c)=1$，取 $d=D_c$ 即达到上界。两目标之差正是式 (5) 的和。若 $\eta=0$，其中每个正权重项都必须为零。

这一等式可直接用于长程查询。给定距离阈值 $h$，记 $\mathcal L_h=\{(u,g):D_c(u,g)\ge h\}$。若这组查询的总权重 $\mu(\mathcal L_h)>0$，其条件平均绝对误差满足

$$
\mathbb E_\mu\!\left[\lvert D_c-\bar d\rvert\,\middle|\,(u,g)\in\mathcal L_h\right]
\le\frac{\eta}{\mu(\mathcal L_h)}.
\tag{6}
$$

这是将式 (5) 中属于 $\mathcal L_h$ 的非负项求和所得。它说明**长程保证取决于整体目标差距和远目标在查询中的权重**。单独观测到很小的单步误差，还不足以确定式 (6) 的大小。

## 5. 路径偏好与动作排序

在同一 $(s,g)$ 下比较动作 $a,b$，记 $u_i=T(s,i)$，$Q_i^*=c(s,i)+D_c(u_i,g)$，$\Delta_{ba}=Q_b^*-Q_a^*$，$\widehat\Delta_{ba}=\widehat Q(s,b,g)-\widehat Q(s,a,g)$。正的 $\Delta_{ba}$ 表示走 $a$ 后再按最短路到达目标更便宜。由式 (4) 得到精确关系

$$
\widehat\Delta_{ba}-\Delta_{ba}=E(u_a,g)-E(u_b,g).
\tag{7}
$$

**定理 2（动作差与最优动作）。** 若两个后继查询权重均为正，则

$$
-\frac{\eta}{\mu_{u_b g}}
\le\widehat\Delta_{ba}-\Delta_{ba}
\le\frac{\eta}{\mu_{u_a g}},
\qquad
\lvert\widehat\Delta_{ba}-\Delta_{ba}\rvert
\le \frac{\eta}{\min(\mu_{u_a g},\mu_{u_b g})}.
\tag{8}
$$

**证明。** 式 (7) 是两个非负低估量之差。下界只需控制 $E(u_b,g)$，上界只需控制 $E(u_a,g)$，分别代入式 (5) 即得。

对等成本的两条分支，$\Delta_{ba}=0$，式 (8) 直接界定模型人为产生的分差。精确最优时，两条分支恢复平局。固定图边与成本，只改变同一条边在数据中的重复频率，式 (2) 的目标保持相同。改变查询权重会改变有限精度界，但在相关后继仍有正权重时，它们在全局最优解处仍取真实距离。

若 $a_*$ 是唯一最优动作，记 $\Delta_b=Q_b^*-Q_{a_*}^*>0$。从式 (8) 的单侧界得到充分条件

$$
\eta<\min_{b\ne a_*}\mu_{u_b g}\Delta_b
\quad\Longrightarrow\quad
\arg\min_a\widehat Q(s,a,g)=\{a_*\}.
\tag{9}
$$

若某后继正好是 $g$，其后缀误差恒为零，在式 (7) 中直接代入即可。在已有的四节点反序例中，真实动作差是 $0.2$，次优动作的后继查询权重是 $0.2$，所以 $\eta<0.04$ 足以保证选对分支。[四节点分叉图与查询权重](../ranking_guarantees_20261111/report.md)

## 6. 有限模型与适用条件

**表示误差与求解误差。** 设网络能达到的最优目标上确界为 $C_\Theta=\sup_{\theta}J_A(d_\theta)$。定理中相对完整问题定义的差距为

$$
\eta=\underbrace{C^*-C_\Theta}_{\text{表示误差}}
    +\underbrace{C_\Theta-J_A(d_\theta)}_{\text{类内求解误差}}.
\tag{10}
$$

若归一化后的模型类能在覆盖查询上表示 $D_c$，第一项为零。若每个正权重查询都有一条成本为 $U_{ug}$ 的已知到达路径，则 $\sum_{\mu_{ug}>0}\mu_{ug}U_{ug}-J_A(d)$ 是 $\eta$ 的可计算上界。上界的松紧取决于这些路径的质量。

**函数空间中的优化。** 在完整距离表上，可以直接在线性约束 $d\in\mathcal Q,\ d(e)\le c_e$ 下最大化 $\Phi(d)$，所得解也是方案 A 的全局解。比值目标本身在完整函数空间中也没有次优局部极大点。取任意次优 $d$，令 $d_t=(1-t)d+tD_c$，其中 $0<t\le 1$。$\mathcal Q$ 对凸组合封闭。各 $r_e$ 为非负凸函数，$L_2$ 范数在非负分量上单调，所以 $\alpha$ 为凸函数，且 $\alpha(d_t)\le (1-t)\alpha(d)+t$。结合 $\Phi$ 的线性性与非负性得到

$$
J_A(d_t)-J_A(d)\ge
\frac{t\,[C^*-J_A(d)]}{(1-t)\alpha(d)+t}>0 .
$$

神经网络的参数扰动未必能实现这个凸组合方向。给定训练预算能达到多小的 $\eta$，仍须单独检验。

**边覆盖与归一化。** 式 (1) 使用固定边集上的平方**和**，因此 $R\ge\max_e r_e$。小批量均方根可能遗漏最严重的违反，甚至完整边集上的均方根也可能小于最大违反量。若有 $k$ 条不同边都超限 $\delta$、其余边无超限，则 $R=\sqrt{k}\,\delta$。边数和超限比例共同决定一次更新的尺度。在连续环境中，仅对已观察边计算的尺度只保证这些边的可行性。推广至环境中的其它转移、或从连续查询分布推出逐点界，都需要额外的覆盖与正则性假设。

**非线性推远。** 主目标采用线性推远。若采用严格递增的变换 $\varphi$，对应目标为 $\sum_{u,g}\mu_{ug}\varphi(\bar d(u,g))$，即先归一化再做变换。精确恢复仍由逐点上界得到。若在相关距离范围内有 $\varphi'\ge m>0$，变换后的目标差距 $\eta_\varphi=\Phi(\varphi\circ D_c)-\Phi(\varphi\circ\bar d)$ 满足 $\eta\le\eta_\varphi/m$。因此可以用 $\eta_\varphi/m$ 计算距离和动作差的误差上界，以及式 (9) 的充分条件。

**动力学预测。** 式 (4) 假定已知真实后继。若改用预测后继，且每个动作的评分额外误差绝对值至多为 $\xi$，动作差误差界相应增加 $2\xi$。动力学损失若也向距离网络回传梯度，联合训练还需控制距离目标自身的差距，才能沿用上述长程与排序保证。
