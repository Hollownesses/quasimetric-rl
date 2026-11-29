# 方案 B · 使用精确铰链惩罚的准度量学习

方案 B 学习从状态到目标的最小到达成本。训练时推大查询距离，同时对每条边超出真实单步成本的部分施加线性惩罚，也可以再加一个平方项。决策时直接使用网络输出的准度量 $d$。在完整的有限图模型上，有限的铰链系数就足以使每个全局最优解恢复所有受覆盖查询的真实距离，包括长程距离。训练尚未达到最优时，目标差距分别给出距离误差和动作排序误差的上界。

## 1. 问题设定

设 $G=(V,E)$ 是有限、强连通的确定性有向图。状态 $s$ 采取动作 $a$ 后到达 $T(s,a)$，动作边 $e=(s,a,T(s,a))$ 的成本为 $c_e=c(s,a)>0$。同一条图边的重复观测共用一个边索引。记 $p_e>0$ 为边的采样权重，$\sum_e p_e=1$。记 $\mu_{ug}\ge 0$ 为从状态 $u$ 到目标 $g$ 的查询权重，$\sum_{u,g}\mu_{ug}=1$。

以 $D_c(u,g)$ 记真实最短路距离，$D_c(g,g)=0$。准度量类 $\mathcal Q$ 中的函数满足非负性、零对角和三角不等式 $d(u,g)\le d(u,v)+d(v,g)$，允许方向不对称。简记 $d(e)=d(s,T(s,a))$，定义线性推远目标和真实查询均值

$$
\Phi(d)=\sum_{u,g}\mu_{ug}d(u,g),\qquad C^*=\Phi(D_c).
$$

硬约束 QRL 在每条边满足 $d(e)\le c_e$ 的条件下最大化 $\Phi(d)$。沿路径应用三角不等式可得 $d\le D_c$，取 $d=D_c$ 则达到 $C^*$。若改用固定正的平均平方松弛预算，跨查询共享一条边的流量以及该边的采样权重，都可能影响哪条路径被选中。方案 B 要消除的是这种在精确求解时仍可能出现的排序偏差。[QRL 原论文，式 (9) 与定理 2](https://proceedings.mlr.press/v202/wang23al/wang23al.pdf) · [平方松弛与路径偏好的推导](../objective_flow_20261105/report.md)

## 2. 精确铰链训练目标

令 $[z]_+=\max(z,0)$。按**原始成本单位**计算单步超限量，并分别汇总其总量与加权平方均值

$$
x_e=[d(e)-c_e]_+,\qquad S=\sum_{e\in E}x_e,\qquad H_p=\sum_{e\in E}p_ex_e^2 .
$$

取固定参数 $\gamma>0$、$\rho\ge 0$，记 $\kappa=1+\gamma$。在 $d\in\mathcal Q$ 上最大化

$$
\boxed{
J_B(d)=\Phi(d)-\kappa S-\rho H_p
=\sum_{u,g}\mu_{ug}d(u,g)
 -(1+\gamma)\sum_{e\in E}[d(e)-c_e]_+
 -\rho\sum_{e\in E}p_e[d(e)-c_e]_+^2 .
}
\tag{B1}
$$

铰链项对每条图边计一次。每超出一单位成本，这一项就扣除 $\kappa$ 单位目标值。由于总查询质量为 1，全部查询从边成本膨胀中获得的推远收益至多为 $S$，证明见第 4 节。系数中的 $1$ 抵消这部分最大收益，$\gamma$ 提供严格余量。$\rho=0$ 对应纯铰链版本，例如 $(\gamma,\rho)=(1,0)$ 时 $J_B=\Phi(d)-2S$。$\rho>0$ 时，大幅超限的边会获得额外的修正梯度，两种版本均适用下文的精确恢复结论。有限系数的精确铰链属于经典优化方法。[Zhou 与 Lange，精确惩罚法](https://hua-zhou.github.io/media/pdf/ZhouLange15ConvProgPath.pdf)

严格余量有一个简单例子。设 $s,g$ 之间的双向边成本均为 1，查询质量全部放在 $(s,g)$。取 $d(s,g)=1+t$、$d(g,s)=1$、$t\ge 0$。在纯铰链版本中，$J_B=1-\gamma t$。若取 $\gamma=0$，所有 $t$ 同分，包含违反单步上界的最优解。取 $\gamma>0$ 后，这一族距离中只有 $t=0$ 达到最优。

## 3. 训练更新与动作选择

1. 固定边集、边成本、$p$、$\mu$ 和参数 $(\gamma,\rho)$，初始化一个保证 $d_\theta\in\mathcal Q$ 的模型。
2. 用当前参数计算查询距离与单步距离。查询推远量可用完整的 $\Phi(d_\theta)$，也可按 $\mu$ 抽样估计。有限图上直接遍历各条边，分别计算 $S$ 和 $H_p$。
3. 用 $-J_B(d_\theta)$ 作为距离损失更新参数。重复第 2、3 步。训练所需的信息是查询、单步转移及即时成本。
4. 固定参数后，对于状态 $s$、目标 $g$ 和每个候选动作，按下式评分，选择估计总成本最低的动作。后继距离使用网络的原始输出，尺度固定为 1。

$$
\widehat Q(s,a,g)=c(s,a)+d_\theta(T(s,a),g),\qquad
\widehat a\in\arg\min_a\widehat Q(s,a,g).
$$

**梯度。** 在 $d_\theta$ 可微处，记 $h_e$ 为铰链对 $d(e)$ 的次梯度。$d(e)<c_e$ 时取 $h_e=0$，$d(e)>c_e$ 时取 $h_e=1$，正好等于成本时可在 $[0,1]$ 内选取，例如取 0。用于最大化 $J_B$ 的一次更新可采用

$$
g_\theta=
\sum_{u,g}\mu_{ug}\nabla_\theta d_\theta(u,g)
-\sum_{e\in E}\bigl(\kappa h_e+2\rho p_e x_e\bigr)\nabla_\theta d_\theta(e).
$$

**按边抽样。** 若实际用 $q_e>0$ 的分布抽边，则两个罚项之和的无偏写法是

$$
\kappa S+\rho H_p
=\mathbb E_{e\sim q}\!\left[\frac{\kappa x_e+\rho p_e x_e^2}{q_e}\right].
$$

当 $q=p$ 时，单个样本的线性项为 $\kappa x_e/p_e$，平方项为 $\rho x_e^2$。均匀抽取图边时，线性项的样本均值须乘以 $|E|$ 才对应全边和。直接对 $x_e$ 取普通批次均值，会把各边的有效铰链系数改为 $\kappa q_e$。

## 4. 距离恢复与长程误差

**定理 1（精确恢复）。** 在完整准度量类上，$\max_{d\in\mathcal Q}J_B(d)=C^*$。每个全局最优解都满足全部边的硬上界，并对每个 $\mu_{ug}>0$ 的查询恢复 $d(u,g)=D_c(u,g)$。

**证明。** 给定任意候选 $d$，把边成本改为 $c_e+x_e$，记相应的最短路距离为 $D_x=D_{c+x}$。定义两个非负量

$$
\xi_{ug}=D_x(u,g)-D_c(u,g),\qquad
\beta_{ug}=D_x(u,g)-d(u,g).
$$

$\xi$ 表示增加边成本后最短路变长多少。由于 $d(e)\le c_e+x_e$，沿任一路径应用三角不等式得 $d\le D_x$，故 $\beta\ge0$。对每个查询，可选一条真实简单最短路 $P^*_{ug}$。在增加成本的图上仍可走这条路，所以

$$
0\le \xi_{ug}\le\sum_{e\in P^*_{ug}}x_e\le S,\qquad \Phi(\xi)\le S .
$$

令 $\eta=C^*-J_B(d)$。将 $d=D_c+\xi-\beta$ 代回目标，得

$$
\begin{aligned}
\eta
 &= \gamma S+\rho H_p+\Phi(\beta)+\bigl[S-\Phi(\xi)\bigr]\\
 &\ge \boxed{\gamma S+\Phi(\beta)+\rho H_p}.
\end{aligned}
\tag{B2}
$$

因此 $J_B(d)\le C^*$，而 $d=D_c$ 满足 $S=H_p=0$ 并达到等号。任一最优解都有 $\eta=0$，由 $\gamma>0$ 得 $S=0$，进而 $D_x=D_c$。又因 $\Phi(\beta)=0$ 且 $\beta\ge0$，所有正权重查询上都有 $\beta_{ug}=0$。$D_c$ 和 $D_x$ 在这里承担证明和独立核验的作用。

**有限精度下的距离误差。** 模型在训练中可能高估距离，也可能低估距离。由 $d-D_c=\xi-\beta$ 和式（B2），对 $\mu_{ug}>0$ 的查询有

$$
-\frac{\eta}{\mu_{ug}}\ \le\ d(u,g)-D_c(u,g)\ \le\ \frac{\eta}{\gamma}.
$$

若关注长程查询，给定阈值 $h$，令 $\mathcal L_h=\{(u,g):D_c(u,g)\ge h\}$，且 $m_h=\mu(\mathcal L_h)>0$。则有条件平均绝对误差界

$$
\mathbb E_\mu\!\left[\lvert d-D_c\rvert \,\middle|\, (u,g)\in\mathcal L_h\right]
\le \eta\,\max\!\left\{\frac{1}{\gamma},\,\frac{1}{m_h}\right\}.
$$

事实上，条件平均误差至多为 $S+m_h^{-1}\sum_{\mathcal L_h}\mu_{ug}\beta_{ug}$，而 $\gamma S+\sum_{\mathcal L_h}\mu_{ug}\beta_{ug}\le\eta$。当远目标查询权重很小时，这个平均误差保证会变松。评估时应分别计算目标差距 $\eta$ 和加权平均绝对误差（MAE）。若 $S=0$，所有距离都是下界，此时 $\eta$ 恰好等于全查询加权 MAE。

## 5. 动作差与路径偏好

在同一 $(s,g)$ 比较动作 $a,b$。简记 $u_i=T(s,i)$、$\mu_i=\mu_{u_i g}$，定义真实成本 $Q_i^*=c(s,i)+D_c(u_i,g)$，以及动作差 $\Delta_{ba}=Q_b^*-Q_a^*$、$\widehat\Delta_{ba}=\widehat Q(s,b,g)-\widehat Q(s,a,g)$。$\Delta_{ba}>0$ 表示先走 $a$ 的最优到达成本更低。把 $\xi_{u_i g},\beta_{u_i g}$ 简记为 $\xi_i,\beta_i$，则

$$
\widehat\Delta_{ba}-\Delta_{ba}=\xi_b-\xi_a+\beta_a-\beta_b .
$$

**定理 2（排序误差）。** 当相关后继查询权重为正时，

$$
\boxed{\widehat\Delta_{ba}\ge \Delta_{ba}
-\eta\max\!\left\{\frac{1}{\gamma},\frac{1}{\mu_b}\right\}.}
\tag{B3}
$$

交换 $a,b$ 又得双侧界

$$
\boxed{\lvert\widehat\Delta_{ba}-\Delta_{ba}\rvert
\le\eta\max\!\left\{\frac1\gamma,\frac1{\mu_a},\frac1{\mu_b}\right\}.}
\tag{B4}
$$

**证明。** 使预测动作差减小的不利项至多是 $\xi_a+\beta_b\le S+\beta_b$。式（B2）给出 $\gamma S+\mu_b\beta_b\le\eta$，因此 $S+\beta_b\le\eta\max\{1/\gamma,1/\mu_b\}$。两个误差共用同一个目标差距预算，所以界中取最大值。

对两条真实等成本的分支，令 $\Delta_{ba}=0$，式（B4）直接限制人为分差，且精确最优时恢复平局。若 $a_*$ 是唯一最优动作，记 $\Delta_b=Q_b^*-Q_{a_*}^*>0$。保住最优动作的一个充分条件是

$$
\boxed{\eta<\min_{b\ne a_*}\Delta_b\min\{\gamma,\mu_b\}
\quad\Longrightarrow\quad \arg\min_a\widehat Q(s,a,g)=\{a_*\}.}
\tag{B5}
$$

若某动作直接到达 $g$，它的后继距离恒为零，在动作差恒等式中取 $\xi_i=\beta_i=0$ 即可。以四节点分叉为例，两条路线的成本分别为 $1+1$ 和 $1+1.2$，$(s,g),(a,g),(b,g)$ 的查询权重分别为 $0.2,0.6,0.2$。此时 $C^*=1.24$，真实动作差为 $+0.2$。取 $\gamma=1$ 时，$\eta<0.04$ 就足以保证选中便宜分支。门槛以上仍可能选对。这个计算对纯铰链和保留平方项的版本均成立。[四节点反序例与原平方预算](../ranking_guarantees_20261111/report.md)

## 6. 保留平方项为什么仍能恢复真实路径

给每个查询 $(u,g)$ 从 $u$ 向 $g$ 发送 $\mu_{ug}$ 单位流。记 $\mathcal F_\mu$ 为满足这些需求和流守恒的非负流集合，$F_e$ 为各查询在边 $e$ 上的合计流量。对角查询走空路径。原图上的最小总运输成本是 $\min_{f\in\mathcal F_\mu}c^\top F=C^*$。

先把每条边的增加量写作独立变量 $z_e\ge0$。固定 $z$ 时，满足 $d(e)\le c_e+z_e$ 的最大准度量为 $D_{c+z}$，而且 $\Phi(D_{c+z})=\min_{f\in\mathcal F_\mu}(c+z)^\top F$。因此可把原问题写成先对 $z$ 最大化这一最短路目标减去 $\kappa\sum_e z_e+\rho\sum_e p_e z_e^2$。两个写法等价，因为给定 $d$ 可取 $z_e=x_e$，给定 $z$ 又可取 $d=D_{c+z}$，其实际超限量至多为 $z_e$。

每个查询的流可分解为简单路径流和循环流。因边成本 $c_e+z_e>0$，去掉循环只会降低运输成本。于是可把流限制在有限条简单路径的紧凸混合集上。目标对流线性、对 $z$ 凹且连续，故可交换流的最小化与 $z$ 的最大化。对 $\rho>0$，逐边求共轭得到

$$
\sup_{z_e\ge0}\bigl\{(F_e-\kappa)z_e-\rho p_ez_e^2\bigr\}
=\frac{[F_e-\kappa]_+^2}{4\rho p_e}.
$$

于是线性推远的对偶为

$$
\boxed{\min_{f\in\mathcal F_\mu}
\left\{c^\top F+\sum_{e\in E}\frac{[F_e-(1+\gamma)]_+^2}{4\rho p_e}\right\}.}
\tag{B6}
$$

对 **$\rho=0$**，逐边共轭在 $F_e\le\kappa$ 时为 0，超过 $\kappa$ 时为 $+\infty$。对应的对偶是带容量约束 $F_e\le1+\gamma$ 的最小成本流。

对每个查询沿任一真实简单最短路送流，每单位需求最多使用同一条边一次，而所有查询的需求之和只有 1。这样得到的最优流满足 $F_e^*\le1$，全部落在附加费用为零的区间内。原固定系数平均平方惩罚会对正流量加上 $F_e^2/(4\lambda p_e)$，共享后缀因此可能变贵。方案 B 只对超过 $\kappa$ 的部分收费，故即使保留平方项，原最短路分配仍达到真实总成本。改变 $p$ 可以改变训练梯度和有限步结果，完整问题的恢复结论对任意正的 $p$ 均成立。[平均平方惩罚的流对偶](../objective_flow_20261105/report.md)

## 7. 数值求解与适用范围

**完整距离表。** 把 $d(u,g)$ 和辅助变量 $z_e$ 作为优化变量，加上准度量约束及 $z_e\ge0,\ z_e\ge d(e)-c_e$。用 $z_e$ 计算式（B1）的罚项。因为 $\kappa>0$，最优时必有 $z_e=x_e$。$\rho=0$ 时可用线性规划求解，$\rho>0$ 时最小化 $-J_B$ 是凸二次规划。可从所得原始距离表独立复算单步违反、$J_B$、距离误差和动作差。

**有限神经表示。** 设 $C_\Theta=\sup_\theta J_B(d_\theta)$，则 $\eta=(C^*-C_\Theta)+(C_\Theta-J_B(d_\theta))$。第一项是表示误差，第二项是类内求解误差。若模型可表示一个全边硬可行、且在所有正权重查询上等于 $D_c$ 的距离场，则第一项为零。若未知 $C^*$，但每个正权重查询有一条成本为 $U_{ug}$ 的已知到达路径，则 $\sum_{\mu_{ug}>0}\mu_{ug}U_{ug}-J_B(d)$ 是 $\eta$ 的可计算上界。

**连续环境与动力学。** 本文的逐边和定义在固定有限边集上。用离线样本构造经验图时，距离恢复结论针对这张图的最短路和受覆盖查询。将它推广到环境中的未观测转移或连续点对，需要额外的覆盖与正则性条件。动作差推导使用真实单步成本和真实后继。若预测后继使每个动作的评分产生至多 $\delta$ 的额外绝对误差，则式（B4）的右侧增加 $2\delta$。若动力学损失参与更新距离网络，还须单独控制式（B1）的目标差距。非线性推远也会改变每个查询的边际收益，式（B1）至式（B6）采用线性 $\Phi$。
