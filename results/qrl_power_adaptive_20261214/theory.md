# 幂次、价格上限与神经优化误差

[实验与结论](report.md) · [控制器](../../experiments/qrl_power_adaptive/controller.py) · [数值检验](checks.json)

## 1　研究对象与可辨识边界

沿用 [QRL 原论文](https://proceedings.mlr.press/v202/wang23al/wang23al.pdf)的准度量与单步约束视角，以下推导针对仓库里的幂次惩罚变体。分析使用有限确定性日志，正成本 $c_e$，转移概率 $\nu_e>0$，有向查询概率 $\mu_i$，二者分别归一化。每个被分析的查询都必须能沿支持集到达目标。令 $D_i$ 为日志支持内的最短成本，$D_e\le c_e$。可将不可达的其他点对距离截在足够大的有限常数，保持三角不等式。训练算法只接收状态、后继、单步成本、重标目标和更新前后的网络输出。

普通离线日志无法识别从未出现的动作。例如两条已记录路线分别花费 3、4，在第二条路后继增加一条未观测的成本 1 捷径即可交换最优分支。两个世界的日志、所有 Adam 状态及任意反馈控制轨迹都可以完全相同。故下文不作真实环境的无条件最优性承诺。连续日志上即使有离线轨迹，随机重标的目标也可能无法通过精确观测匹配到达。此时小批量统计可运行，支持图定理未必适用。

令 $m=p-1\ge 1$，$K\ge 2$，$v_i=d(x_i,g_i)$，$z_e=d(s_e,s'_e)/c_e$，$r=K^{1/m}$。定义

$$
U(v)=100\left[\log(1+\mathrm e^5)-\log(1+\mathrm e^{5-v/100})\right],\qquad
\rho_{m,K}(z)=\frac{\min(z,r)^{m+1}}{m+1}+K(z-r)_+,
$$
$$
J_{m,K}(d)=\mathbb E_\mu U(v)-R_{m,K}(d),\qquad
R_{m,K}=\mathbb E_\nu c\rho_{m,K}(z).
$$

有 $0<U'\le1$，$-1/400\le U''<0$，边际价格 $u=\rho'(z)=\min(z^m,K)$。在完整函数空间的最短路表示下，若某条正流量边未达到上限，其一阶条件为 $z=(F/\nu)^{1/m}$。故 $\partial\log z/\partial\log(F/\nu)=1/m$ 是**保持其余量及流量比为外部变量时**的灵敏度。变更幂次还会改变分流，不能把这个导数直接积分成全局策略保证。

## 2　无需估计边流的误差分解

**命题一。** 令 $\epsilon=J^*_{m,K}-J_{m,K}(d)$，其中 $J^*$ 是全部准度量上的有限上确界。令 $s=\max\{r,\max_e z_e\}$，$T=\mathbb E_\nu c(z-r)_+$，$\bar c=\mathbb E_\nu c$，$\bar v=\mathbb E_\mu v$。则

$$
\underbrace{\mathbb E_\mu|U(v)-U(D)|}_{\mathcal E_U}
\le \epsilon+
\underbrace{\frac{\bar c}{m+1}+2\mathbb E_\mu[U(v)-U(v/r)]}_{B_{\rm geom}}
+\underbrace{\left[2\mathbb E_\mu[U(v/r)-U(v/s)]-KT\right]_+}_{B_{\rm cap}} .
\tag{1}
$$

证明。$d/s$ 仍是准度量，且对每条支持边满足局部成本约束。沿最短路应用三角不等式得 $v/s\le D$。利用 $|a|=-a+2a_+$ 及 $J(D)\le J^*$，

$$
\mathcal E_U\le \epsilon+R(D)-R(d)+2\mathbb E_\mu[U(v)-U(v/s)].
$$

$D_e\le c_e$ 给出 $R(D)\le\bar c/(m+1)$，线性延拓给出 $R(d)\ge KT$。在 $v/r$ 处分拆即可。进一步，

$$
 B_{\rm geom}\le\frac{\bar c+2\bar v\log K}{m},\qquad
 B_{\rm cap}\le \left[\frac{2\bar v(s-r)}{r^2}-KT\right]_+ .
\tag{2}
$$

这里使用 $1-1/r\le\log r$ 和 $1/r-1/s\le(s-r)/r^2$。几何项控制的是**给定当前输出尺度**的包络。$\bar v$ 随优化改变，不能由式 (2) 宣称真实误差单调下降。$B_{\rm cap}=0$ 表示式 (1) 不再需要额外尾项，仍可能有个别边被截断。

**覆盖差异。** 若 $v,D,D_{\rm env}\le L$，令 $a_L=\sigma(5-L/100)>0$，则

$$
\mathbb E_\mu|v-D_{\rm env}|
\le \frac{\epsilon+B_{\rm geom}+B_{\rm cap}}{a_L}
+\mathbb E_\mu|D-D_{\rm env}|.
\tag{3}
$$

第二项是覆盖误差。若无法给出有限尺度或查询不可达，式 (3) 不提供实用的成本界。式 (1) 与 (2) 的完整支持统计不要求构造全局图，但求 $\epsilon$ 需要额外信息。网络更新使用的窗口批次只近似这些统计，特别是样本最大值可能漏掉稀有边。

**从平均量到首步。** 两个可执行后继使用同一目标、已知相同口径的首步成本。真实分差为 $\Delta^*>0$。当两条后继查询的质量至少为 $\mu_{\min}>0$，以 $C_i=|D_i-D_{{\rm env},i}|$ 记各自覆盖误差，有

$$
|\widehat\Delta-\Delta^*|\le
\frac{\epsilon+B_{\rm geom}+B_{\rm cap}}{a_L\mu_{\min}}+C_A+C_B .
\tag{4}
$$

因为两项非负的效用绝对误差之和至多为 $\mathcal E_U/\mu_{\min}$，无需额外乘二。右端小于 $\Delta^*$ 足以保证排序。小质量后继会让它很松。若按分叉分布评估，两个后继的边缘分布之和相对 $\mu$ 的密度比上界为 $C$，则把式 (4) 的 $1/\mu_{\min}$ 换成 $C$ 可约束平均分差误差。对任意 $b>0$，误选概率至多为 $\Pr(0<\Delta^*\le b)+\mathbb E|\widehat\Delta-\Delta^*|/b$，这里忽略真实平局。该式针对比较真实后继的贪心决策。动力学与 actor 的读出误差还需另计。

## 3　Adam 更新实际损失了多少一阶收益

$\epsilon$ 可以精确分成函数类表示差距 $J^*-\sup_\theta J(d_\theta)$ 与类内优化差距 $\sup_\theta J(d_\theta)-J(d_\theta)$。后者的**变化量**在固定目标下可用输出变化复算。网络参数不需要近似成线性模型。

对一个固定批次，将同一次真实 Adam 更新前后输出记为 $(v,z),(v',z')$，$\delta v=v'-v,\ \delta z=z'-z$。按 [Adam](https://arxiv.org/abs/1412.6980) 的实际一阶矩、二阶矩更新得到 $\theta'$，直接再次前向，包括动量、网络非线性及联合训练的作用。记 $D_f(y,x)=f(y)-f(x)-f'(x)(y-x)$。有精确恒等式

$$
G=\mathbb E_\mu U'(v)\delta v-\mathbb E_\nu c\,u(z)\delta z,
\quad
J(d')-J(d)=G-B^U-B^\rho ,
$$
$$
B^U=\mathbb E_\mu D_{-U}(v',v)\le\mathbb E_\mu(\delta v)^2/800,
\qquad
B^\rho=\mathbb E_\nu c D_\rho(z',z).
\tag{5}
$$

$G$ 是**真实输出增量**的一阶收益。$G\le0$ 时该批目标不会改善，$0<G<B^U+B^\rho$ 时二阶及以上效应抵消一阶收益。单批改善不等价于总体改善，$B^\rho$ 也不等于整个优化差距。重用同一批数据测量能隔离更新位移，但不能充当独立泛化评估。

未截断时 $\rho''(z)=m z^{m-1}$，截断后曲率为零。导数在切换点连续。因此令 $x=\max(1,z,z')$、$M\ge m$，

$$
 B^\rho\le\frac m2\mathbb E_\nu c(\delta z)^2
 \min\{x^{M-1},K^{1-1/M}\}.
\tag{6}
$$

该界通过对线段积分得到。$\min(x,K^{1/M})^{M-1}$ 可在取幂前限制底数，避免大边长导致 Adam 二阶矩溢出。它比对所有边统一使用 $K^{1-1/M}$ 更细致。

**目标切换。** 令 $\lambda=(m,K)$，$\lambda'=(m',K')$ 且 $K'\ge K$，$\phi_m(u)=m u^{1+1/m}/(m+1)$。因为 $\rho_\lambda(z)=\max_{0\le u\le K}(uz-\phi_m(u))$，

$$
 J^*_{\lambda'}-J^*_\lambda\le \bar c\,\Omega,\quad
 \Omega=\max_{u\in\{0,1,K\}}[\phi_{m'}(u)-\phi_m(u)] .
$$

取旧价格作新目标的可行价格，并观察两共轭函数导数之差在正区间只会于 1 变号即可。因而，在同一完整分布上，

$$
 \epsilon_{\lambda'}(d')\le \epsilon_\lambda(d)-G+B^U+B^\rho
 +\bar c\,\Omega+R_{\lambda'}(d')-R_\lambda(d').
\tag{7}
$$

这说明单纯增加幂次可能使网络来不及跟踪新的最优几何。代码限制每个窗口的幂次变化比例，未假设 Adam 全局收敛。式 (7) 对一条不断更换训练批次的轨迹不能直接按批相加来界定总体差距，Adam 的一般收敛条件也不能省略，见 [On the Convergence of Adam and Beyond](https://arxiv.org/abs/1904.09237)。

## 4　由前述界得到在线反馈规则

以下是可执行的选择原则。**精确最小化的对象是冻结最近输出位移后，几何项与边曲率项的联合上界。** 未来位移、梯度方向 $G$、目标切换代价和剩余表示差距可能随候选幂次变化，不能据此宣称选到了全局最优超参数。

1. 令 $m=1,K=2$。在同一批次上记录更新前后两组距离。用更新后输出计算式 (2) 的尾项。若正部超过 $10^{-10}$，则令 $K\leftarrow 2K$，并立即令 $m\leftarrow\max(m,\log_2 K)$。两者均应用于下一次更新。价格调整只增不减，防止近期未抽到的尾边立即失去保护，但极端批次也可能永久抬高上限。
2. 联动约束 $r\le2$ 的一个解释是要求 $2\bar v(1-1/r)\le\bar v$，避免几何上界中的尺度代价大于当前平均距离。2 是本实现选择的容忍度。若固定很小的 $m$ 而大幅提高 $K$，边长可能先变得极大，后续 Adam 难以恢复。
3. 每 $H=100$ 步记录一次幂次决策。使用窗口末尾的当前 $m_0,K$，令 $M=\min(\sqrt2m_0,m_{\max})$，在过去实际测到的位移上计算

$$
A=\mathrm{mean}_{t}(\bar c_t+2\bar v'_t\log K),\qquad
B=\frac12\sum_{t=1}^H\mathbb E_{\nu_t}
 c(\delta z_t)^2\min\{x_t^{M-1},K^{1-1/M}\}.
$$

$A$ 取一个窗口的平均尺度，$B$ 取这一窗口内累计曲率代价的系数。这个权衡把一个窗口作为跟踪时长。对固定运动序列，式 (2) 和式 (6) 给出的代理准则为

$$
 \mathcal P(m)=A/m+B m,\qquad
 m_{\rm new}=\Pi_{[\max(1,m_0/\sqrt2,\log_2 K),\,M]}
 \sqrt{A/B},\qquad p_{\rm new}=1+m_{\rm new}.
\tag{8}
$$

当 $B=0$ 取区间上端。二阶导数 $2A/m^3>0$，故投影解是这个准则的唯一最小点。若所有边位移放大一倍，且局部曲率系数和尺度近似不变，未投影的 $m$ 减半。训练后期位移下降时允许提高幂次。若位移下降源于网络停滞，这项规则也可能误判。因此需联合观察 $G$、真实收益与距离尺度。更新比例、窗口长度、初值、阈值均为设计选择，未从最优动作反推。

实现采用 $m_{\max}=1/\sqrt{\epsilon_{32}}\approx2896.3$，$K_{\max}=1/\epsilon_{32}=8388608$，其中 $\epsilon_{32}$ 为 float32 机器精度。上限是数值保护措施，不构成最优性或全网梯度有限保证。每步增加一次同批前向，无额外反向。缓存两个标量向量，存储量 $O(H\,\text{batch size})$。在 256 批量、100 步、双精度缓存下约 0.39 MiB。

## 5　控制器自身的稳定性

式 (8) 使用上一个窗口的运动预测下一窗口。观察到训练中段幂次反复跳变后，增加了独立的[阻尼实验](../../experiments/qrl_power_adaptive/damped.py)。令 $y=\log m$，$F(y)=(\log A(y)-\log B(y))/2$。在固定 $K$、局部平稳、约束未激活，且能用单变量可微响应近似窗口行为时，直接反馈映射在不动点处导数为 $\xi=F'(y^*)$。若 $\xi<-1$，微小误差会交替放大，限幅可能把它变成两点振荡。

采用 $y_{\rm next}=y+\alpha(F(y)-y)$，局部导数变为 $1-\alpha(1-\xi)$。当 $\xi<1$ 且 $0<\alpha<2/(1-\xi)$ 时局部收缩。若 $\xi<0$ 已知，取 $\alpha=1/(1-\xi)$ 可抵消一阶误差。实际用相邻窗口的割线估计负斜率幅度，不需要额外反向计算。

取 $h=\log(\sqrt2)$，$a_0=0$。只有两窗口末的 $K$ 相同且 $|\Delta y|>10^{-10}$ 时更新

$$
 \omega=\min(1,(\Delta y/h)^2),\qquad
 a\leftarrow(1-\omega)a+\omega[-\Delta F/\Delta y]_+,\qquad
 \alpha=(1+a)^{-1}.
$$

对 $\alpha(F-y)$ 限幅到 $[-h,h]$，再施加相同半径和数值约束。小变化时降低割线权重，避免除以近零的差值。这个局部分析不包含 Adam 的全部内部记忆、非平稳抽样及同时变化的 $K$，不能推断全局稳定性。阻尼组仅在图实验中测试。

## 6　抽样层面的必要限制

若一个方向的梯度只有在事件 $A$ 出现时才非零，则 Cauchy–Schwarz 给出

$$
 \frac{|\mathbb E g|}{\sqrt{\mathbb E g^2}}\le\sqrt{\Pr(A)}.
$$

增大稀有事件的价格无法突破这个标准化信号界。它是总体矩的不等式，不能直接等同于带动量、有限历史和数值稳定项的 Adam 更新。对于 $3\times10^{-5}$ 的概率和批量 256，单批出现概率约为 0.765%，一万步期望约 76.5 个批次。

若日志中第 $i$ 行的边梯度为 $u_i\nabla_\theta d_i$，在冻结的预条件矩阵 $P$ 下，使重要性估计的二阶矩最小的抽样概率正比于 $\nu_i u_i\|P\nabla d_i\|$。忽略后面难算的范数，取

$$
 q_i=\tfrac12\nu_i+\tfrac12\frac{\nu_i u_i}{\sum_j\nu_j u_j},\qquad w_i=\nu_i/q_i .
$$

总价格为零时回退到原采样。抽样与权重停止梯度，$w_i\le2$，$w_i u_i\le 2\mathbb E_\nu u$，且条件期望梯度不变。即使价格过期，当使用同一过期提议分布的正确权重时仍然无偏，但对**当前**价格的第二个上界会失效。无偏的是损失梯度，不是 Adam 的非线性参数步。在线控制器对重要性权重另作批内归一化，其统计量是代理估计。每步精确刷新需扫描全日志，这是单独的机制实验。真实 PointMaze 只使用普通批次。
