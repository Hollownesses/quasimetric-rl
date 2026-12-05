# Powderworld-easy 第二轮

五张图均从固定提交的官方模拟器重放，沿用第一轮的像素 IQE、离散 AWR、线性推远、种子 0、Adam 学习率 0.0003 和可达查询规则。四个自定义布局各有七组，第五张官方图有五组。[实验报告](../../results/powderworld_round2_20261205/report.md) · [实验配置](round2.json) · [冻结输入与依赖](../../results/powderworld_round2_20261205/round2_manifest.json)

## 从仓库根目录复跑

```bash
OG=experiments/ogbench_official_qrl
if [ ! -x "$OG/.venv/bin/python" ]; then
  OG=../quasimetric-rl-topology-improvements/experiments/ogbench_official_qrl
fi
export OGBENCH_ROOT="$OG/vendor/ogbench"
P="$OG/.venv/bin/python"
E=experiments/powderworld_paired
R=results/powderworld_round2_replay
TAIL=results/powderworld_round2_20261205/source/play-tail.bin
"$P" "$E/run.py" smoke --config "$E/round2.json" --out "$R" --play-data "$TAIL"
"$P" "$E/run.py" run --config "$E/round2.json" --out "$R"
"$P" "$E/run.py" verify --out "$R"
```

新机器可用 `bash experiments/ogbench_official_qrl/setup.sh` 准备对应的 Python 与 OGBench。上例可离线重放归档尾部的原始动作。也可以把 `--play-data` 指向完整训练 NPZ。省略这个选项时，首次构图会向官方地址请求最后 819,200 字节。入口校验该段的 SHA-256 和两个成员的 ZIP CRC。终止标记划分回合，训练只加载保存好的小图、实际边计数和查询索引。[官方训练文件](https://rail.eecs.berkeley.edu/datasets/ogbench/powderworld-easy-play-v0.npz)

按阶段运行可将第二条训练命令拆成 `--phase initial` 和 `--phase continuation`。前者让全部 33 组达到 2,048 步，后者从保存的模型和 Adam 接续指定的 19 组。每图的 4,096 步批次序列在构图后一次生成。检查点中的 cursor 同时表示已完成的更新数和下一批次的零起始索引。相同配置重启会跳过完成的组并从已保存的里程碑恢复。

独立训练组可用 `--workers` 并行。按布局恢复可额外指定 `--case play` 等布局名，多个进程对同一组的读写由锁串行化。全量运行负责汇总全图结果。

也可直接将这次交付的 `round2_manifest.json` 传给 `--config`，复用其中已解析的全部训练参数、布局及归档哈希。

`"$P" "$E/run.py" report --out "$R"` 从已有终点重建表格和曲线。`verify` 重新构图，独立重算官方逐边频数，加载每个模型、Adam 与游标，并逐项核对保存的读数、续训父检查点与报告。

## 达预算平方

令原始 IQE 的边距离为 dₑ，训练的边频率为 pₑ，每次更新在全边集解

$$\sum_e p_e[sd_e-1]_+^2=0.05.$$

若有正距离边，根唯一。在最大距离边 i 给出的区间 $[1/d_i,(1+\sqrt{0.05/p_i})/d_i]$ 上二分求正根。令 $x_e=[sd_e-1]_+$，固定 p 与预算时，倍率关于原始边距离的导数为

$$\frac{\partial s}{\partial d_e}=-\frac{s p_e x_e}{\sum_j p_j x_j d_j}.$$

线性推远、交付距离和离散 AWR 的优势都使用 s·d。AWR 与 critic 参数的梯度隔离。烟测将实际训练损失的梯度与独立双精度求根的中心差分比较，并逐步检查真实像素图的交付风险和检查点续接。[烟测记录](../../results/powderworld_round2_20261205/smoke.json)

## 读数与晋级

- 三个正式读数为 768、2,048、4,096 步。后者包含四图的 A、B、达预算平方两种镜像，以及官方图的 A、B、达预算平方。主指标使用原生步和交付距离。单步均值对齐使用全部不同边的算术均值，CSV 同时提供按 p 加权的尺度对照。
- 自定义图的严格偏好翻转要求两次实测的等成本分差跨过 ±0.25 步，进出并列分列。三种单镜像方法的第二套实测栏为空。每图的 +3 误差对重画相对两个补画动作分别计算。
- 第五图仅考察自然频数下的 24/24 分叉。支持是第 485、173 回合各前两笔和第 358 回合前十笔的去重原生边。所有回合的连续 plant 前缀决定这些边的频数。重放核验保留日志中的空转边，并另行模拟两侧跳过空转的最短续程。
- 多种子晋级按四个自定义图等权比较。每图的主比较以两套达预算平方的 MAE 均值为参照，同时列出 B 胜过两套镜像各自的结果。要求至少三图距离获胜且四图的两项重画差均为正。官方图另计等成本分差和距离误差。
