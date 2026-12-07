# Powderworld 第三轮复跑

公开试跑使用完整训练归档，比较官方 QRL 与精确逐边铰链的策略成功率。小图实验另用第二轮的线性推远，比较 B 与达预算平方。两部分各有独立模型、训练数据与读数。[冻结配置](config.json) · [汇总报告](../../../results/powderworld_round3_20261205/report.md)

## 从仓库根目录运行

```bash
OG=experiments/ogbench_official_qrl
if [ ! -x "$OG/.venv/bin/python" ]; then
  OG=../quasimetric-rl-topology-improvements/experiments/ogbench_official_qrl
fi
export OGBENCH_ROOT="$OG/vendor/ogbench"
P="$OG/.venv/bin/python"
E=experiments/powderworld_paired/run.py
R=results/powderworld_round3_replay
C=experiments/powderworld_paired/round3/config.json
"$P" "$E" round3 index --config "$C" --out "$R"
"$P" "$E" round3 public-smoke --out "$R"
"$P" "$E" round3 public-launch --out "$R"
"$P" "$E" round3 select --out "$R"
"$P" "$E" round3 small-run --out "$R" --workers 2
"$P" "$E" round3 verify --out "$R"
```

可用仓库的 `bash experiments/ogbench_official_qrl/setup.sh` 准备固定提交与 Python 环境。`index --archive /path/to/powderworld-easy-play-v0.npz` 可复用本地完整 NPZ。首次运行分块解压单份 uint8 观测，建立内存映射及全日志边索引。预留约 8 GiB 空间用于数据、模型与评估。选择器及种子 0 复用仓库中的第二轮归档。[第二轮归档](../../../results/powderworld_round2_20261205/report.md)

若新检出只有第二轮文字报告，可用第二轮入口的 `run --config experiments/powderworld_paired/round2.json --phase initial` 在独立目录重建全部 2,048 步读数，`--play-data` 可指向完整训练 NPZ。然后在新一轮配置副本中把 `round2` 设为该目录，并在首次运行时传入 `--config`。之后各命令自动读取输出目录中的冻结配置。[第二轮复跑说明](../ROUND2.md)

## 官方试跑与续训

`public-launch` 启动独立的本地训练进程，日志写入结果目录的 `public/trainer.log`。macOS 训练期间使用 caffeinate 防止空闲休眠。需要前台运行时使用 `public-run`。两种入口都从最近的共同检查点恢复，默认共同终点是 100,000 步。可以用 `public-status` 查看游标、耗时与两种方法最近一批训练指标。

切换计算实现时，从已经保存的共同检查点使用 `public-launch --critic-encoding shared --expect-cursor 7000`。两个模型共用同一选择。最近的检查点记录实际使用的实现，后续省略该选项会沿用它。用 `--critic-encoding original` 可在最新共同检查点恢复原实现。每次切换前固定保留一份 `public/checkpoints/before_*.msgpack`，切换后最初三次 50 步读数也保存检查点。若要重放全程原实现，在另一个结果目录用切换前的备份作为 `public/checkpoints/latest.msgpack`。切换位置和源文件摘要保存在 `public/encoding_switches/`。

两组共享一次官方 GCDataset 抽样，包含随机 critic 目标和同轨迹 actor 目标。每条边由完整像素、原生动作和后继像素确定。按每条有效记录均匀抽样时，抽到边 e 的概率为 qₑ=cₑ/N。B 的批次罚项为 `2 * mean(relu(d - 1) / q)`。两组均调用官方 softplus 推远和离散 AWR。原版 QRL 按 eps=0.05 的平均平方超限预算更新乘子。完整超参数、归档 SHA-256、边索引和初始化指纹保存在 `public/manifest.json`。[上游配置](https://github.com/seohongpark/ogbench/blob/a977253ce5b88434f4e4f531c50047cc95993a51/impls/hyperparameters.sh#L1073-L1074)

训练器在早期第 8、32、128 步和此后每 1,000 步原子更新 `public/checkpoints/latest.msgpack`。第 10,000、50,000、100,000 步另保留定名模型。每个共同检查点包含两个模型、两个 Adam、各自 JAX RNG、训练采样器的 MT19937 状态、下一批游标和迄今所有记录及目标索引的滚动 SHA-256。10,000 步时记录最近 1,000 对共同更新的实测速率。`public-check` 可在后台训练时独立复核日志、采样与模型，保存本次复核游标的固定快照。

50,000 和 100,000 步各自动执行两组 × 五任务 × 十回合。评估结果位于 `public/evaluation/<步数>/`，其中 `episodes.csv` 保存每回合种子、初始像素与目标指纹、成功、原生步数和结束方式。`tasks.csv`、`paired.json` 分别记录任务成功率及五任务等权差值。若 B 落后，`critic_awr_audit.json` 记录 16 个固定审计批次的局部罚项、critic 梯度范数、优势、AWR 权重与饱和比例。评估过程与训练的 NumPy 流隔离，逐回合文件支持重启。`public-eval --target` 可读取定名检查点，也可用 `--checkpoint` 指定一个已保存的共同检查点。

在新结果目录完成 `index` 后，可按本次评估顺序分段复跑。到 7,000 步时从原始编码切换到共享编码，附加评估使用 10,000 和 31,000 步的共同模型。

```bash
"$P" "$E" round3 public-run --out "$R" --target 7000
"$P" "$E" round3 public-run --out "$R" --target 10000 --critic-encoding shared --expect-cursor 7000
"$P" "$E" round3 public-eval --out "$R" --target 10000
"$P" "$E" round3 public-run --out "$R" --target 31000
"$P" "$E" round3 public-eval --out "$R" --target 31000 --checkpoint "$R/public/checkpoints/latest.msgpack"
"$P" "$E" round3 public-run --out "$R" --target 50000
"$P" "$E" round3 public-check --out "$R"
```

`report` 从 `public/timings/` 和已完成的配对评估重画全量训练曲线，历史归档的 `early_eval_10000/` 和 `early_eval_31000/` 也会纳入汇总。训练指标是每个千步位置的一批样本。历史试跑最后一条日志在 53,900 步，最新共同检查点在 53,000 步，最后一次完整评估在 50,000 步。[全量训练结果](../../../results/powderworld_round3_20261205/report.md)

500,000 步是后续正式预算。显式使用 `public-run --target 500000` 可从已存 Adam 和采样游标接续，并在正式终点按官方每任务 50 回合评估。公开试跑的自动入口止于 100,000。[公开试跑配置](config.json)

## 小图分叉、留出与检查点

自定义图和第 358 回合沿用第二轮图、频率和 4,096 批查询序列。种子 0 直接读归档，种子 1、2、3 的 B 及达预算平方训练到共同的 2,048 步。达预算平方在自定义布局有两套镜像，B 使用 A 高频。新增图在 0、1、2、3 四个种子下各训练两种方法。批次序列对同图所有种子和方法固定。每组保存 768、2,048 步的参数、Adam、游标和原始/交付距离。

自然图仅依据日志和模拟器筛选。在看到新增图模型读数之前冻结成员、逐边支持、频数和拆分。第二轮第 358 回合沿用其连续 plant 前缀计数。新增图的每条原生边按完整训练数据上相同三元组的实际次数计权。两后继到同一目标的查询成组留出，训练同时过滤均匀和固定最终目标的 critic 查询，保留全部原生边和原 AWR 目标分布。可以从记录的模拟器和拆分种子逐字节重建像素、内部世界、两条日志续程和批次。[自然后缀规则](natural_extension.json) · [冻结分叉与留出查询](../../../results/powderworld_round3_20261205/small/selection.json)

```bash
"$P" "$E" round3 small-run --out "$R" --suite existing --case delayed --case play --target 4096 --workers 2
"$P" "$E" round3 report --out "$R"
```

上述 4,096 步命令供后续诊断使用，本轮小图主对照只取 2,048 步。报告可随时从已经落盘的模型读数与官方评估重建。`verify` 逐个加载 160 个小图里程碑，检验 4 个初始化、达预算风险、恢复的 Adam、交付距离、留出查询与公共后继，另对完整官方日志和正在运行的共同检查点做独立核验。
