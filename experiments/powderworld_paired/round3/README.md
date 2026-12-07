# Powderworld 第三轮小图多种子复跑

小图沿用第二轮的线性推远，比较方案 B 与达预算平方。新增自然分叉使用官方 play 日志的逐边频数。[实验配置](config.json) · [实验报告](../../../results/powderworld_round3_20261205/report.md)

## 从仓库根目录运行

```bash
OG=experiments/ogbench_official_qrl
if [ ! -x "$OG/.venv/bin/python" ]; then
  OG=../quasimetric-rl-topology-improvements/experiments/ogbench_official_qrl
fi
export OGBENCH_ROOT="$OG/vendor/ogbench"
P="$OG/.venv/bin/python"
E=experiments/powderworld_paired/run.py
R=results/powderworld_round3_small_replay
C=experiments/powderworld_paired/round3/config.json
"$P" "$E" round3 index --config "$C" --out "$R"
"$P" "$E" round3 select --out "$R"
"$P" "$E" round3 small-run --out "$R" --workers 2
"$P" "$E" round3 verify --out "$R"
```

可用仓库的 `bash experiments/ogbench_official_qrl/setup.sh` 准备固定提交与 Python 环境。`index --archive /path/to/powderworld-easy-play-v0.npz` 可复用本地完整 NPZ。首次运行分块解压单份 uint8 观测，建立内存映射及全日志边索引，供自然分叉筛选和计数。预留约 8 GiB 空间用于数据、模型与评估。选择器及种子 0 复用仓库中的第二轮归档。[第二轮归档](../../../results/powderworld_round2_20261205/report.md)

若新检出只有第二轮文字报告，可用第二轮入口的 `run --config experiments/powderworld_paired/round2.json --phase initial` 在独立目录重建全部 2,048 步读数，`--play-data` 可指向完整训练 NPZ。然后在新一轮配置副本中把 `round2` 设为该目录，并在首次运行时传入 `--config`。之后各命令自动读取输出目录中的冻结配置。[第二轮复跑说明](../ROUND2.md)

## 小图分叉、留出与检查点

自定义图和第 358 回合沿用第二轮图、频率和 4,096 批查询序列。种子 0 直接读归档，种子 1、2、3 的 B 及达预算平方训练到共同的 2,048 步。达预算平方在自定义布局有两套镜像，B 使用 A 高频。新增图在 0、1、2、3 四个种子下各训练两种方法。批次序列对同图所有种子和方法固定。每组保存 768、2,048 步的参数、Adam、游标和原始/交付距离。

自然图仅依据日志和模拟器筛选。在看到新增图模型读数之前冻结成员、逐边支持、频数和拆分。第二轮第 358 回合沿用其连续 plant 前缀计数。新增图的每条原生边按完整训练数据上相同三元组的实际次数计权。两后继到同一目标的查询成组留出，训练同时过滤均匀和固定最终目标的 critic 查询，保留全部原生边和原 AWR 目标分布。可以从记录的模拟器和拆分种子逐字节重建像素、内部世界、两条日志续程和批次。[自然后缀规则](natural_extension.json)

```bash
"$P" "$E" round3 small-run --out "$R" --suite existing --case delayed --case play --target 4096 --workers 2
"$P" "$E" round3 report --out "$R"
```

上述 4,096 步命令供后续诊断使用，本轮小图主对照只取 2,048 步。报告由已保存的小图读数重建。逐项数据表、冻结分叉清单、检查点和核验记录由复跑生成。`verify` 逐个加载 160 个小图里程碑，检验 4 个初始化、达预算风险、恢复的 Adam、交付距离、留出查询与公共后继。
