"""Recompute metrics from final distances, the fixed edge set and independent simulator replay."""
import csv
import io
import json

import numpy as np

from fixture import digest, edge_weights, replay, verify_fixture
from training import LABELS, METHODS, initialize, schedule, training_weights, tree_digest


def preference(gap, tol):
    if abs(gap) <= tol:
        return "并列"
    return "补 A" if gap > 0 else "补 B"


def csv_text(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def measurements(out, graph, truth, cfg, config):
    rows, long_rows, diagnostics = [], [], []
    succ = truth["successors"]
    actions = truth["actions"]
    long_s, long_g, long_ref = np.array(truth["long_pairs"]).T
    signature = {k: config[k] for k in ("steps", "init_sha256", "optimizer_init_sha256", "batches_sha256", "graph_sha256")}
    for method in METHODS:
        for mirror in ("a", "b"):
            tag = f"{method}_{mirror}"
            with np.load(out / "endpoints" / f"{tag}.npz") as f:
                record = json.loads(str(f["metadata"]))
                raw, delivered, scale, lam, probs = (f[k] for k in ("raw", "delivered", "scale", "lam", "actor_probs"))
            if (record["signature"] != signature or record["method"] != method or record["mirror"] != mirror
                    or record["adam_steps"] != config["steps"]):
                raise ValueError(f"Unpaired or incomplete endpoint {tag}")
            if not all(np.isfinite(a).all() for a in (raw, delivered, scale, lam, probs)):
                raise ValueError(f"Nonfinite endpoint {tag}")
            if raw.shape != (len(graph.pixels),)*2 or probs.shape != (len(truth["goals"]), truth["action_count"]):
                raise ValueError(f"Unexpected endpoint dimensions for {tag}")
            np.testing.assert_allclose(np.diag(raw), 0, atol=1e-5)
            np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-5)
            if raw.min() < -1e-5 or np.max(raw[:, None, :] - raw[:, :, None] - raw[None, :, :]) > 2e-4:
                raise ValueError(f"Invalid IQE distance field in {tag}")
            src, _, dst = graph.edges.T
            x = np.maximum(raw[src, dst].astype(np.float64)-1, 0)
            expected_scale = {"squared": 1.0, "max": 1+x.max(), "A": 1+np.linalg.norm(x), "B": 1.0}[method]
            np.testing.assert_allclose(scale, expected_scale, rtol=2e-6)
            np.testing.assert_allclose(delivered, raw/expected_scale, rtol=3e-6, atol=1e-6)
            if method in ("max", "A") and np.max(delivered[src, dst]) > 1.00001:
                raise ValueError(f"Delivered edge exceeds the unit bound in {tag}")
            long_est = delivered[long_s, long_g].astype(float)
            long_mae = float(np.mean(np.abs(long_est-long_ref)))
            for s, g, ref, est in zip(long_s, long_g, long_ref, long_est):
                long_rows.append(dict(method=method, frequent=mirror, source=s, goal=g,
                                      true_steps=ref, distance=est, abs_error=abs(est-ref)))
            p, _ = training_weights(graph, cfg, mirror)
            diagnostics.append(dict(method=method, frequent=mirror, adam_steps=record["adam_steps"],
                                    multiplier=float(lam) if method == "squared" else "",
                                    scale=float(scale), weighted_mean_squared_excess=float(p @ x**2),
                                    max_excess=float(x.max()), l2_excess=float(np.linalg.norm(x)),
                                    sum_excess=float(x.sum()), max_delivered_edge=float(delivered[src, dst].max()),
                                    critic_sha256=record["critic_sha256"], actor_sha256=record["actor_sha256"],
                                    delivered_matrix_sha256=digest(delivered),
                                    seconds=record["timing"]["total_s"]))
            for k, (horizon, goal) in enumerate(truth["goals"].items()):
                predictions = delivered[succ, goal["node"]].astype(float)
                d_a, d_b, d_r = predictions
                ref = np.array(goal["remaining"])
                equal_gap, ra, rb = d_b-d_a, d_r-d_a, d_r-d_b
                ra_error = ra - (ref[2]-ref[0])
                rb_error = rb - (ref[2]-ref[1])
                pa, pb, pr = probs[k, actions]
                rows.append(dict(method=method, frequent=mirror, horizon=horizon,
                                 true_a=ref[0], true_b=ref[1], true_redraw=ref[2],
                                 d_a=d_a, d_b=d_b, d_redraw=d_r,
                                 q_a=1+d_a, q_b=1+d_b, q_redraw=1+d_r,
                                 b_minus_a=equal_gap, abs_b_minus_a=abs(equal_gap),
                                 preference=preference(equal_gap, cfg["tie_tolerance_steps"]),
                                 redraw_minus_a=ra, redraw_minus_b=rb,
                                 redraw_a_error=ra_error, redraw_b_error=rb_error,
                                 redraw_a_abs_error=abs(ra_error), redraw_b_abs_error=abs(rb_error),
                                 fork_successor_mae=float(np.mean(np.abs(predictions-ref))),
                                 long_mae=long_mae, actor_prob_a=float(pa), actor_prob_b=float(pb),
                                 actor_prob_redraw=float(pr)))
    paired = []
    for method in METHODS:
        for goal in truth["goals"]:
            before, after = [r for r in rows if r["method"] == method and r["horizon"] == goal]
            a, b = before["preference"], after["preference"]
            paired.append(dict(method=method, horizon=goal, a_frequent_gap=before["b_minus_a"],
                               b_frequent_gap=after["b_minus_a"], signed_change=after["b_minus_a"]-before["b_minus_a"],
                               a_frequent_preference=a, b_frequent_preference=b,
                               strict_flip={a, b} == {"补 A", "补 B"}, tie_transition=(a == "并列") != (b == "并列")))
        if method != "squared":
            left, right = [d for d in diagnostics if d["method"] == method]
            if any(left[k] != right[k] for k in ("critic_sha256", "delivered_matrix_sha256")):
                raise ValueError(f"The frequency-independent {method} critics diverged")
    return rows, paired, long_rows, diagnostics


def weight_rows(graph, cfg):
    raw = [edge_weights(graph, cfg, m) for m in ("a", "b")]
    (pa, aa), (pb, ab) = [training_weights(graph, cfg, m) for m in ("a", "b")]
    sources = np.unique(graph.edges[:, 0])
    for s in sources:
        mask = graph.edges[:, 0] == s
        np.testing.assert_allclose([aa[mask].sum(), ab[mask].sum()], 1/len(sources), atol=1e-7)
    return [dict(source=s, action=act, successor=t, group=group, a_frequent_weight=raw[0][i],
                 b_frequent_weight=raw[1][i], a_frequent_critic_p=pa[i], b_frequent_critic_p=pb[i],
                 a_frequent_awr_p=aa[i], b_frequent_awr_p=ab[i])
            for i, ((s, act, t), group) in enumerate(zip(graph.edges, graph.groups))]


def report(cfg, config, truth, rows, paired, diagnostics, smoke):
    counts = truth["counts"]
    tol = cfg["tie_tolerance_steps"]
    stable = sum(all(r["preference"] == "并列" for r in rows if r["method"] == m) for m in METHODS[1:])
    flips = sum(r["strict_flip"] for r in paired if r["method"] == "squared")
    lines = ["# Powderworld-easy 的 plant 分叉配对实验", "",
             f"在预设的 {tol} 步容差下，三种改进中有 {stable} 种在短、中、长程目标的两套频率下都给两个补画动作判为并列。"
             f"平方对照在三个目标中有 {flips} 个出现严格偏好翻转。", "",
             f"同一原生状态下，三个 y 动作 {truth['actions']} 分别补 A、补 B 和重画。"
             f"长程目标的真实后继距离为 {truth['goals']['long']['remaining']} 步。"
             f"每组训练 {config['steps']} 次，以下均取最后一次 Adam 更新后的交付距离。", "",
             "## 长程分叉", "",
             "评分为 1 加后继到目标的交付距离，越小越好。等成本分差取 B 减 A，正值偏好 A。"
             "重画减补画的真值均为 +3。每个结果和误差的单位均为原生环境步。", "",
             "| 方法 | 高频路线 | B−A | ｜B−A｜ | 重画−A | 绝对误差 | 重画−B | 绝对误差 | 三后继 MAE | 长程 MAE |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        if r["horizon"] == "long":
            lines.append(f"| {LABELS[r['method']]} | {r['frequent'].upper()} | {r['b_minus_a']:+.3f} | "
                         f"{r['abs_b_minus_a']:.3f} | {r['redraw_minus_a']:+.3f} | {r['redraw_a_abs_error']:.3f} | "
                         f"{r['redraw_minus_b']:+.3f} | {r['redraw_b_abs_error']:.3f} | "
                         f"{r['fork_successor_mae']:.3f} | {r['long_mae']:.3f} |")
    lines.extend(["", f"长程 MAE 对图中所有可达、两端均处于选材料阶段、真实距离至少 {cfg['long_min_native_steps']} 步的"
                  f" {counts['long_pairs']} 个不同有序点对等权平均。三后继 MAE 单独对 21、21、24 三项取平均。"
                  "这两组点对都属于本次诊断的训练查询支持。", "",
                  "## 交换频率后的偏好", "",
                  f"绝对分差 ≤ {tol} 步计为并列。只有从严格偏好 A 变到严格偏好 B 或反向变化才计翻转。"
                  "每一格从左到右依次为 A 高频、B 高频。三个目标共用同一分叉与后继。", "",
                  "| 方法 | 短程 3/3/6 | 中程 12/12/15 | 长程 21/21/24 | 严格翻转数 / 3 | 进出并列数 / 3 |",
                  "|---|---|---|---|---:|---:|"])
    for method in METHODS:
        subset = [p for p in paired if p["method"] == method]
        switches = [r["a_frequent_preference"]+" → "+r["b_frequent_preference"] for r in subset]
        lines.append(f"| {LABELS[method]} | "+" | ".join(switches)+
                     f" | {sum(r['strict_flip'] for r in subset)}/3 | {sum(r['tie_transition'] for r in subset)}/3 |")
    lines.extend(["", "## 真实动作差和距离精度", "",
                  "下表对两套镜像等权汇总。重画差的平均绝对误差对两个补画动作和两套镜像共四项取平均。", "",
                  "| 方法 | 长程落入并列 / 2 | 长程两种重画差均为正 / 2 | 重画差平均绝对误差 | 平均长程 MAE |",
                  "|---|---:|---:|---:|---:|"])
    gap_errors, mean_maes = {}, {}
    for method in METHODS:
        rr = [r for r in rows if r["method"] == method and r["horizon"] == "long"]
        gap_err = np.mean([[r["redraw_a_abs_error"], r["redraw_b_abs_error"]] for r in rr])
        mae = np.mean([r["long_mae"] for r in rr])
        gap_errors[method], mean_maes[method] = gap_err, mae
        lines.append(f"| {LABELS[method]} | {sum(r['preference']=='并列' for r in rr)}/2 | "
                     f"{sum(r['redraw_minus_a']>0 and r['redraw_minus_b']>0 for r in rr)}/2 | {gap_err:.3f} | {mae:.3f} |")
    best_gap, best_mae = min(gap_errors, key=gap_errors.get), min(mean_maes, key=mean_maes.get)
    left, right = [d for d in diagnostics if d["method"] == "squared"]
    lines.extend(["", f"{LABELS[best_gap]} 的重画差最接近 +3，平均绝对误差 {gap_errors[best_gap]:.3f} 步。"
                  f"{LABELS[best_mae]} 的平均长程 MAE 最小，为 {mean_maes[best_mae]:.3f} 步。"
                  f"平方对照的两个终点平方风险分别为 {left['weighted_mean_squared_excess']:.3f} 和 "
                  f"{right['weighted_mean_squared_excess']:.3f}，预算为 {cfg['squared_budget']}，"
                  f"对应乘子为 {left['multiplier']:.3f} 和 {right['multiplier']:.3f}。"
                  "这个固定步数比较同时反映各目标的有限步求解误差。", "",
                  "最大值法、A、B 的每对镜像得到了逐参数相同的 critic。三者的全边目标与查询均不依赖边频率，"
                  "AWR 的优势也与 critic 梯度隔离，因此在共同初始化和更新顺序下可以预期这一结果。"
                  "频率敏感性由镜像比较衡量，剩余的等成本偏好由表中的绝对分差衡量。"
                  "一个像素布局、一次网络初始化和有限步训练只支持这个分叉上的判断。", "",
                  "## 离散 AWR 在长程分叉的动作概率", "",
                  "actor 的训练似然按演示动作的条件频率加权。下表取八个原生动作 softmax 中两个补画动作的概率。", "",
                  "| 方法 | A 高频时 P(补 A) | A 高频时 P(补 B) | B 高频时 P(补 A) | B 高频时 P(补 B) |",
                  "|---|---:|---:|---:|---:|"])
    for method in METHODS:
        left, right = [r for r in rows if r["method"] == method and r["horizon"] == "long"]
        lines.append(f"| {LABELS[method]} | {left['actor_prob_a']:.3f} | {left['actor_prob_b']:.3f} | "
                     f"{right['actor_prob_a']:.3f} | {right['actor_prob_b']:.3f} |")
    lines.extend(["", "## 数据、真值和训练", "",
                  f"- 官方 OGBench 版本为 `{config['ogbench_commit']}`。以 `{cfg['env_id']}` 的 "
                  "`data_collection` 模式生成微型数据。输入是原生 32×32×6 像素，目标为画面和画笔阶段精确匹配。",
                  f"- 初始画好 {cfg['painted']}，再选 plant 和 x={cfg['fill_a'][0]}。原生动作 {truth['actions'][0]}、"
                  f"{truth['actions'][1]}、{truth['actions'][2]} 分别补一个缺格、补另一个缺格、重画已有格。"
                  "两条补画路线按相反顺序补齐两格，再走六笔公共后缀。重画回到同一画面、等待选材料的状态。",
                  f"- 每个模拟器 step 成本为 1，选材料、选 x、选 y 共 3 步。在 easy 的可选元素下，"
                  "新增 plant 必须用画笔，4×4 画笔每次最多填一个不重叠格。从等待选材料的状态起，缺 k 格至少需要 3k 步。"
                  f"种子 {cfg['replay_seed']} 和 {cfg['verification_seed']} 的重放对每一步的像素、内部世界、选笔状态和终点完全一致。"
                  "达到这个下界的后缀及原生边图 BFS 独立核验了参考成本。",
                  f"- 图含 {counts['states']} 个状态、{counts['edges']} 条不同的原生动作边和 {counts['queries']} 个可达非对角查询。"
                  f"每次推远抽 {cfg['query_batch_uniform']} 个均匀可达点对和 {cfg['query_batch_final_goal']} 个终点固定为长程目标的均匀可达点对。"
                  "抽取仅依赖可达性。所有组复用已保存的查询索引和 AWR 目标序列。训练使用像素、动作、边与可达点对，"
                  "参考距离和动作差仅用于核验与评估。",
                  f"- 复用官方 `{cfg['encoder']}`、`GCIQEValue` 和 `GCDiscreteActor`。小规模 IQE 潜变量宽度 {cfg['latent_dim']}，"
                  f"critic 与 actor 的 MLP 均为 {cfg['hidden_dims']}，共同网络种子 {cfg['network_seed']}，"
                  f"学习率 {cfg['learning_rate']}。用官方 `QRLAgent.actor_loss` 计算离散 AWR，温度系数 {cfg['awr_alpha']}，权重上限 100。",
                  f"- 仅交换路线独有边的显式权重 {cfg['route_weights']['frequent']} 和 {cfg['route_weights']['rare']}。"
                  f"其余边权重为 {cfg['route_weights']['common']}，两套总权重均为 {truth['weight_total']}。"
                  "推远从固定查询取均值。每次更新用当前像素编码器对全部不同边各算一次超限量 x=max(d−1,0)。", "",
                  "| 方法 | 最小化的 critic 目标（Φ 为原始查询距离均值） | 交付距离 | 路线权重进入的训练项 |",
                  "|---|---|---|---|",
                  f"| 原平方松弛 + 线性推远 | −Φ + λ Σpₑxₑ²，乘子按预算 {cfg['squared_budget']} 做对偶更新 | d | 平方风险、乘子更新、AWR 条件动作权重 |",
                  f"| 最大值法 | −Φ + {cfg['max_lambda']:g} (max xₑ)² | d/(1+max xₑ) | AWR 条件动作权重 |",
                  "| 方案 A | −Φ/(1+√Σxₑ²)，分母反传 | d/(1+√Σxₑ²) | AWR 条件动作权重 |",
                  "| 方案 B | −Φ + 2Σxₑ | d | AWR 条件动作权重 |", "",
                  "AWR 在每个源状态抽一个所有已观测后继都能到达的目标，再对该源的动作按 wₑ/Σ出边w 加权。"
                  "每个源状态总质量相同，因此两套镜像逐步使用相同的 (s,g) 及其边际权重。"
                  "AWR 使用当前交付距离的 d̂(s,g)−d̂(s′,g) 计算优势。结果表中的动作分差来自模拟器后继的 critic 评分。"
                  "另在明细中给出离散 actor 在全部八个原生动作上的 softmax 对三个候选动作分配的概率。", ""])
    if smoke is not None:
        times = [v["subsequent_seconds"]/v["subsequent_updates"] for v in smoke["timings"].values()]
        lines.append(f"正式预算在单独烟测后固定。每种方法预热 {smoke['settings']['smoke_warmup_updates']} 步、计时 "
                     f"{smoke['settings']['smoke_timed_updates']} 步，每步 {min(times):.3f}–{max(times):.3f} 秒。"
                     f"八组正式训练共 {len(diagnostics)*config['steps']} 次更新，累积训练时间 "
                     f"{sum(r['seconds'] for r in diagnostics):.1f} 秒。")
    lines.extend(["", "完整逐动作距离、分差、误差和 AWR 概率见 [分叉明细](summary.csv)。"
                  "其余可核对 [镜像差分](paired.csv)、[长程有序点对](long_distances.csv)、"
                  "[边权重](edge_weights.csv) 和 [终点全边统计](critic_diagnostics.csv)。"
                  "重放序列、节点与后继哈希见 [模拟器核验](fixture.json)，网络与批次配置见 [冻结配置](run_config.json)。"
                  "命令见 [复跑说明](../../experiments/powderworld_paired/README.md)。", ""])
    return "\n".join(lines)


def verify_results(out, write_report=False):
    config = json.loads((out / "run_config.json").read_text())
    cfg = config["settings"]
    graph, meta = replay(cfg, cfg["replay_seed"])
    truth = verify_fixture(graph, meta, cfg)
    if json.loads((out / "fixture.json").read_text()) != json.loads(json.dumps(truth)):
        raise ValueError("Saved oracle differs from the simulator replay")
    with np.load(out / "graph.npz") as f:
        for name in ("pixels", "edges", "groups", "reach", "final_goal"):
            np.testing.assert_array_equal(f[name], getattr(graph, name))
        for mirror in ("a", "b"):
            np.testing.assert_array_equal(f[f"weights_{mirror}"], edge_weights(graph, cfg, mirror))
    queries, actor_goals = schedule(graph, cfg, config["steps"])
    with np.load(out / "schedule.npz") as f:
        np.testing.assert_array_equal(f["queries"], queries)
        np.testing.assert_array_equal(f["actor_goals"], actor_goals)
    if digest(queries, actor_goals) != config["batches_sha256"] or truth["graph_sha256"] != config["graph_sha256"]:
        raise ValueError("Saved graph or batch fingerprint differs")
    if not graph.reach[queries[:, :, 0], queries[:, :, 1]].all() or not graph.reach[graph.edges[:, 2], actor_goals].all():
        raise ValueError("A training query falls outside the replay's reachable support")
    from checks import check_awr, check_gradients
    template = initialize(graph, meta["action_count"], cfg)
    if tree_digest(template.network.params) != config["init_sha256"] or tree_digest(template.network.opt_state) != config["optimizer_init_sha256"]:
        raise ValueError("The shared pixel networks or the Adam initialization changed")
    check_gradients(cfg)
    check_awr(template, graph, actor_goals[0])
    rows, paired, long_rows, diagnostics = measurements(out, graph, truth, cfg, config)
    tables = {"summary.csv": rows, "paired.csv": paired, "long_distances.csv": long_rows,
              "critic_diagnostics.csv": diagnostics, "edge_weights.csv": weight_rows(graph, cfg)}
    files = {name: csv_text(rr) for name, rr in tables.items()}
    smoke_path = out / "smoke.json"
    smoke = json.loads(smoke_path.read_text()) if smoke_path.exists() else None
    files["report.md"] = report(cfg, config, truth, rows, paired, diagnostics, smoke)
    for name, contents in files.items():
        path = out / name
        if write_report:
            path.write_text(contents)
        elif path.read_text() != contents:
            raise ValueError(f"Saved {name} does not reproduce from the endpoints")
    print(f"Verified {len(diagnostics)} endpoints, {len(rows)} fork rows, {len(paired)} mirror pairs "
          f"and {len(long_rows)} long distance predictions.", flush=True)
