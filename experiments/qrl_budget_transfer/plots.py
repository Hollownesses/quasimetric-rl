"""Render observed outcomes from the archived traces and verified endpoints."""
import os
import numpy as np
from .common import OUT, METHODS, read
from .theory import case, summarize

os.environ.setdefault("MPLCONFIGDIR", str(OUT / "mplcache"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

FONT = FontProperties(fname="/System/Library/Fonts/STHeiti Medium.ttc")
INK, SOFT, ZERO, PAPER = "#162F42", "#496578", "#7691A3", "#F5F8FA"
COLORS = ["#40576B", "#BA6415", "#007D75", "#6D58AA"]
MODES = (*METHODS, "bt16")
LABELS = ["QRL", "L4", "κ = 4", "κ = 16"]
plt.rcParams.update({"font.family":"DejaVu Sans", "text.color":INK, "axes.labelcolor":INK,
                     "xtick.color":SOFT, "ytick.color":SOFT, "axes.spines.top":False,
                     "axes.spines.left":False, "axes.spines.right":False, "axes.spines.bottom":False,
                     "xtick.major.size":0, "ytick.major.size":0, "figure.facecolor":PAPER})


def caption(fig, x, y, label, size, color=INK):
    fig.text(x, y, label, va="center", fontproperties=FONT, color=color, fontsize=size)


def lollipop(ax, title, values, limits, ticks, fmt, baseline=0, log=False):
    ax.set_title(title, loc="left", pad=12, fontsize=13, fontproperties=FONT, color=INK)
    ax.set_ylim(3.62, -.62)
    if log:
        ax.set_xscale("log")
        ax.minorticks_off()
    ax.set_xlim(*limits)
    ax.set_yticks(range(4), LABELS, fontsize=11)
    ax.set_xticks(ticks, [f"{v:g}" for v in ticks], fontsize=9)
    ax.tick_params(pad=7)
    ax.grid(axis="x", color="#E1E9EE", lw=.9)
    ax.axvline(baseline, color=ZERO, lw=1.1)
    for i, v in enumerate(values):
        c = COLORS[i]
        ax.plot([baseline, v], [i, i], lw=3.5, color=c, alpha=.68, solid_capstyle="round")
        ax.scatter([v], [i], s=65, color=c, edgecolor="white", lw=1, zorder=5)
        left = v < baseline
        ax.annotate(fmt(v), (v, i), xytext=(-8 if left else 8, 0), textcoords="offset points",
                    ha="right" if left else "left", va="center", color=c, fontsize=10, weight="bold")


def graphs():
    fig = plt.figure(figsize=(13.2, 7.15))
    caption(fig, .043, .94, "三类分叉的神经决策分差", 21)
    caption(fig, .043, .885, "长路评分减短路评分。正值选择短路，负值选择长路。四种方法在每个场景中使用相同的初始参数。", 11, SOFT)
    configs = [
        ("u_heavy", "六节点   |   U 查询重权", (-.48, .26), [-.4,-.2,0,.2]),
        ("rare", "六节点   |   稀有边", (-1.56, 1.56), [-1,-.5,0,.5,1]),
        ("long", "256 状态   |   成本 127 对 129", (-2.96, .95), [-2.5,-2,-1.5,-1,-.5,0,.5])]
    for x, (key, name, limits, ticks) in zip((.086,.408,.73), configs):
        values = [read(OUT/"graphs"/key/m/"end.json")["margin"] for m in MODES]
        lollipop(fig.add_axes([x, .565, .235, .222]), name, values, limits, ticks, lambda v:f"{v:+.3f}")
    data, st, b = case("long")
    ax = fig.add_axes([.086, .14, .52, .255])
    zoom = fig.add_axes([.706, .14, .259, .255])
    for axis, name in ((ax,"长路径分差随训练的变化"), (zoom,"放大 κ = 16 的后半程")):
        axis.set_title(name, loc="left", pad=10, fontsize=13, fontproperties=FONT)
        axis.grid(axis="y", color="#E1E9EE")
        axis.axhline(0, color=ZERO, lw=1.1)
        axis.tick_params(pad=7, labelsize=9)
    steps = np.arange(1,16)
    for m, c, label in zip(MODES, COLORS, LABELS):
        with np.load(OUT / "graphs" / "long" / m / "trace.npz") as trace:
            y = [summarize(data, st, b, m, v[:data.e], v[data.e:])["margin"]
                 for v in trace["edge_values"]]
        ax.plot(steps, y, "o-", markersize=4, lw=1.8, color=c, label=label)
        if m == "bt16":
            zoom.plot(steps[6:], y[6:], "o-", color=c, lw=2, markersize=5)
            zoom.annotate(f"{y[-1]:+.4f}", (15, y[-1]), xytext=(-6, 7),
                          textcoords="offset points", ha="right", color=c, fontsize=10, weight="bold")
    ax.set_xticks([1,3,5,7,9,11,13,15])
    ax.set_ylim(-2.1, .2)
    ax.set_xlim(.75, 15.25)
    ax.legend(fontsize=9, frameon=False, ncol=2, loc="lower left")
    zoom.set_ylim(-.013,.014)
    zoom.set_yticks([-.01,-.005,0,.005,.01])
    zoom.set_xticks([7,9,11,13,15])
    caption(fig, .043, .043, "下排横轴为千次 Adam 更新。κ = 4 是主设定，κ = 16 是补充实验。长路径的真实分差为 +2。", 10.5, SOFT)
    fig.savefig(OUT / "graphs.png", dpi=148)
    plt.close(fig)


def benchmarks():
    data = read(OUT / "verification.json")
    fig = plt.figure(figsize=(11.8, 6.8))
    caption(fig, .046, .94, "同预算训练后的策略执行与单步违反", 20)
    caption(fig, .046, .878, "每个方法更新 1,000 步，用相同的 50 个回合评估。右列为各方法统一按原始平方口径计算的风险。", 11, SOFT)
    for env, name, bottom in (("pointmaze", "PointMaze", .56), ("powderworld", "Powderworld", .15)):
        rows = data[env]["rows"]
        successes = [rows[m]["success"] for m in MODES]
        risks = [rows[m]["risk"]["R2"] for m in MODES]
        t = max(10, np.ceil(max(successes)/5)*5)
        lollipop(fig.add_axes([.115, bottom, .339, .22]), name+"   |   成功回合数",
                 successes, (-.05*t, 1.32*t), np.arange(0,t+1,5 if t<=25 else 10), lambda x:f"{x}/50")
        lollipop(fig.add_axes([.613,bottom,.339,.22]), name+"   |   平方风险（对数轴）",
                 risks, (.033, 105), [.05,.1,.5,1,5,10,50], lambda x:f"{x:.3f}", .05, True)
    caption(fig, .046, .046, "竖线标出原始风险预算 0.05。每个环境只有一个训练种子，κ = 16 为补充比较。", 10.5, SOFT)
    fig.savefig(OUT/"benchmarks.png", dpi=148)
    plt.close(fig)


if __name__ == "__main__":
    graphs()
    if (OUT/"verification.json").exists():
        benchmarks()
