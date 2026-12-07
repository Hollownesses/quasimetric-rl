"""Render the full-play training curves from archived snapshots and evaluations."""
from io import BytesIO
import math

import numpy as np


PANELS = (
    ('value/d_pos_mean', '平均单步预测距离', 'Mean one-step distance', True),
    ('value/d_pos_loss', 'QRL 单步平方风险', 'QRL squared edge risk', True),
    ('value/lam', 'QRL 约束乘子', 'QRL constraint multiplier', False),
    ('value/d_neg_loss', 'Critic 推远损失', 'Critic softplus loss', False),
    ('grad/norm', '更新梯度范数', 'Sum of gradient tensor norms', True),
    ('actor/actor_loss', 'Actor 训练损失', 'AWR-weighted actor loss', True),
    ('actor/bc_log_prob', '日志动作负对数概率', 'Unweighted logged-action NLL', False),
)
STYLES = {'QRL': ('#215f91', 'o', '-'), 'B': ('#a84624', 'D', (0, (5, 2.1)))}


def training_curve(snapshots, stages, settings):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import font_manager, pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullLocator, PercentFormatter

    names = ['Hiragino Sans GB', 'PingFang SC', 'Noto Sans CJK SC', 'Microsoft YaHei', 'SimHei']
    cjk = next((name for name in names if name in font_manager.get_font_names()), None)

    def label(chinese, english):
        return chinese if cjk else english

    background = '#fbfcfd'
    ink = '#172b3a'
    muted = '#4c6170'
    period = settings['checkpoint_every']
    regular = [record for record in snapshots if record['cursor'] % period == 0]
    x = np.array([record['cursor'] for record in regular]) / 1000
    last = max(x[-1], stages[-1]['step'] / 1000 if stages else 0)
    milestone = settings['evaluate_at'][0] / 1000
    with plt.rc_context({'font.family': [cjk, 'DejaVu Sans'] if cjk else ['DejaVu Sans'],
                         'axes.unicode_minus': False, 'figure.facecolor': background,
                         'axes.facecolor': background, 'text.color': ink,
                         'axes.edgecolor': '#a9b7c2', 'xtick.color': muted, 'ytick.color': muted}):
        fig, axes = plt.subplots(4, 2, figsize=(11.6, 11.0), sharex=True)
        fig.subplots_adjust(left=.092, right=.972, bottom=.105, top=.842, wspace=.25, hspace=.58)
        for ax in axes.flat:
            ax.set_axisbelow(True)
            ax.grid(color='#e1e8ed', linewidth=.65)
            ax.spines[['top', 'right']].set_visible(False)
            ax.tick_params(length=0, pad=5, labelsize=11)
            ax.set_xlim(0, last * 1.025)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
            if milestone <= last:
                ax.axvline(milestone, color='#aabac5', ls=':', lw=1.1)

        score = axes.flat[0]
        score.set_title(label('五任务等权成功率', 'Mean policy success across five tasks'), loc='left', fontsize=15, pad=12)
        score.set_ylim(0, 112 if stages else 100)
        score.set_yticks([0, 25, 50, 75, 100])
        score.yaxis.set_major_formatter(PercentFormatter(100))
        if stages:
            for method, (color, marker, _) in STYLES.items():
                eval_x = [stage['step'] / 1000 for stage in stages]
                values = [100 * stage[method] for stage in stages]
                score.plot(eval_x, values, color=color, marker=marker, ls=':', lw=1.7, markersize=5.8)
                if len(stages) <= 5:
                    for step, value in zip(eval_x, values):
                        offset = 7 if method == 'QRL' or value < 10 else -15
                        score.annotate(f'{value:.0f}%', (step, value), xytext=(0, offset),
                                       textcoords='offset points', ha='center', color=color, fontsize=10.5)
        else:
            score.text(.5, .5, label('暂无评估', 'No evaluations recorded'), ha='center', transform=score.transAxes)

        for ax, (key, zh, en, log) in zip(axes.flat[1:], PANELS):
            methods = ('QRL',) if key in ('value/d_pos_loss', 'value/lam') else tuple(STYLES)
            values = {method: np.array([record['metrics'][method][key] for record in regular]) for method in methods}
            if key == 'actor/bc_log_prob':
                values = {name: -series for name, series in values.items()}
            use_log = log and all((series > 0).all() for series in values.values())
            if use_log:
                ax.set_yscale('log')
                ax.yaxis.set_major_locator(LogLocator(numticks=10))
                ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:g}'))
                ax.yaxis.set_minor_locator(NullLocator())
            title = label(zh, en) + (label('（对数轴）', ' (log scale)') if use_log else '')
            ax.set_title(title, loc='left', fontsize=15, pad=12)
            for method, series in values.items():
                color, marker, linestyle = STYLES[method]
                ax.scatter(x, series, color=color, marker=marker, s=16, alpha=.38, linewidths=0, zorder=4)
                if key == 'value/lam':
                    ax.plot(x, series, color=color, ls=linestyle, lw=2.05)
                elif len(series) >= 5:
                    trend = np.median(np.lib.stride_tricks.sliding_window_view(series, 5), axis=1)
                    ax.plot(x[4:], trend, color=color, ls=linestyle, lw=2.05)

        guides = (
            (axes.flat[1], 1, label('1 步', '1 step')),
            (axes.flat[2], settings['eps'], label('预算', 'Budget') + f" {settings['eps']:g}"),
            (axes.flat[4], 100 * math.log1p(math.exp(5)), label('零距离时 500.67', '500.67 at zero distance')),
        )
        for ax, value, note in guides:
            ax.axhline(value, color=muted, lw=1, ls=(0, (4, 3)), zorder=2)
            ax.annotate(note, (.97, value), xycoords=('axes fraction', 'data'),
                        xytext=(0, 4), textcoords='offset points', ha='right', color=muted, fontsize=9.5,
                        bbox={'facecolor': background, 'edgecolor': 'none', 'pad': 1.2})

        fig.text(.092, .971, 'Powderworld Easy Play ' + label('训练曲线', 'training curves'),
                 va='top', fontsize=23, fontweight='semibold')
        seed, size = settings['training_seed'], settings['batch_size']
        fig.text(.092, .921, label(f'训练种子 {seed} · batch {size} · {len(x)} 个训练快照',
                                  f'Training seed {seed} · batch {size} · {len(x)} training snapshots'),
                 fontsize=12, color=muted)
        handles = [Line2D([], [], color=c, marker=m, ls=ls, lw=2.0, label=name)
                   for name, (c, m, ls) in STYLES.items()]
        fig.legend(handles=handles, loc='upper right', bbox_to_anchor=(.975, .98), ncol=2, frameon=False, fontsize=11.5)
        fig.text(.533, .061, label('训练更新数（千步）', 'Training updates (thousands)'), ha='center', fontsize=12)
        fig.text(.092, .025, label('散点为原始快照，粗线为近五点中位数。乘子和策略评估连实测点。',
                                 'Dots are raw snapshots. Curves use a five-point trailing median. Multiplier and success connect observations.'),
                 fontsize=10, color=muted)
        buffer = BytesIO()
        fig.savefig(buffer, format='png', dpi=185)
        plt.close(fig)
    return buffer.getvalue()
