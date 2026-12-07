"""Report observed checkpoints only. The public trainer publishes its evaluations independently."""
import numpy as np

from round2 import atomic_bytes, read, save_json
from round2_report import csv_bytes
from plot_distances import paired_figure
from plot_public import training_curve
from public_report import CURVE, headline, public_lines, public_summary
from small_results import collect,coverage,natural_edges


LABELS={'shifted':'换画布位置','extended':'延长后缀','delayed':'延迟汇合','switch_column':'重画换列','play':'第 358 回合'}


def avg(rows,key):
    return float(np.mean([r[key] for r in rows]))


def markdown(out,cfg,tables,cov,pub,with_plot):
    small=cfg['small']
    main=small['main_step']
    main_rows={k:[r for r in rows if r['step']==main] for k,rows in tables.items() if k!='risks'}
    selection=read(out/'small'/'selection.json')['cases']
    gates=main_rows['seed_gate']
    held=[r for r in main_rows['natural_comparison'] if r['case'] in selection and r['split']=='heldout']
    intro=['# Powderworld 第三轮实验','']
    if pub:
        intro.extend([headline(pub, cfg['public']), ''])
    if len(gates)==len(small['seeds']) and len(held)==len(small['seeds'])*len(selection):
        passed=sum(r['promote'] for r in gates)
        wins=sum(r['advantage']>0 for r in held)
        ties=[sum(r[k+'_correct_ties'] for r in held) for k in ('b','square')]
        n=sum(r['fork_goals'] for r in held)
        intro+=[f"2,048 步小图检验中，B 在 {passed}/4 个种子达到自定义图的距离与重画排序门槛，"
                f"在 {wins}/{len(held)} 个新增自然图与种子配对上有更低的留出长程 MAE。"
                f"真实并列的留出分叉判对次数为 B {ties[0]}/{n}、达预算平方 {ties[1]}/{n}。",'']
    lines=intro
    if pub:
        lines.extend(public_lines(out, cfg['public'], pub, with_plot=with_plot))
        lines.append('')
    lines += [
            '## 四个自定义布局与原第 358 回合','',
            f"小图沿用第二轮的线性推远。主读数均为 {main:,} 步，另存 768 步。种子 0 直接引用第二轮检查点，"
            '种子 1、2、3 只更换网络初始化，所有种子沿用同图的一份查询、动作目标与边支持。'
            '每布局的达预算平方先对两套镜像等权平均，布局之间再等权。'
            '单步尺度对齐使用不同原生边的算术均值。并列容差为 0.25 步。'
            '[原归档](../powderworld_round2_20261205/report.md) · [动作分差与 +3 误差](small/forks.csv) · [镜像翻转](small/flips.csv)','',
            '| 种子 | B / 平方长程 MAE | B / 平方对齐 MAE | B 胜两镜像 | B 正确重画排序 | 长程严格翻转布局数（平方） | B / 平方的 +3 幅值误差 |',
            '|---:|---:|---:|---:|---:|---:|---:|']
    custom=[c for c in small['existing_cases'] if c!='play']
    for gate in gates:
        seed=gate['seed']
        dist=[r for r in main_rows['distances'] if r['case'] in custom and r['seed']==seed]
        forks=[r for r in main_rows['forks'] if r['case'] in custom and r['seed']==seed and r['horizon']=='long']
        flips=sum(r['strict_flip'] for r in main_rows['flips'] if r['step']==main and r['seed']==seed and r['horizon']=='long')
        def pair(rows,metric):
            return ' / '.join(f"{avg([r for r in rows if r['method']==m],metric):.3f}" for m in ('B','budget'))
        e=' / '.join(f"{np.mean([abs(r[x]) for r in forks if r['method']==m for x in ('error_plus3_a','error_plus3_b')]):.3f}" for m in ('B','budget'))
        lines.append(f"| {seed} | {pair(dist,'mae')} | {pair(dist,'aligned_mae')} | {gate['lower_than_both']}/4 | {gate['correct_redraw']}/4 | {flips}/4 | {e} |")
    if len(gates)==len(small['seeds']):
        passed=sum(r['promote'] for r in gates)
        wins=sum(r['lower_than_both'] for r in gates)
        order=sum(r['correct_redraw'] for r in gates)
        lines+=['',f"多种子晋级条件在 {passed}/4 个种子成立。16 个种子与布局配对中，B 的长程 MAE 有 {wins} 个同时低于两套平方镜像，"
                f"有 {order} 个将重画排在两个补画之后。"]
        fr=[r for r in main_rows['forks'] if r['case'] in custom and r['horizon']=='long']
        b=[r for r in fr if r['method']=='B']
        sq=[r for r in fr if r['method']=='budget']
        redraw_error=[np.mean([abs(r[key]) for r in group for key in ('error_plus3_a','error_plus3_b')]) for group in (b,sq)]
        lines+=['',f"对照的两套平方镜像正确重画排序合计 {sum(r['correct_redraw'] for r in sq)}/{len(sq)}。"
                f"重画多花 3 步，两个动作差对这个真值的平均绝对误差为 B {redraw_error[0]:.3f} 步、达预算平方 {redraw_error[1]:.3f} 步。"
                f"两个等成本补画被判为并列的次数为 B {sum(r['correct_equal_order'] for r in b)}/{len(b)}、"
                f"达预算平方 {sum(r['correct_equal_order'] for r in sq)}/{len(sq)}。"]
    risks=[r['delivered_risk'] for r in tables['risks'] if r['case'] in custom and r['method']=='budget']
    if risks:
        lines+=['',f"两镜像达预算平方在已记录的自定义图上，交付平方风险范围为 [{min(risks):.8f}, {max(risks):.8f}]。"
                '长程翻转要求 A 高频与 B 高频的实测分差跨过 ±0.25。B 只训练 A 高频镜像。[完整风险与尺度读数](small/risks.csv)']
    original=[r for r in main_rows['natural_comparison'] if r['case']=='play']
    if original:
        lines+=['','第 358 回合保留自然边计数与 24/24 真值。','',
                '| 种子 | B / 平方交付 MAE | B / 平方对齐 MAE | B / 平方有符号分差（补 B 减补 A） |','|---:|---:|---:|---:|']
        for r in original:
            lines.append(f"| {r['seed']} | {r['b_mae']:.3f} / {r['square_mae']:.3f} | {r['b_aligned_mae']:.3f} / {r['square_aligned_mae']:.3f} | {r['b_mean_gap']:+.3f} / {r['square_mean_gap']:+.3f} |")
    lines+=['','## 三个新增自然分叉与留出查询','',
        f"按连续 plant 前缀检索，排除原 358 分叉后有 {read(out/'small'/'selection.json')['eligible_fork_pairs']} 对合格首动作。"
        '优先 x=7 的指定分叉，再按汇合需要的笔数、终点长度和字典顺序去重。三例的资格与清单在模型训练前冻结。'
        '仅用 plant 的末端对部分分叉太短，按同一条预先写下的规则，从同一画面续接完整日志中可证最短的公共后缀。'
        '对每条原生边逐字节核对模拟器与日志像素，在完整有效日志上按真实三元组计数。两次独立重放一致。'
        '[筛选和拆分清单](small/selection.json) · [后缀选择规则](small/natural_protocol.json) · [日志双顺序](small/natural_coverage.json) · [逐边频数和权重](small/natural_edges.csv)','',
        '| 新分叉首笔 | 原生决策 | 首条边频数 | 两侧到汇合连续出现的回合 | 公共后缀来源回合 | 真实剩余 | 训练 / 留出长程查询 |',
        '|---|---|---:|---|---:|---:|---:|']
    for c,info in selection.items():
        src=cov[c]['contiguous_orders_to_merge']
        episodes=' / '.join(', '.join(str(e['episode']) for e in src[k]) or '逐边续接' for k in ('a','b'))
        a,b=info['first_cells']
        lines.append(f"| [{a}、{b}](small/graphs/{c}/replay.json) | 选{'列 x' if info['phase']==1 else '行 y'} | "
                     f"{' / '.join(map(str,cov[c]['first_action_counts']))} | {episodes} | {info['logged_extension'].get('episode','—')} | "
                     f"{' / '.join(map(str,info['true_remaining']))} | {info['train']} / {info['heldout']} |")
    total=sum(v['heldout']+v['train'] for v in selection.values())
    ntest=sum(v['heldout'] for v in selection.values())
    lines+=['',f"共留出 {ntest}/{total}（{ntest/total:.1%}）。两张只有 6 个长程查询的图各留出整对后继，故各为 2/6。"
        '长程指到达准备选材料的目标至少需 18 原生步。图上 BFS 上界必须达到缺少的 plant 格数、stone 净新增像素数及画笔阶段给出的物理下界。'
        '所有边保留，留出点对从均匀查询和最终目标查询两部分同时删除。AWR 的原有目标分布保持固定，AWR 优势不向 critic 反传。','',
        '| 分叉 | 拆分 | 完整种子数 | B / 平方交付 MAE | B / 平方对齐 MAE | B / 平方有符号分差 | B / 平方绝对分差 | B / 平方并列判对 |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    paired=main_rows['natural_comparison']
    for c in selection:
        for split in ('train','heldout'):
            rr=[r for r in paired if r['case']==c and r['split']==split]
            if not rr:
                continue
            total_goals=sum(r['fork_goals'] for r in rr)
            pairs=[]
            for key in ('mae','aligned_mae','mean_gap','mean_abs_gap'):
                eligible=[r for r in rr if r['b_'+key]!='']
                if not eligible:
                    pairs.append('—')
                    continue
                scores=[avg(eligible,m+'_'+key) for m in ('b','square')]
                pairs.append(' / '.join(f'{v:+.3f}' if key=='mean_gap' else f'{v:.3f}' for v in scores))
            ties=' / '.join(f"{sum(r[m+'_correct_ties'] for r in rr)}/{total_goals}" for m in ('b','square')) if total_goals else '—'
            lines.append(f"| {selection[c]['first_cells']} | {'留出' if split=='heldout' else '训练'} | {len(rr)} | "+' | '.join(pairs)+f" | {ties} |")
    test=[r for r in paired if r['case'] in selection and r['split']=='heldout']
    if test:
        wins=sum(r['advantage']>0 for r in test)
        aligned=sum(r['aligned_advantage']>0 for r in test)
        total_goals=sum(r['fork_goals'] for r in test)
        shared_forks=[r for r in test if r['fork_goals']]
        smaller_gap=sum(r['b_mean_abs_gap']<r['square_mean_abs_gap'] for r in shared_forks)
        lines+=['',f"有成对读数的 {len(test)} 个自然图与种子组合中，B 的留出交付 MAE 在 {wins} 个较低，"
                f"单步尺度对齐后在 {aligned} 个较低。留出等成本动作在容差内判为并列的次数为 B "
                f"{sum(r['b_correct_ties'] for r in test)}/{total_goals}、达预算平方 "
                f"{sum(r['square_correct_ties'] for r in test)}/{total_goals}。"
                f"逐图逐种子比较等成本动作的绝对分差，B 在 {smaller_gap}/{len(shared_forks)} 组更小。"]
    rank=main_rows['ranking']
    if rank and all(r['true_gap']==0 for r in rank):
        lines+=['','新增图内双方都有可证有限续程的动作对全是真实并列，有方向的重画排序由四个自定义布局单独检验。']
    lines+=['','下图每个点是一组相同种子与图的配对。正值表示 B 的 MAE 较低。虚线下方三行为新增图的留出查询，自定义图的平方对照取两镜像平均。','',
            '![四个种子上交付与尺度对齐的长程 MAE 差](small/paired_mae.svg)']
    bystep={k:sum(r['step']==k for r in tables['checkpoints']) for k in small['readout_steps'][:2]}
    lines+=['',f"小图 768 步和 2,048 步各有 {bystep[768]}、{bystep[2048]} 组实际检查点，完整矩阵每个里程碑为 80 组。"
            '拆分表的距离和分差都使用至少 18 步的查询。横线表示该拆分没有两个后继都符合条件的等成本目标。所有较短目标的分差与排序另列在明细中。'
            '[逐种子与拆分比较](small/natural_comparison.csv) · [所有距离点对](small/distance_pairs.csv) · [逐动作排序](small/ranking.csv) · '
            '[晋级判定](small/seed_gate.csv)','',
            '## 复跑与检查点','']
    if pub:
        lines.extend([
            '共同检查点保存两组模型、Adam、JAX 随机状态、NumPy MT19937 采样状态、更新游标、批次滚动哈希与训练秒数。'
            '复跑说明给出了公开试跑、附加检查点评估和后续正式预算的入口。',
            '',
        ])
    lines += [
        '既有布局的种子 0 引用第二轮检查点。新训练组在 768 和 2,048 步各保存模型、Adam 和批次游标。'
        '逐项数据和核验记录由复跑生成。报告中的归档路径指向本地实验产物。'
        '[复跑命令](../../experiments/powderworld_paired/round3/README.md) · '
        '[实验配置](../../experiments/powderworld_paired/round3/config.json) · '
        '[小图检查点清单](small/checkpoints.csv) · [逐布局距离](small/distances.csv) · [核验记录](verification.json)',
        '',
    ]
    return '\n'.join(lines)


def produce(out,cfg):
    tables=collect(out,cfg)
    cov=coverage(out,cfg)
    pub=public_summary(out)
    folder=out/'small'
    for k,rows in tables.items():
        if rows:
            atomic_bytes(folder/(k+'.csv'),csv_bytes(rows))
    save_json(folder/'natural_coverage.json',cov)
    atomic_bytes(folder/'natural_edges.csv',csv_bytes(natural_edges(out,cfg)))
    atomic_bytes(folder/'paired_mae.svg',paired_figure(tables,read(folder/'selection.json')['cases']))
    with_plot = False
    if pub:
        from public_train import episode_seeds
        settings = cfg['public']
        period = settings['checkpoint_every']
        with_plot = any(row['cursor'] % period == 0 for row in pub['snapshots'])
        if with_plot:
            atomic_bytes(out / CURVE, training_curve(pub['snapshots'], pub['evaluations'], settings))
        save_json(out/'public_snapshot.json',pub)
        seeds=[]
        for task in range(1,6):
            for episode in range(1,settings['eval_episodes']+1):
                env,policy=episode_seeds(settings,task,episode)
                seeds.append(dict(task=task,episode=episode,env_seed=env,policy_seed=policy))
        atomic_bytes(out/'public'/'evaluation_seeds.csv',csv_bytes(seeds))
    atomic_bytes(out/'report.md',markdown(out,cfg,tables,cov,pub,with_plot).encode())
    print('Reported small-graph readouts',len(tables['checkpoints']),flush=True)
    return tables


def dispatch(command,out,cfg):
    if command=='verify':
        from verification import verify
        verify(out,cfg)
    else:
        produce(out,cfg)
