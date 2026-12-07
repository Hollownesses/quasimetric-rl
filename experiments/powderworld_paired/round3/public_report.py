"""Summarize completed full-play evaluations and saved training diagnostics."""
import csv
from datetime import datetime
import fcntl
import math
from statistics import mean, median
from zoneinfo import ZoneInfo

from round2 import read


METHODS = ('QRL', 'B')
TASKS = ('Plant', 'Stone', 'Square', 'Four squares', 'Mosaic')
CURVE = 'public_training_curves.png'


def evaluation_folders(out):
    """Prefer the trainer's archive when a checkpoint has also been evaluated separately."""
    roots = [out / 'public', *sorted(out.glob('early_eval_*'))]
    folders = {}
    for root in roots:
        for marker in (root / 'evaluation').glob('*/paired.json'):
            if marker.parent.name.isdecimal():
                folders.setdefault(int(marker.parent.name), marker.parent)
    return dict(sorted(folders.items()))


def read_stage(out, step, folder):
    result = read(folder / 'paired.json')
    n = result['episodes_per_task']
    with (folder / 'episodes.csv').open(newline='') as stream:
        episodes = list(csv.DictReader(stream))
    keyed = {(int(row['task']), int(row['episode']), row['method']): row for row in episodes}
    matches = [(task, episode) for task in range(1, len(TASKS) + 1) for episode in range(1, n + 1)]
    if result['step'] != step or len(episodes) != len(keyed) or len(keyed) != 2 * len(matches):
        raise ValueError(f'Incomplete paired evaluation at {folder}')
    task_counts = {method: [0] * len(TASKS) for method in METHODS}
    only = dict.fromkeys(METHODS, 0)
    for task, episode in matches:
        qrl, hinge = (keyed[task, episode, method] for method in METHODS)
        for key in ('env_seed', 'policy_seed', 'initial_sha256', 'goal_sha256'):
            if qrl[key] != hinge[key]:
                raise ValueError(f'Unpaired evaluation at {step}/{task}/{episode}: {key}')
        a, b = int(qrl['success']), int(hinge['success'])
        if a not in (0, 1) or b not in (0, 1):
            raise ValueError(f'Invalid success flag at {step}/{task}/{episode}')
        task_counts['QRL'][task - 1] += a
        task_counts['B'][task - 1] += b
        only['QRL'] += a > b
        only['B'] += b > a
    for method in METHODS:
        if not math.isclose(sum(task_counts[method]) / len(matches), result[method], abs_tol=1e-12):
            raise ValueError(f'Paired summary disagrees with episode records at {step}')
    if not math.isclose(result['B'] - result['QRL'], result['B_minus_QRL'], abs_tol=1e-12):
        raise ValueError(f'Paired difference disagrees with success rates at {step}')
    audit = folder / 'critic_awr_audit.json'
    return dict(result, archive=folder.relative_to(out).as_posix(), task_counts=task_counts,
                only=only, audit=read(audit)['batches'] if audit.is_file() else {})


def public_summary(out):
    public = out / 'public'
    status_file = public / 'status.json'
    folders = evaluation_folders(out)
    if not (status_file.exists() or folders or (public / 'smoke.json').exists()):
        return None
    progress = read(status_file) if status_file.exists() else {}
    snapshots = [read(path) for path in sorted((public / 'timings').glob('*.json'))]
    lock_file = public / '.train.lock'
    live = False
    if lock_file.exists():
        with lock_file.open('rb') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                live = True
    return dict(progress=progress, trainer_lock_held=live, snapshots=snapshots,
                evaluations=[read_stage(out, step, folder) for step, folder in folders.items()])


def headline(summary, settings):
    if not summary['evaluations']:
        return f"已完成全量试跑的配置与核验。计划在 {settings['updates']:,} 步做共同终点评估。"
    stage = summary['evaluations'][-1]
    return (f"完整官方 play 数据上，最新评估为 {stage['step']:,} 步。QRL 与 B 的五任务等权成功率为 "
            f"{stage['QRL']:.0%} 和 {stage['B']:.0%}，B 减 QRL 为 "
            f"{100 * stage['B_minus_QRL']:+.0f} 个百分点。")


def public_lines(out, settings, summary, *, with_plot):
    public = out / 'public'
    audit = read(public / 'edge_audit.json')
    snapshots = summary['snapshots']
    progress = summary['progress']
    stages = summary['evaluations']
    lines = [
        '## 完整官方 play 数据上的策略成功率', '',
        '两组共享种子 0、网络初始化、Adam 初态及每次更新的 256 条记录与目标索引。'
        '使用官方 IMPALA small、512 维 IQE、离散 AWR、α=3、学习率 0.0003 和 softplus 推远。'
        'QRL 保留平均平方超限预算 ε=0.05 和原乘子更新。B 使用 κ=2、ρ=0 的逐边铰链，AWR 读取原始距离。'
        '观测使用 uint8 compact 内存映射，按官方有效记录掩码和双终止标记采样。'
        '[官方配置](https://github.com/seohongpark/ogbench/blob/a977253ce5b88434f4e4f531c50047cc95993a51/impls/hyperparameters.sh#L1073-L1074) · '
        '[训练文件](https://rail.eecs.berkeley.edu/datasets/ogbench/powderworld-easy-play-v0.npz) · [运行清单](public/manifest.json)', '',
        '### 训练记录与边计数', '',
        f"归档共 {audit['total_rows']:,} 行。去掉 {audit['excluded_terminal_rows']:,} 个回合末帧后得到 "
        f"{audit['valid_records']:,} 条有效转移、{audit['distinct_pixel_states']:,} 个不同像素观测和 "
        f"{audit['distinct_triples']:,} 种精确的观测、动作、后继三元组。其中 {audit['singleton_edges']:,} 条边只出现一次。"
        f"哈希桶内逐字节核对像素，记录到 {audit['hash_collisions']} 次冲突。若边 e 出现 cₑ 次，按有效记录均匀抽样的概率为 qₑ=cₑ/N。"
        'B 的批次罚项为 `2 × mean([d(e)−1]₊ / qₑ)`，期望等于不同边的逐边铰链总和乘 2。', '',
        '| 1/q 的统计口径 | 最小 | 25% | 中位数 | 75% | 99% | 最大 |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for key, label in (('unique_edge_inverse_q', '每条不同边等权'), ('sampled_record_inverse_q', '按实际抽样概率')):
        quantiles = audit[key]
        values = ' | '.join(f'{quantiles[str(p)]:,.1f}' for p in (0, 0.25, 0.5, 0.75, 0.99, 1))
        lines.append(f'| {label} | {values} |')
    singleton_coefficient = settings['kappa'] * audit['valid_records'] / settings['batch_size']
    lines += ['', f"按实际采样概率计算，1/q 的均值等于不同边数 {audit['distinct_triples']:,}。"
              '一条单例边在一个批次中被抽中一次且预测超限时，该项对单步距离的梯度系数为 '
              f"κN/batch = {singleton_coefficient:,.1f}。"]
    check = audit.get('exhaustive_check')
    if check:
        lines += ['', f"用 {len(check['rows'])} 条真实记录穷举，记录期望与逐边总和分别为 "
                  f"{check['enumerated_record_penalty']:.8f}、{check['unique_edge_sum']:.8f}，逐距离梯度最大差 "
                  f"{check['max_gradient_error']:.2e}。[边计数核验](public/edge_audit.json)"]
    if (public / 'importance_gradient.json').exists():
        grad = read(public / 'importance_gradient.json')
        lines += ['', f"初始像素 IQE 的参数梯度用 {len(grad['actual_record_rows'])} 条真实记录核验，"
                  f"对应 {grad['distinct_edges']} 条不同边。记录估计与逐边总和的参数梯度相对 L2 差为 "
                  f"{grad['relative_l2']:.2e}。[网络梯度核验](public/importance_gradient.json)"]
    if (public / 'smoke.json').exists():
        lines += ['', '烟测通过 batch 256 更新、检查点恢复与官方环境回合。[烟测记录](public/smoke.json)']
    if progress:
        cursor = progress['cursor']
        target = progress['target']
        state = '后台正在更新。' if summary['trainer_lock_held'] else ('本次停训。' if cursor < target else '已到本次训练目标。')
        moment = datetime.fromtimestamp(progress['last_update_unix'], ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
        saved = snapshots[-1]['cursor'] if snapshots else 0
        lines += ['', f"{state}最后一条训练日志为 {moment}，两组各完成 {cursor:,} 次更新，"
                  f"最新共同保存点为 {saved:,} 步。累计有效训练 {progress['train_seconds'] / 3600:.2f} 小时，"
                  f"最后 {cursor - progress['interval_start']} 对更新平均 {progress['seconds_per_pair']:.3f} 秒/对。"
                  '[进度快照](public/status.json) · [训练日志](public/trainer.log)']
    switch_file = public / 'encoding_switches' / '007000-shared-verified.json'
    if switch_file.exists():
        switch = read(switch_file)
        lines += ['', f"{switch['switch_cursor']:,} 步后两组从同一检查点切换到批内复用 critic 编码。"
                  f"保留切换前备份，独立重放切换后的 {switch['replayed_batches_since_switch']} 个批次，"
                  '验证采样流和两组 Adam 游标。[切换核验](public/encoding_switches/007000-shared-verified.json)']
    if (public / 'speed_10000.json').exists():
        speed = read(public / 'speed_10000.json')
        count = speed['end'] - speed['start']
        lines += ['', f"{speed['start']:,} 至 {speed['end']:,} 步用时 {speed['seconds']:.1f} 秒，"
                  f"平均 {speed['seconds'] / count:.3f} 秒/对（{speed['paired_updates_per_second']:.3f} 对/秒）。"
                  '[速度记录](public/speed_10000.json)']
    lines += ['', '### 配对评估', '',
              f"五个任务使用原生重置、目标、终止与成功判据，评估温度 {settings['eval_temperature']}。"
              '每个配对复用环境种子和动作采样种子，评估与训练采样流独立。成功率对五任务等权平均。', '',
              '| 检查点 | 每任务回合 | QRL | B | B 减 QRL | 仅 QRL / 仅 B 成功 |',
              '|---:|---:|---:|---:|---:|---:|']
    observed = {stage['step']: stage for stage in stages}
    checkpoints = sorted(set(observed) | set(settings['evaluate_at']) | {settings['future_updates']})
    for step in checkpoints:
        stage = observed.get(step)
        if stage is None:
            budget = '后续正式预算' if step == settings['future_updates'] else '试跑预定里程碑'
            lines.append(f'| {step:,}（{budget}） | — | — | — | 未完成评估 | — |')
            continue
        n = stage['episodes_per_task']
        counts = [f"{sum(stage['task_counts'][m])}/{len(TASKS) * n}（{stage[m]:.0%}）" for m in METHODS]
        lines.append(f"| [{step:,}]({stage['archive']}/episodes.csv) | {n} | {' | '.join(counts)} | "
                     f"{100 * stage['B_minus_QRL']:+.0f} 个百分点 | {stage['only']['QRL']} / {stage['only']['B']} |")
    if stages:
        latest = stages[-1]
        step = latest['step']
        snapshots_by_step = {row['cursor']: row for row in snapshots}
        if step in snapshots_by_step:
            elapsed = snapshots_by_step[step]['train_seconds'] / 3600
            lines += ['', f'到 {step:,} 步，两组共同更新的有效训练用时为 {elapsed:.2f} 小时。']
        n = latest['episodes_per_task']
        lines += ['', f'最近一次完整评估在 {step:,} 步，分任务读数如下。', '',
                  '| 任务 | QRL | B | B 减 QRL |', '|---|---:|---:|---:|']
        for task, qrl, hinge in zip(TASKS, latest['task_counts']['QRL'], latest['task_counts']['B']):
            lines.append(f'| {task} | {qrl}/{n} | {hinge}/{n} | {(hinge - qrl) / n * 100:+.0f} 个百分点 |')
    lines += ['', 'OGBench 论文表 2 的 QRL 为 12% ± 2 个百分点。论文对 4 个训练种子和 30、40、50 万步检查点取平均，'
              '每个检查点每任务评 50 回合。本轮试跑采用单训练种子和较早检查点。'
              '[OGBench 表 2 与附录 E.4](https://arxiv.org/html/2410.20092v2)']
    if with_plot:
        lines += ['', '### 训练曲线与收敛判断', '',
                  f'![全量 play 配对训练的成功率、距离、风险、乘子、损失和梯度]({CURVE})', '',
                  '每个训练散点来自对应千步位置的一批样本。粗线取最近五个快照的滚动中位数，约束乘子直接连原值。'
                  '成功率为实际检查点评估。训练梯度范数是各参数张量的 L2 范数之和。']
    lines.extend(diagnostics(stages, snapshots, settings))
    return lines


def diagnostics(stages, snapshots, settings):
    audited = [stage for stage in stages if stage['audit']]
    if not audited:
        return []
    lines = ['', '使用固定审计批次分别统计局部项、推远项和 AWR。表中数值为各批次读数的算术平均。', '',
             '| 步数 | 方法 | 单步均距 | 平方风险 | 超限比例 | 局部 / 推远梯度范数 | critic 梯度范数 | AWR 平均权重 | 权重达到 100 |',
             '|---:|---|---:|---:|---:|---:|---:|---:|---:|']
    for stage in audited:
        for method in METHODS:
            rows = stage['audit'][method]
            def avg(key):
                return mean(row[key] for row in rows)
            lines.append(f"| [{stage['step']:,}]({stage['archive']}/critic_awr_audit.json) | {method} | "
                         f"{avg('edge_mean'):.5f} | {avg('squared_risk'):.5f} | {avg('active_fraction'):.2%} | "
                         f"{avg('local_grad_norm'):.3f} / {avg('push_grad_norm'):.3f} | {avg('critic_grad_norm'):.3f} | "
                         f"{avg('awr_weight_mean'):.3f} | {avg('awr_saturated'):.2%} |")
    last = audited[-1]
    step = last['step']
    b = last['audit']['B']
    period = settings['checkpoint_every']
    regular = [row for row in snapshots if row['cursor'] % period == 0]
    through = [row for row in regular if row['cursor'] <= step]
    if len(stages) >= 3 and len(through) >= 10:
        qrl = [row['metrics']['QRL'] for row in through]
        risk = median(row['value/d_pos_loss'] for row in qrl[-10:])
        lines += ['', f"截至 {step:,} 步，QRL 最近十个千步快照的平方风险中位数为 {risk:.4f}，"
                  f"乘子自峰值 {max(row['value/lam'] for row in qrl):.1f} 变为 {qrl[-1]['value/lam']:.1f}。"
                  '当前策略成功率序列为 ' + ' → '.join(f"{stage['QRL']:.0%}" for stage in stages)
                  + '。单步尺度趋稳，现有评估点还不足以判断策略收敛或续训后的涨跌。']
    if all(row['active_fraction'] == 0 for row in b) and regular and all(
            row['metrics']['B']['value/d_pos_loss'] == 0 for row in regular):
        low = min(row['adv_min'] for row in b)
        high = max(row['adv_max'] for row in b)
        lightest, heaviest = (math.exp(min(settings['alpha'] * adv, math.log(100))) for adv in (low, high))
        edge = mean(row['edge_mean'] for row in b)
        nll = [-row['metrics']['B']['actor/bc_log_prob'] for row in through]
        lines += ['', f"B 的 {len(regular)} 个千步训练快照的铰链罚项均为零。"
                  f"{step:,} 步审计中，B 的平均单步距离为 {edge:.5f} 步，推远损失为 "
                  f"{mean(row['softplus'] for row in b):.3f}，接近零距离对应的 {100 * math.log1p(math.exp(5)):.3f}。"
                  f"AWR 权重范围为 {lightest:.3f}–{heaviest:.3f}。"
                  + (f'日志动作未加权负对数概率的中位数从前十个千步快照的 {median(nll[:10]):.2f} '
                     f'降到最近十个的 {median(nll[-10:]):.2f}。' if len(nll) >= 20 else '')
                  + '这些读数符合 critic 距离塌缩、actor 仍在拟合日志动作的情况。'
                  '逐边总和的尺度和随机批次中的超限梯度是机制线索，各因素的因果贡献仍待单独检验。']
    return lines
