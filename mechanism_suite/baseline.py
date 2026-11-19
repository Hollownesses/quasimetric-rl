"""An explicit two-budget neural baseline gate, never used by training."""
from pathlib import Path

from .io import read_json, write_json


def qualify(root, min_seeds=3, min_margin=.01, max_relative_gap=.02, min_output_scale=.99):
    if min_seeds < 1 or min_margin <= 0 or max_relative_gap < 0 or not 0 < min_output_scale <= 1:
        raise ValueError('invalid baseline qualification thresholds')
    root = Path(root)
    matrix = read_json(root / 'matrix.json')
    records, failures = {}, []
    for slot in matrix['runs']:
        if slot.get('label') not in ('qrl', 'qrl_tight'):
            continue
        path = root / slot['path']
        key = (slot['task_id'], slot['seed'])
        group = records.setdefault(key, {})
        if slot['label'] in group:
            failures.append('duplicate baseline slot: ' + slot['path'])
        if not (path/'run.json').exists() or not (path/'evaluation.json').exists():
            failures.append('missing baseline result: ' + slot['path'])
            continue
        group[slot['label']] = (read_json(path/'run.json'), read_json(path/'evaluation.json'))
    pairs = []
    for (task, seed), group in records.items():
        reasons = []
        detail = dict(task_id=task, seed=seed)
        if set(group) != {'qrl','qrl_tight'}:
            reasons.append('both budgets must be present')
        else:
            a, b = group['qrl'][0], group['qrl_tight'][0]
            ca, cb = dict(a['resolved_method_config']), dict(b['resolved_method_config'])
            wide, tight = ca.pop('risk_budget'), cb.pop('risk_budget')
            if not 0 <= tight < wide or ca != cb:
                reasons.append('only risk budget may differ between paired configurations')
            for field in ('task_manifest_hash','sampler_seed','seed','batch_size','sampling','planned_steps','edge_hash','query_hash'):
                if a.get(field) != b.get(field):
                    reasons.append('paired protocol differs: ' + field)
            for label, expected_sign in (('qrl',-1), ('qrl_tight',1)):
                run, evaluation = group[label]
                d = evaluation['diagnostics']['distance']
                gap = d.get('objective_gap_to_full_class_reference')
                relative_gap = None if gap is None else gap / max(1., abs(d['method_reference']['dual_upper']))
                scale = evaluation.get('optimization',{}).get('output_scale',1.)
                detail[label] = dict(risk_budget=d['method_reference']['risk_budget'], risk=d['risk'],
                    margin=d['margin'], raw_margin=d.get('raw_margin',d['margin']),
                    reference_margin=d['method_reference']['margin'], objective_gap=gap,
                    relative_objective_gap=relative_gap, output_scale=scale,
                    bad_probability=evaluation['probes'][0]['bad_probability'])
                if run['method'] != 'qrl' or run['status'] != 'completed' or run.get('evaluation_status') != 'completed':
                    reasons.append(label + ': training/evaluation not completed QRL')
                if run.get('budget_changed') or run['steps'] != run['planned_steps'] or evaluation['evaluated_steps'] != run['steps']:
                    reasons.append(label + ': not the frozen training endpoint')
                if expected_sign * d['method_reference']['margin'] <= 0:
                    reasons.append(label + ': reference does not distinguish the budgets')
                if min(expected_sign*d['margin'], expected_sign*d.get('raw_margin',d['margin'])) < min_margin:
                    reasons.append(label + ': raw/final decision margin insufficient or wrong')
                if not d.get('risk_within_budget'):
                    reasons.append(label + ': squared-risk budget exceeded')
                if relative_gap is None or not -1e-7 <= relative_gap <= max_relative_gap:
                    reasons.append(label + ': reference objective gap too large or unavailable')
                if not min_output_scale <= scale <= 1.:
                    reasons.append(label + ': feasibility recovery too large')
                if not evaluation['execution']['proper']:
                    reasons.append(label + ': execution is not proper')
                expected_bad = 1. if expected_sign < 0 else 0.
                if evaluation['probes'][0]['bad_probability'] != expected_bad:
                    reasons.append(label + ': actual policy disagrees with the required budget response')
        detail.update(passed=not reasons, reasons=reasons)
        pairs.append(detail)
    for task in {task for task, _ in records}:
        if sum(1 for t, _ in records if t == task) < min_seeds:
            failures.append('insufficient independent initialization seeds: '+task)
    if not records:
        failures.append('no baseline pairs')
    result = dict(passed=not failures and all(p['passed'] for p in pairs),
                  thresholds=dict(min_seeds=min_seeds, min_margin=min_margin,
                  max_relative_gap=max_relative_gap, min_output_scale=min_output_scale),
                  failures=failures, pairs=pairs,
                  scope='same-graph two-budget qualification; not a global neural optimum or OGBench transfer claim')
    write_json(root/'baseline_qualification.json', result)
    lines = ['# 同图双预算基线验收', '', '结果：'+('通过' if result['passed'] else '未通过'), '',
             '要求固定终点、配对配置与采样一致、参考和实际排序相符、风险可行、目标差受控；所有种子保留。', '',
             '| seed | 方法 | 风险预算 | 实测风险 | 原始分差 | 最终分差 | 参考目标差 | 输出缩放 |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    for pair in pairs:
        for label in ('qrl','qrl_tight'):
            if label in pair:
                values = [pair[label][k] for k in ('risk_budget','risk','raw_margin','margin','objective_gap','output_scale')]
                lines.append('| %s | %s | %s |' % (pair['seed'], label, ' | '.join('—' if v is None else '%.7g'%v for v in values)))
        if pair['reasons']:
            lines.extend(['', 'seed %s：%s' % (pair['seed'], '; '.join(pair['reasons'])), ''])
    lines.extend(['', '负分差表示选较长路径；正分差表示选较短路径。统一正缩放在当前等首步成本图上不改变排序。', '',
                  '验收只说明所列图与配置能稳定区分两个预算，不等于已达到完整函数类参考最优解。', ''])
    (root/'baseline_qualification.md').write_text('\n'.join(lines),encoding='utf-8')
    return result
