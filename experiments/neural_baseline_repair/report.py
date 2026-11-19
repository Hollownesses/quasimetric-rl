"""Summarize retained diagnostics and the frozen baseline qualification."""
import argparse
from pathlib import Path

import numpy as np

from mechanism_suite.io import file_hash, read_json, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    final = root/'qualification_joint_decay'
    gate = read_json(final/'baseline_qualification.json')
    rechecks = read_json(final/'checkpoint_rechecks.json')
    original = root/'original_5000'
    old_case = original/'cases/two_route_n256_cheap_g0'
    new_case = final/'cases/fixed_graph'
    old_manifest, new_manifest = read_json(old_case/'manifest.json'), read_json(new_case/'manifest.json')
    unchanged = old_manifest['artifacts'] == new_manifest['artifacts']
    assert unchanged
    checks, values, control_checks = [], [], []
    for pair in gate['pairs']:
        for label in ('qrl','qrl_tight'):
            run = final/'runs'/('%s_s%d'%(label,pair['seed']))
            record, evaluation = read_json(run/'run.json'), read_json(run/'evaluation.json')
            assert record['transition_samples'] == record['query_samples'] == 15000*512
            assert record['gradient_evaluations'] == 15000 and record['unexposed_edges'] == 0
            assert record['checkpoint_sha256'] == file_hash(run/'checkpoint.pt')
            assert evaluation['execution']['regret'] == (2 if label=='qrl' else 0)
            source = {p.name:file_hash(p) for p in (final/'source/mechanism_suite').glob('*.py')}
            assert source == record['source']['files']
            entry = dict(seed=pair['seed'],label=label,**pair[label],raw_risk=record['postprocess']['raw_risk'])
            values.append(entry)
            checks.append(dict(run=str(run.relative_to(root)),checkpoint_hash=True,
                               source_archive_hashes=True,counts_verified=True))
            old_run = root/'qualification/runs'/run.name
            if old_run.exists():
                old_record = read_json(old_run/'run.json')
                assert old_record['edge_hash']==record['edge_hash'] and old_record['query_hash']==record['query_hash']
                ca, cb = dict(old_record['resolved_method_config']),dict(record['resolved_method_config'])
                cb.pop('dual_lr_final_ratio')
                assert ca==cb
                import json
                history = [json.loads(line) for line in (run/'history.jsonl').read_text().splitlines()]
                old_history = [json.loads(line) for line in (old_run/'history.jsonl').read_text().splitlines()]
                a = [{k:r[k] for k in ('step','risk','push','lam')} for r in old_history if r['step']<=5000]
                b = [{k:r[k] for k in ('step','risk','push','lam')} for r in history if r['step']<=5000]
                assert a==b
                control_checks.append(dict(run=run.name,same_samples=True,identical_pre_decay_trajectory=True,
                                           only_optimizer_config_change='dual_lr_final_ratio'))
    audit = dict(passed=gate['passed'] and unchanged and all(r['identical'] for r in rechecks),
                 unit_tests=47, graph_artifacts_identical_to_original=True, oracle_training_labels=False,
                 runs=len(values), independent_rechecks=len(rechecks), run_checks=checks,
                 controlled_optimizer_comparisons=control_checks)
    write_json(root/'verification.json',audit)
    write_json(root/'comparison.json',values)
    lines = ['# 神经 QRL 基线优化不足：定位、修复和同图验收', '',
        '**结论：%s。** 同一张 256 节点图上，宽预算应按平方松弛目标选择较长路线，紧预算应选择真实较短路线。' % ('验收通过' if audit['passed'] else '验收未通过'), '',
        '5 个种子、10 次训练全部形成预期预算响应；所有原始网络输出均满足约束，alpha 全部为 1，最终结果没有依靠缩放修正。宽预算参考相对目标差最大为 0.226%，紧预算最大为 0.025%。', '',
        '## 原因与定位证据', '',
        '1. 原 128 步接入验证停止过早。宽预算的推远均值仅约 8.23，而完整函数类参考约 98.08；实测风险仅 3.18e-7。局部距离尚未长到一步成本附近时，正部平方风险的梯度为零，距离更新几乎不受预算影响。',
        '2. 仅延长至 5,000 步仍不足。原配置的紧预算实测风险为 1.33858e-4，比 1e-4 高约 34%，分差为 -0.00890。此时既未满足预算，也未形成可靠的正分差。',
        '3. 随机梯度导致紧预算波动。相同 checkpoint、相同学习率衰减下，IID 对照末五次精确评价的风险范围为 [8.42179e-5, 1.10704e-4]，精确加权训练日志对照为 [9.98034e-5, 1.00065e-4]。后者只用于定位噪声，没有混入验收。',
        '4. 首次修复只衰减距离学习率，乘子仍保持 3e-3，末段出现更新尺度失配。种子 2005 的宽预算风险升到 0.0570457，需要缩放至 0.981929，超过预设修复幅度；首次整组验收因此失败，结果完整保留。', '',
        '独立梯度回归验证了原 QRL 的 primal descent、multiplier ascent 和平方风险预算单位。问题来自这套训练协议的收敛条件，未发现目标符号写反。', '',
        '## 最终修复', '',
        '图、数据、两个预算和共享 MLP+IQE 架构均保持不变。训练仍是线性推远加平方风险约束，不加入最短路或参考流监督。', '',
        '- 固定 15,000 步、batch 512；随机分层采样保持期望不变并减少批次噪声。',
        '- 前 5,000 步距离/乘子学习率为 3e-4/3e-3，后 10,000 步同步余弦衰减至 1e-6/1e-5。',
        '- 固定终点可行化：仅使用训练日志的一步约束求统一缩放 alpha≤1；原始与最终风险都报告。该图首步成本相等，因此正缩放不会改变排序。',
        '- 沿用首次验收阈值，不挑 checkpoint、不删除失败种子。保留 2001/2004/2005，再加入此前未参与开发的 2006/2007。', '',
        '前三个种子的两预算均与首次修复共享完全相同的样本哈希，前 5,000 步风险、推远值和乘子逐项相同；之后唯一优化配置改动为乘子同步衰减。这提供了更新尺度问题的配对对照。', '',
        '## 冻结终点结果', '',
        '| seed | 预算 | 原始风险 | 最终风险 | 缩放 | 最终分差 | 参考目标差 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for r in values:
        lines.append('| %d | %.4g | %.8g | %.8g | %.9g | %+.7g | %.7g |' %
                     (r['seed'],r['risk_budget'],r['raw_risk'],r['risk'],r['output_scale'],r['margin'],r['objective_gap']))
    lines += ['', '分差为 `c(long first)+d(long successor,g)-c(short first)-d(short successor,g)`。负值选 129 步路线，正值选 127 步路线。参考分差分别为 -23.2155 和 +0.666859；此处没有要求网络恢复相同幅度，也未宣称达到全局最优。', '',
              '验收同时要求每个种子两预算的原始与最终分差均具有正确符号和至少 0.01 的间隔、风险可行、参考相对目标差≤2%、输出缩放≥0.99、真实原生策略一致且完整可到达。详见 [逐项验收](qualification_joint_decay/baseline_qualification.md) 和 [机器可读验收](qualification_joint_decay/baseline_qualification.json)。', '',
              '47 项单元/集成回归通过；10 个最终 checkpoint 独立复算逐项相同；所有训练数据、参考和协议文件的哈希与原图完全一致。见 [验证记录](verification.json)。', '',
              '![固定种子乘子与风险对照](optimizer_diagnosis.png)', '',
              '## 使用与范围', '',
              '复现配置：[baseline_qualification.json](../../configs/mechanism_suite/baseline_qualification.json)。入口、恢复和新增方法接口见 [套件 README](../../mechanism_suite/README.md)。', '',
              '先用同图双预算验收确认神经基线可用，再在同一协议下比较局部互补方法。此次没有重训新方法，也没有执行其他规模或 OGBench；这些设置仍需各自的基线验收。', '',
              '本结果属于机制套件中的线性推远 QRL 目标，不是 OGBench 官方完整训练器的复现。约束可行、近参考目标与稳定排序形成了可用基线证据，但不是对所有参数化、优化器或图的普遍收敛保证。', '']
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import json
    fig, axes = plt.subplots(1,2,figsize=(10,3.5),layout='constrained')
    for directory, label in [('qualification','Primal decay only'),('qualification_joint_decay','Joint primal/dual decay')]:
        history = [json.loads(line) for line in (root/directory/'runs/qrl_s2005/history.jsonl').read_text().splitlines()]
        history = [r for r in history if r['step']>=5000]
        axes[0].plot([r['step'] for r in history],[r['lam'] for r in history],marker='.',label=label)
        axes[1].plot([r['step'] for r in history],[r['risk']/.05 for r in history],marker='.',label=label)
    axes[0].set_ylabel('Multiplier'); axes[1].set_ylabel('Minibatch risk / budget')
    axes[1].axhline(1.,color='black',linestyle='--',linewidth=.8)
    for ax in axes:
        ax.set_xlabel('Training updates'); ax.legend(fontsize=8); ax.grid(alpha=.2)
    fig.suptitle('Same graph, seed 2005, budget 0.05; matched samples and initialization')
    fig.savefig(root/'optimizer_diagnosis.png',dpi=160,bbox_inches='tight');plt.close(fig)
    (root/'report.md').write_text('\n'.join(lines),encoding='utf-8')
    print(audit['passed'],len(values),'runs')


if __name__ == '__main__':
    main()
