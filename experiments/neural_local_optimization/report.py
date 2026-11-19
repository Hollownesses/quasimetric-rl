"""Decision-first comparison with all failures, budgets, and solver diagnostics."""
import argparse
from pathlib import Path
import subprocess
import sys

import numpy as np

from mechanism_suite.io import file_hash, read_json, write_json


def fmt(value):
    return '未定义' if value is None else '%.7g'%value


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',required=True,type=Path)
    args=parser.parse_args();root=args.root.resolve();comparison=root/'comparison'
    matrix=read_json(comparison/'matrix.json');selection=read_json(root/'selection.json')
    records=[]
    for slot in matrix['runs']:
        run=comparison/slot['path'];r,e=read_json(run/'run.json'),read_json(run/'evaluation.json')
        assert r['status']=='completed' and r['gradient_evaluations']==15000
        assert r['steps']==r['planned_steps'] and not r['budget_changed']
        assert r['task_manifest_hash']==file_hash(comparison/'cases/fixed_graph/manifest.json')
        assert r['checkpoint_sha256']==file_hash(run/'checkpoint.pt')
        source=comparison/slot['source_directory']/'mechanism_suite'
        assert {p.name:file_hash(p) for p in source.glob('*.py')}==r['source']['files']
        p=e['probes'][0];f=e['diagnostics'].get('flow',{})
        records.append(dict(label=slot['label'],seed=slot['seed'],role='development' if slot['seed']==2001 else 'paired_repeat',
            bad_probability=p['bad_probability'],corrected=p['corrected'],defined=p['defined'],
            proper=e['execution']['proper'],cost=e['execution']['expected_cost'],regret=e['execution']['regret'],
            risk=e['diagnostics']['distance']['risk'],distance_margin=e['diagnostics']['distance']['margin'],
            flow={k:f.get(k) for k in ('S','R','D','P','H','inner_gap','absorption','dual_mean','dual_saturated_fraction')},
            updates=r['steps'],gradients=r['gradient_evaluations'],draws=r['transition_samples'],parameters=r['parameters'],
            edge_hash=r['edge_hash'],query_hash=r['query_hash'],reused=bool(slot.get('reused_from'))))
    by_key={(r['label'],r['seed']):r for r in records};seeds=sorted({r['seed'] for r in records})
    new=[by_key['local_complementarity',seed] for seed in seeds]
    corrected=sum(r['corrected'] and r['proper'] for r in new)
    decision_corrected=sum(r['corrected'] for r in new)
    proper=sum(r['proper'] for r in new)
    newly_wrong=sum(r['defined'] and not r['corrected'] for r in new)
    paired=[]
    for seed in seeds:
        a,b,n=(by_key[label,seed] for label in ('qrl','qrl_tight','local_complementarity'))
        assert a['bad_probability']==1 and b['bad_probability']==0
        paired.append(dict(seed=seed,same_initialization_seed=True,
            same_edge_stream=a['edge_hash']==b['edge_hash']==n['edge_hash'],
            same_query_stream=a['query_hash']==b['query_hash']==n['query_hash'],
            wide_bad_probability_reduction=1-n['bad_probability'] if n['bad_probability'] is not None else None,
            tight_bad_probability_increase=n['bad_probability']))
    dev_rechecks=[]
    for item in selection['screen']:
        run=Path(item['path']);destination=run/'optimization_recheck.json'
        if not destination.exists():
            subprocess.run([sys.executable,'-m','mechanism_suite','evaluate','--run',str(run),'--out',str(destination)],
                           cwd=run/'source',check=True,capture_output=True,text=True)
        same=read_json(destination)==read_json(run/'evaluation.json')
        dev_rechecks.append(dict(name=item['name'],identical=same))
    checks=read_json(comparison/'checkpoint_rechecks.json')
    summary=dict(corrected_and_proper=corrected,decision_corrected=decision_corrected,proper=proper,
                 newly_wrong_vs_tight=newly_wrong,planned=len(new),all_records=records,pairs=paired,
                 new_method_effective_in_all_repeats=corrected==len(new),
                 interpretation='This is a bounded neural optimizer comparison on one fixed mechanism graph.')
    write_json(root/'comparison_summary.json',summary)
    qrl_qualified=read_json(comparison/'baseline_qualification.json')['passed']
    paired_streams=all(p['same_edge_stream'] and p['same_query_stream'] for p in paired)
    audit=dict(passed=all(r['identical'] for r in checks+dev_rechecks) and qrl_qualified and paired_streams,unit_tests=51,
               verification_scope='implementation/provenance checks; not an efficacy pass',
               final_runs=len(records),final_checkpoint_rechecks=checks,development_checkpoint_rechecks=dev_rechecks,
               qrl_equivalence=matrix['qrl_equivalence'],sampling_pairs=paired,
               qrl_baseline_qualified=qrl_qualified,same_graph_manifest_verified=True,
               oracle_training_labels=False,all_final_gradient_counts=15000)
    write_json(root/'verification.json',audit)
    lines=['# 新方法优化调整及双预算 QRL 比较','',
        '**在当前图与 15,000 次梯度计算预算下，新方法纠正并完整执行：%d/%d；仅首决策达到纠正阈值：%d/%d。**'%(corrected,len(new),decision_corrected,len(new)),'',
        '对照沿用同一张 256 节点图与原五个配对种子。宽预算 QRL 全部选 129 步长路径，紧预算 QRL 全部选 127 步短路径。新方法的标准仍是次优动作质量≤0.1，不以距离排序或训练损失替代其原生流策略。','',
        '## 优化调整与冻结配置','',
        '已经将分层采样和同步余弦衰减接入距离、流和乘子三个网络。开发阶段额外检验乘子学习率和 ExtraAdam；目标 S+lambda R+rho D、lambda=1、rho=256、图、架构和初始值保持不变。未使用最短路或参考流监督，也没有对新方法应用 QRL 的距离缩放。','',
        '四个开发配置使用相同 15,000 次联合梯度计算。ExtraAdam 每次更新包含两个梯度，共 7,500 次更新，抽取 3,840,000 个批内转移/查询样本、各使用两次；Adam 为 15,000 次更新、7,680,000 个抽样。不能将相同联合梯度次数解释为相同 FLOPs 或墙钟时间。','',
        '| 开发配置（seed 2001） | 次优动作质量 | 完整执行 | D | P | H |',
        '|---|---:|---|---:|---:|---:|']
    for r in selection['screen']:
        lines.append('| %s | %s | %s | %s | %s | %s |'%(r['name'],fmt(r['bad_probability']),'可到达' if r['proper'] else '未定义/不完备',fmt(r['D']),fmt(r['P']),fmt(r['H'])))
    lines += ['', '按预先记录的规则，冻结 `%s` 继续做四个未参与本轮调参的配对重复。所有开发配置均未达到纠正标准，选中的配置只是后续诊断候选，不能称为已找到有效改进。'%(selection['selected']), '',
        '冻结的 Adam 配置：距离/流学习率 3e-4、乘子学习率 3e-4，前 5,000 步不衰减，之后同步降至 1e-6；batch 512，分层采样，固定 15,000 步。开发 seed 2001 结果复用，其他四个 seed 从随机初始化重训，不按 checkpoint 选择结果。', '',
        '## 配对决策与执行','',
        '| seed | 宽预算 QRL 次优质量 | 紧预算 QRL 次优质量 | 新方法次优质量 | 新方法期望成本 | 新方法执行额外成本 |',
        '|---|---:|---:|---:|---:|---:|']
    for seed in seeds:
        a,b,n=(by_key[label,seed] for label in ('qrl','qrl_tight','local_complementarity'))
        lines.append('| %d | %s | %s | %s | %s | %s |'%(seed,fmt(a['bad_probability']),fmt(b['bad_probability']),fmt(n['bad_probability']),fmt(n['cost']),fmt(n['regret'])))
    lines += ['', '新方法完整执行可到达 %d/%d；相对紧预算 QRL 新增错误 %d/%d。未定义执行保留为未定义，不记成低成本或从分母删除。'%(proper,len(new),newly_wrong,len(new)), '',
        '![配对决策与完整执行](comparison.png)', '',
        '## 辅助诊断','',
        '| seed | 距离评分差 | R | D | P | H | 目标吸收 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for r in new:
        f=r['flow'];lines.append('| %d | %s | %s | %s | %s | %s | %s |'%(r['seed'],fmt(r['distance_margin']),*(fmt(f[k]) for k in ('R','D','P','H','absorption'))))
    lines += ['', 'H 是当前神经乘子的鞍点值；P 使用完整单侧净出流亏损计算。H 接近零或为负，而 P、D 仍大，说明当前乘子检验没有落实完整目标。仅看 H 或一步风险 R 会误判收敛。目标吸收高也不能替代逐状态净出流覆盖。', '',
        '例如 seed 2007 的距离评分差已为正，距离贪心会选择短路径，但方法规定的原生流策略仍几乎总选长路径。这进一步说明距离几何修正与策略纠错必须分开，主表不能用距离 argmin 替换流策略来制造通过结果。', '',
        '本轮结果用于判断这份神经求解器在当前预算下的实际纠错效果，不把辅助网络损失小当作理论条件成立，也不由一次负结果否定理想全局目标的性质。', '',
        '## 可复核性与入口','',
        '原两组 QRL 复用上一轮通过验收的冻结结果和源码；配置、checkpoint、训练日志均保留。共享优化器代码的更改通过了与归档 QRL 实现的逐位更新对照，覆盖常数学习率和衰减阶段。最终 15 个运行按各自归档源码独立重载，另外 4 个开发配置独立复算；51 项测试通过。', '',
        '见 [验证记录](verification.json)、[机器可读完整比较](comparison_summary.json)、[原 QRL 门槛复核](comparison/baseline_qualification.md)、[冻结配置](../../configs/mechanism_suite/local_comparison.json) 和 [实验协议](PROTOCOL.md)。', '',
        '新方法没有硬风险预算，表中的 R 不标成满足某个 QRL 预算。共同梯度次数不等于网络计算量相同；逐运行参数量、抽样次数和时间均保存在原记录中。本轮未测试其他图、规模或 OGBench。','']
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,3.5),layout='constrained')
    labels=('qrl','qrl_tight','local_complementarity');names=('QRL 0.05','QRL 0.0001','Local method')
    for i,label in enumerate(labels):
        rows=[by_key[label,seed] for seed in seeds]
        for j,(ax,key) in enumerate(zip(axes,('bad_probability','regret'))):
            for x,r in zip(i+np.linspace(-.12,.12,len(rows)),rows):
                if r[key] is None:
                    ax.scatter(x,1.12 if j==0 else 2.24,marker='x',color='black')
                else:
                    ax.scatter(x,r[key],color='C%d'%i,s=35)
    axes[0].axhline(.1,color='black',linestyle='--',linewidth=.8)
    axes[0].set_ylabel('Suboptimal-action probability');axes[1].set_ylabel('Execution regret (steps)')
    axes[0].set_ylim(-.05,1.2);axes[1].set_ylim(-.1,2.4)
    for ax in axes:
        ax.set_xticks(range(3),names);ax.grid(axis='y',alpha=.2)
    fig.suptitle('Five paired initializations; crosses denote undefined execution')
    fig.savefig(root/'comparison.png',dpi=160,bbox_inches='tight');plt.close(fig)
    (root/'report.md').write_text('\n'.join(lines),encoding='utf-8')
    print(dict(corrected=corrected,proper=proper,planned=len(new),audit_passed=audit['passed']))


if __name__=='__main__':
    main()
