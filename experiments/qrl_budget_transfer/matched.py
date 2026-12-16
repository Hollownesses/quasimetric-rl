"""Evaluation-only control for total squared slack, with no change to training."""
import numpy as np
from .common import OUT,read,save
from .theory import CASES,case,solve


def main():
    data=read(OUT/"graphs/theory.json")
    report={}
    lines=["# 收紧原版预算能解释多少分差变化","","[实验摘要](report.md) · [原始数值](graphs/matched.json)",
        "","固定同一张图、同一查询和边分布。先取各松弛最优解用掉的平方风险 $b'=E[x^2]$，再只把原版 QRL 预算改为 $b'$ 重新求解。分差正值偏向真实短路。这里仅比较完整函数类和线性推远目标，所有计算都在训练以外进行。",
        "","|图|方法|实际平方预算占比 $b'/b$|原版原预算分差|原版匹配后|该方法分差|仅收紧的变化|剩余变化|",
        "|---|---|---:|---:|---:|---:|---:|---:|"]
    labels=dict(u_heavy="U 重权",v_heavy="V 重权",uniform="均匀边",rare="稀有边",long="长路径")
    for name in CASES:
        d,st,b=case(name)
        ref=data[name]["qrl"]["margin"]
        report[name]={}
        for m in ("l4","bt4","bt16"):
            b2=data[name][m]["risk"]["R2"]
            assert 0<b2<=b+1e-10
            matched=solve(d,st,b2,"qrl")
            np.testing.assert_allclose(matched["risk"]["R2"],b2,rtol=1e-8)
            reduced=matched["margin"]
            alt=data[name][m]["margin"]
            delta=reduced-ref
            extra=alt-reduced
            report[name][m]=dict(original=ref,b=b,matched_b=b2,matched=reduced,variant=alt,
                                 budget_delta=delta,residual=extra,duality_gap=matched["duality_gap"])
            lines.append("|%s|%s|%.3f%%|%+.6f|%+.6f|%+.6f|%+.6f|%+.6f|"%
                         (labels[name],dict(l4="L4",bt4="κ=4",bt16="κ=16")[m],
                         100*b2/b,ref,reduced,alt,delta,extra))
            print(name,m,"R2/b %.4f"% (b2/b),"original %+.4f matched %+.4f variant %+.4f"%(ref,reduced,alt))
    lines+=["","“仅收紧的变化”是匹配预算后的原版分差减去原版分差。“剩余变化”是新目标分差减去匹配后的原版分差。两项之和等于总变化。相同的平方风险下仍有差异，说明只调整原版平方预算无法在该用量下重现新几何。此分解依赖选用的匹配准则，不能据此推断神经策略收益的因果来源。"]
    save(OUT/"graphs/matched.json",report)
    (OUT/"matched.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    main()
