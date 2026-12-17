"""Restrict the frozen candidate diagnostic to the exact PointMaze reset bank."""
from . import ROOT,OUT,OLD
from .audit import run_path
from experiments.ar_qrl.common import read,save,np
from experiments.feasible_readout_audit.decisions import STARTS,references


def run():
    bank = read(ROOT/"results/ogbench_calibrated_max_v3_20261124/paired_cases.json")["cases"]
    with np.load(STARTS) as snap:
        np.testing.assert_array_equal(snap["case"],[c["name"] for c in bank])
        for key,field in (("source","observation"),("goals","goal")):
            np.testing.assert_allclose(snap[key],[c[field] for c in bank],atol=1.e-6)
    _,_,ref,i,j,sign,masks = references()
    rows = {}
    for label,root,mode in (("ar",OUT,"ar"),("fixed",OUT,"fixed"),("old_ar",OLD,"ar"),("old_fixed",OLD,"fixed")):
        folder = run_path(root,"pointmaze",mode)
        r = read(folder/"evaluation.json")
        picked = {c["case"] for c in r["records"]}
        assert len(picked)==50
        with np.load(folder/"candidates.npz") as f:
            v = f["values"]
        excess = ref[np.arange(len(v)),v.argmin(1)]-ref.min(1)
        delta = (v[:,i]-v[:,j])*sign
        rev = delta< -1.e-4
        np.testing.assert_allclose(excess.mean(),r["ranking"]["mean_excess"])
        rows[label] = []
        for t in range(1,6):
            use = np.array([c["task"]==t for c in bank])
            in_eval = use & np.array([c["name"] in picked for c in bank])
            assert use.sum()==50 and in_eval.sum()==10
            d = dict(task=t,hit50=int((excess[use]==0).sum()),hit10=int((excess[in_eval]==0).sum()),
                     mean_excess10=excess[in_eval].mean(),mean_excess50=excess[use].mean())
            for name,m in masks.items():
                subset = rev[m & use[:,None]]
                d[name] = float(subset.mean()) if subset.size else None
            rows[label].append(d)
        print(label,[(x["hit50"],x["hit10"],round(x["all"],3),x["mean_excess10"]) for x in rows[label]])
    save(OUT/"pointmaze/branches.json",rows)


if __name__=="__main__":
    run()
