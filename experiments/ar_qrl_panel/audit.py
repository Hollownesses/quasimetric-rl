"""Recheck pairing, joint outcomes, support size, and the declared continuation rule."""
import argparse
from . import OUT,OLD,HERE
from experiments.ar_qrl.common import np,read,save,digest
from experiments.ar_qrl.audit import identity


def run_path(root,env,mode,steps=3000):
    return root/env/"seed0"/mode/f"step_{steps:05d}"


def summarize(history):
    panel = [entry for entry in history if entry["step"]>50]
    count = sum(t["n"] for t in panel)
    def mean(k):
        return sum(t["metrics"][k]*t["n"] for t in panel)/count
    assert all(np.isfinite(list(t["metrics"].values())).all() for t in history)
    return dict(n=count,mean_active=mean("active"),exact_pct=100*mean("exact"),mean_unique=mean("unique"),
        degenerate=int(round(mean("degenerate")*count)),max_err=max(t["max_risk_error"] for t in panel),
        grad_peak=max(t["max_grad"] for t in panel),pull_ess=mean("pull_ess"),ess=mean("qess"),
        end_train_risk=panel[-1]["metrics"]["risk"],end_scale=panel[-1]["metrics"]["value/scale"],
        end_scale_range=panel[-1]["scale_range"],min_ess=min(t["panel"]["ess"] for t in panel),
        time=panel[-1]["seconds"])


def audit(env,steps=3000):
    kinds = [("ar",OUT,"ar"),("fixed",OUT,"fixed")]
    if steps==3000:
        kinds += [(m,OLD,m) for m in ("qrl","l4")]+[("prior_"+m,OLD,m) for m in ("ar","fixed")]
    cases = {}
    scores = {}
    traces = {}
    signatures = []
    for key,root,mode in kinds:
        d = run_path(root,env,mode,steps)
        result = read(d/"result.json")
        e = read(d/"evaluation.json")
        assert e["model"]==result["final"] and e["env"]==env and e["mode"]==mode
        assert result["steps"]==e["updates"]==steps and e["episodes"]==50 and result["reloaded"]
        assert e["seed"]==result["seed"]==0 and result["sha256"]==digest(d/"state.msgpack")
        assert all(r["model"]==e["model"] and 0<r["steps"]<=e["horizon"] for r in e["records"])
        order = identity(env,e["records"])
        h = e["holdout"]
        sig = [result[x] for x in ("initial","config","data_sha","pin","upstream","batches")]
        sig.extend([order,e.get("bank"),e["temperature"],e["horizon"],h["ids_sha"]])
        signatures.append(sig)
        with np.load(d/"heldout.npz") as f:
            z = np.maximum(f["local"]-1,0)**2
            assert np.isfinite(z).all() and np.isfinite(f["far"]).all()
            np.testing.assert_allclose(np.mean(z),h["R2"])
        arr = np.asarray([bool(r["success"]) for r in e["records"]])
        assert arr.sum()==e["successes"]
        cases[key] = arr.reshape(5,10)
        scores[key] = dict(successes=int(arr.sum()),by_task=cases[key].sum(1).tolist(),
            mean_steps=e["mean_steps"],holdout=h,ranking=e.get("ranking"),model=e["model"])
        if root!=OUT:
            continue
        chk = read(d/"checkpoint.json")
        assert chk["slot"]=="" and chk["step"]==steps and chk["sha256"]==result["sha256"]
        assert chk["hashes"]==result["hashes"] and chk["warmup"]==result["warmup_hash"]
        assert result["fit_sha"]==chk["meta"]["sources"]["train.py"] and result["warmup"]==50
        assert chk["batches"]==result["batches"] and chk["replay_sha"]==digest(d/"replay.npz")
        assert result["rows"]==1024 and abs(result["endpoint_risk"]-.05)<1e-7
        assert result["sources"]["model.py"]==digest(HERE/"model.py")
        assert result["sources"]["train.py"]==digest(HERE/"train.py")
        assert result["sources"]["panel.py"]==digest(HERE.parent/"ar_qrl/panel.py")
        assert chk["history"][3]["chain"]==read(OUT/env/"test.json")["first_panel"]
        with np.load(d/"replay.npz") as f:
            w = f["q"]
            assert w.min()>0 and len(w)==512 and np.isclose(w.sum(),1.)
            if key=="fixed":
                np.testing.assert_array_equal(w,np.full(512,1./512))
        if steps==10000:
            source = read(run_path(OUT,env,mode)/"checkpoint.json")
            assert chk["history"][:len(source["history"])]==source["history"]
        traces[key] = chk
        stats = summarize(chk["history"])
        assert stats["n"]==steps-50 and stats["min_ess"]>=.2-1e-8
        assert stats["max_err"]<=1e-5 and not stats["degenerate"]
        scores[key].update(train=stats)
    assert all(s==signatures[0] for s in signatures)
    a,b = traces["ar"],traces["fixed"]
    assert a["warmup"]==b["warmup"] and a["hashes"]["chain"]==b["hashes"]["chain"]
    assert a["hashes"]["weight_chain"]!=b["hashes"]["weight_chain"]
    assert len(a["history"])==len(b["history"])
    for l,r in zip(a["history"],b["history"]):
        assert l["step"]==r["step"] and l["chain"]==r["chain"]
        if l["step"]<=50:
            assert l["metrics"]==r["metrics"]
    pairs = {}
    for mode,c in cases.items():
        if mode=="ar":
            continue
        gained = cases["ar"] & ~c
        lost = c & ~cases["ar"]
        pairs[mode] = dict(gained=int(gained.sum()),lost=int(lost.sum()),
             both=int((c & cases["ar"]).sum()),neither=int((~c & ~cases["ar"]).sum()),
             gain_by_task=gained.sum(1).tolist(),loss_by_task=lost.sum(1).tolist(),
             net=int(gained.sum()-lost.sum()))
    ok = None if steps!=3000 else (pairs["fixed"]["net"]>0 and pairs["qrl"]["net"]>=3)
    item = dict(env=env,steps=steps,paired=True,panel_digest=a["hashes"]["chain"],batches=a["batches"],
                warmup=a["warmup"],scores=scores,pairs=pairs,extend=ok)
    save(OUT/env/f"audit_{steps}.json",item)
    print(env,steps,{k:s["successes"] for k,s in scores.items()},pairs["fixed"],"extend",ok,flush=True)
    return item


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--env",choices=("pointmaze","powderworld"))
    p.add_argument("--steps",type=int,default=3000)
    args = p.parse_args()
    if args.env:
        audit(args.env,args.steps)
    else:
        records = [audit(e,args.steps) for e in ("pointmaze","powderworld")]
        save(OUT/f"verified_{args.steps}.json",records)
