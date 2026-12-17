"""Audit paired batches, holdout rows, checkpoint contents and native resets."""
import argparse
from .common import OUT, PREV, HERE, np, save, read, digest


def graph_results():
    gt = OUT/"graphs"
    result = {}
    refs = read(gt/"reference.json")
    for name,theory in refs.items():
        assert np.all(np.diff([x["obj"] for x in theory["trace"]])<=1.e-8)
        row = {"truth":theory["truth"],"exact":theory["trace"][-1]["scaled"]}
        for mode in ("qrl","l4"):
            path = PREV/"graphs"/name/mode
            r = read(path/"end.json")
            assert r["file_sha"]==digest(path/"model.pt")
            row[mode] = r["margin"]
        x0 = read(PREV/"graphs"/name/"qrl/end.json")
        for mode in ("fixed","ar"):
            path = gt/name/mode
            x = read(path/"end.json")
            assert x["sha"]==digest(path/"state.pt")
            assert x["initial"]==x0["initial"] and x["step"]==x0["steps"]
            assert x["query_hash"]==x0.get("query_hash") and abs(x["own"]-theory["b"])<1e-8
            assert abs(sum(x["q"])-1)<1e-8 and min(x["q"])>0
            row[mode] = x["margin"]
            row[mode+"_norm"] = x["calibrated"]
            row[mode+"_mae"] = x["mae"]
            row[mode+"_ratio"] = x["r2"]/theory["b"]
        result[name] = row
    return result


def robustness():
    root = OUT/"graphs"
    rows = []
    for s in (2001,2004,2005):
        folder = root/"long" if s==2001 else root/"replicas"/str(s)
        a,f = [read(folder/m/"end.json") for m in ("ar","fixed")]
        assert a["initial"]==f["initial"] and a["query_hash"]==f["query_hash"]
        for m,v in zip(("ar","fixed"),(a,f)):
            assert v["sha"]==digest(folder/m/"state.pt")
        rows.append(dict(seed=s,init=a["initial"],fixed=f["margin"],ar=a["margin"],
                         ar_calibrated=a["calibrated"],last20=sum(r["margin"]>0 for r in a["trace"][-20:])))
    assert len(set(r["init"] for r in rows))==3
    return rows


def identity(env,records):
    assert [(r["task"],r["episode"]) for r in records]==[(t,k) for t in range(1,6) for k in range(10)]
    keys = ("case",) if env=="pointmaze" else ("initial_sha256","goal_sha256","env_seed","policy_seed")
    return [tuple(r[k] for k in keys) for r in records]


def audit(env,steps=3000,seed=0,modes=("qrl","l4","fixed","ar")):
    table = {}
    tag = None
    labels = {}
    for mode in modes:
        path = OUT/env/f"seed{seed}"/mode/f"step_{steps:05d}"
        meta,chk,test = [read(path/(file+".json")) for file in ("result","checkpoint","evaluation")]
        assert meta["reloaded"] and meta["steps"]==steps==chk["step"]==test["updates"]
        assert test["mode"]==mode and test["env"]==env and meta["seed"]==seed
        assert test["model"]==meta["final"] and meta["sha256"]==chk["sha256"]==digest(path/"state.msgpack")
        assert meta["batches"]==chk["batches"] and meta["trainer"]==digest(HERE/"train.py")
        assert meta["common"]==digest(HERE/"common.py")
        assert test["episodes"]==50 and all(0<v["steps"]<=test["horizon"] for v in test["records"])
        assert all(v["model"]==test["model"] for v in test["records"])
        h = test["holdout"]
        with np.load(path/"heldout.npz") as a:
            np.testing.assert_allclose(np.mean(np.maximum(a["local"]-1,0)**2),h["R2"])
            assert np.isfinite(a["far"]).all()
        current = [meta[k] for k in ("initial","config","batches","data_sha","upstream","pin")]
        current += [test.get("bank"),test["temperature"],test["horizon"],h["ids_sha"],identity(env,test["records"])]
        if tag is None:
            tag = current
        assert tag==current
        history = chk["history"]
        assert max(r["step"] for r in history)==steps
        assert all(np.isfinite(list(r["metrics"].values())).all() for r in history)
        labels[mode] = np.array([bool(r["success"]) for r in test["records"]])
        assert test["successes"]==labels[mode].sum()
        line = dict(successes=test["successes"],tasks=[int(a.sum()) for a in labels[mode].reshape(5,10)],
                    mean_steps=test["mean_steps"],holdout=h,ranking=test.get("ranking"),
                    train_risk=history[-1]["metrics"]["value/d_pos_loss"],scale=meta["scale"],
                    grad_peak=max(x["metrics"]["grad/norm"] for x in history),model=meta["final"])
        if mode in ("fixed","ar"):
            assert meta["agent"]==digest(HERE/"agent.py")
            assert digest(path/"replay.npz")==chk["replay_sha"]
            with np.load(path/"replay.npz") as replay:
                q = replay["q"]
                assert np.isclose(q.sum(),1.) and q.min()>0
            degenerate = sum(x["metrics"]["value/degenerate"] for x in history)
            panel = [x["panel"]["ess"] for x in history if x["panel"]]
            assert min(panel)>=.2-1.e-8 and (mode=="ar" or min(panel)>.99999)
            line.update(degenerate=degenerate,ess_min=min(panel),ess_end=panel[-1],
                        max_err=max(abs(x["metrics"]["value/d_pos_loss"]-.05) for x in history))
        table[mode] = line
    pairs = {m:dict(gained=int(np.sum(labels["ar"] & ~v)),lost=int(np.sum(v & ~labels["ar"])))
             for m,v in labels.items() if m!="ar"}
    long_run = (table["ar"]["successes"]>=table["qrl"]["successes"]+3 and
                table["ar"]["successes"]>table["fixed"]["successes"])
    result = dict(env=env,steps=steps,seed=seed,paired=True,stream=tag[2],scores=table,pairs=pairs,
                  continue_10k=long_run if steps==3000 else None)
    save(OUT/env/f"audit_{steps}.json",result)
    print(env,{k:v["successes"] for k,v in table.items()},pairs,"10k",result["continue_10k"])
    return result


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--env",choices=("powderworld","pointmaze"))
    args = p.parse_args()
    if args.env:
        audit(args.env)
    else:
        report = dict(checks=read(OUT/"tests.json"),graphs=graph_results(),long_seeds=robustness(),
                      environments=[audit(e) for e in ("pointmaze","powderworld")])
        save(OUT/"verified.json",report)

