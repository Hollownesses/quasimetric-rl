"""Structural and numerical checks for a fresh reproduction."""
from .common import ROOT,HERE,OUT,METHODS,read,save,digest,statistics
from .theory import CASES,SCAN,case,shortest_to_goal,summarize
import argparse
import numpy as np


def theoretical():
    table=read(OUT/"graphs/theory.json")
    max_error=0.
    for name in CASES:
        d,st,b=case(name)
        for mode in SCAN:
            r=table[name][mode]
            assert abs(r["risk"]["own"]/b-1)<1e-7
            v=np.array(r["inflation"])
            goal=shortest_to_goal(d,d.goals[0],d.costs+v)
            np.testing.assert_allclose(goal,r["distances"],rtol=1e-10)
            np.testing.assert_allclose(d.mu[0]@goal,r["dual"],atol=1e-7)
            max_error=max(max_error,r["duality_gap"])
        if name=="long":
            assert table[name]["bt4"]["margin"]<0 and table[name]["bt16"]["margin"]>0
    return dict(references=len(CASES)*len(SCAN),max_gap=max_error)


def neural():
    checks={}
    theoretical_rows=read(OUT/"graphs/theory.json")
    for name in CASES:
        d,st,b=case(name)
        runs=[]
        for method in (*METHODS,"bt16"):
            folder=OUT/"graphs"/name/method
            r=read(folder/"end.json")
            assert r["file_sha"]==digest(folder/"model.pt") and r["initial"]!=r["trained"]
            assert r["steps"]==(15000 if name=="long" else 10000 if name.endswith("heavy") else 12000)
            with np.load(folder/"trace.npz") as arc:
                if name=="long":
                    edge,values=np.split(arc["edge_values"][-1],[d.e])
                else:
                    v=arc["fields"][-1]
                    edge,values=v[d.src,d.dst],v[:,5]
            y=summarize(d,st,b,method,edge,values)
            target=theoretical_rows[name][method]
            np.testing.assert_allclose(target["margin"],r["target"],atol=1e-8)
            np.testing.assert_allclose(y["score"],r["score"],atol=1e-7)
            np.testing.assert_allclose(y["margin"],r["margin"],atol=1e-8)
            np.testing.assert_allclose(y["risk"]["own"],r["risk"]["own"],atol=1e-9)
            runs.append(r)
        for k in ["initial","steps","seed"]+(["query_hash","edge_hash"] if name=="long" else []):
            assert len({r[k] for r in runs})==1
        checks[name]=dict(seed=runs[0]["seed"],initial=runs[0]["initial"],steps=runs[0]["steps"],
                         decisions_agree=sum(r["decision"]==theoretical_rows[name][r["method"]]["decision"] for r in runs),
                         margins={r["method"]:r["margin"] for r in runs})
    return checks


def check_ranking():
    """Recompute the fixed-candidate diagnostic and separate the rollout start subset."""
    from experiments.feasible_readout_audit.decisions import STARTS,references
    from experiments.neural_feasible_readout.evaluate import BANK
    bank=read(BANK)["cases"]
    with np.load(STARTS) as f:
        np.testing.assert_array_equal(f["goals"],[r["goal"] for r in bank])
        np.testing.assert_allclose(f["source"],[r["observation"] for r in bank],atol=1e-8)
    _,_,ref,i,j,sign,masks=references()
    out={}
    for m in (*METHODS,"bt16"):
        path=OUT/"pointmaze"/"seed0"/m
        with np.load(path/"candidate_values.npz") as arc:
            v=arc["values"]
        delta=(v[:,i]-v[:,j])*sign
        best=ref[np.arange(len(ref)),v.argmin(1)]==ref.min(1)
        eval_row=read(path/"evaluation.json")
        for key,mask in masks.items():
            np.testing.assert_allclose((delta[mask]<-1e-4).mean(),eval_row["ranking"][key]["reverse"])
        np.testing.assert_allclose(best.mean(),eval_row["ranking"]["best"])
        out[m]={}
        for task in range(1,6):
            records=[r for r in eval_row["records"] if r["task"]==task]
            t=np.array([ix for ix,r in enumerate(bank) if r["task"]==task])
            assert [bank[i]["name"] for i in t[:10]]==[r["case"] for r in records]
            def subset(idx):
                g=delta[idx][masks["all"][idx]]
                return dict(starts=len(idx),pairs=len(g),reverse=(g< -1e-4).mean(),best=best[idx].mean())
            out[m][task]=dict(full=subset(t),paired=subset(t[:10]),successes=sum(r["success"] for r in records))
    save(OUT/"pointmaze"/"task_ranking.json",out)


def bench(env):
    from .bench import PIN,UPSTREAM
    base=OUT/env
    test=read(base/"unit.json")
    assert test["kappa1_exact"] and test["local_gradients"]
    rows={}
    match=[]
    decisions={}
    gradients=read(base/"gradients.json")
    actor=read(base/"actor_probe.json") if env=="powderworld" else None
    for mode in (*METHODS,"bt16"):
        folder=base/"seed0"/mode
        v=read(folder/"result.json")
        score=read(folder/"evaluation.json")
        assert v["pin"]==PIN and v["upstream"]==digest(UPSTREAM/"impls/agents/qrl.py")
        assert v["trainer"]==digest(HERE/"bench.py")
        assert v["method"]==mode==score["mode"] and v["env"]==env==score["env"]
        assert v["seed"]==score["seed"]==0
        assert v["sha256"]==digest(folder/"state.msgpack")
        assert v["initial"]==test["initial"] and v["reloaded"] and v["final"]==score["model"]
        assert v["steps"]==1000 and v["history"][-1]["step"]==1000 and v["loss"]==digest(HERE/"agent.py")
        assert score["episodes"]==50 and sum(x["success"] for x in score["records"])==score["successes"]
        assert all(1<=x["steps"]<=score["horizon"] for x in score["records"])
        assert all(x["success"] or x["steps"]==score["horizon"] for x in score["records"])
        assert [(x["task"],x["episode"]) for x in score["records"]]==[(t,i) for t in range(1,6) for i in range(10)]
        assert gradients[mode]["model"]==v["final"] and gradients[mode]["checked_batches"]==16
        if actor is not None:
            assert actor[mode]["model"]==v["final"]
            with np.load(base/"actor_probe.npz") as arc:
                for j,row in enumerate(actor[mode]["stages"]):
                    u=arc[mode][arc["phase"]==j]
                    assert len(u)==row["count"] and np.mean(np.abs(u)<.01)==row["near_zero"]
        else:
            assert score["ranking"]["all"]["n"]==876214
            assert score["ranking"]["wall"]["n"]==341687
            assert score["horizon"]==1000 and score["temperature"]==0
        with np.load(folder/"probe.npz") as archive:
            probe=statistics(np.maximum(archive["local"]-1,0),v["config"]["eps"],mode)
            for k in ("R2","R4","Rbt4","own","above","mean_excess"):
                np.testing.assert_allclose(probe[k],v["probe"][k],atol=1e-7)
        fields=["case"] if env=="pointmaze" else ["env_seed","policy_seed","initial_sha256","goal_sha256"]
        order=[tuple(r[k] for k in ["task","episode"]+fields) for r in score["records"]]
        match.append((v["initial"],v["batches"],v["data_sha"],v["config"],v["probe"]["index_hash"],order))
        ok=np.array([int(r["success"]) for r in score["records"]])
        decisions[mode]=ok
        if mode=="qrl":
            base_ok=ok
        rows[mode]=dict(success=score["successes"],tasks=ok.reshape(5,10).sum(1),steps=score["mean_steps"],
            wins=(ok>base_ok).sum(),losses=(ok<base_ok).sum(),risk=v["probe"],multiplier=v["multiplier"],
            ranking=score.get("ranking"),seconds=v["elapsed"])
    assert match.count(match[0])==len(METHODS)+1
    for m,ok in decisions.items():
        rows[m]["vs_l4"]=dict(wins=(ok>decisions["l4"]).sum(),losses=(ok<decisions["l4"]).sum())
    return dict(rows=rows,initial=match[0][0],batches=match[0][1],data=match[0][2],config=match[0][3],
                probe=match[0][4],paired_episodes=50,commit=PIN,gradient_sha=digest(base/"gradients.json"))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("what",choices=("theory","graphs","all"))
    a=p.parse_args()
    info=theoretical()
    print(info)
    if a.what!="theory":
        info.update(graphs=neural())
        save(OUT/"graphs/verification.json",info)
    if a.what=="all":
        for name in ("pointmaze","powderworld"):
            info[name]=bench(name)
            print(name,[(k,r["success"],r["wins"],r["losses"]) for k,r in info[name]["rows"].items()])
        check_ranking()
        info["source"]={p.name:digest(p) for p in HERE.glob("*.py")}
        save(OUT/"verification.json",info)
