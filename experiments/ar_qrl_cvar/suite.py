"""Secondary test of the same latent action search on the full task distribution.
Use only frozen networks to select actions. Task 4 is reused after checking the identities.
"""
import argparse
from .readout import scores,encode,ACTIONS
from . import OUT
from .evaluate import np, Log, load_model, read, save, digest, BANK, rollout, ogbench, summarize


def run(mode,episodes):
    log=Log("pointmaze")
    agent,meta,_=load_model(log,mode,10000,0)
    cases=read(BANK)["cases"]
    record=OUT/"evaluation/seed0/s10000"/mode
    base=read(record/"evaluation.json")
    assert base["signature"]["bank"]==digest(BANK) and base["signature"]["model"]==meta["final"]
    dest=OUT/"latent"/mode
    dest.mkdir(parents=True,exist_ok=True)
    if mode=="cvar" and episodes==10:
        print("secondary screen, 10 per task, no fitting",flush=True)
    world=ogbench.make_env_and_datasets("pointmaze-medium-navigate-v0",env_only=True)
    predicted=np.load(record/"actions.npz")["latent"]
    rows=[]
    try:
        for t in (1,2,5,3,4):
            for k in range(episodes):
                index=(t-1)*50+k
                case=cases[index]
                name=case["name"]
                assert case["task"]==t and name==base["rows"][index]["case"]
                path=dest/(name+".json")
                if t==4:
                    path=OUT/"task4"/mode/(name+".json")
                    if not path.exists():
                        raise FileNotFoundError("First run the Task 4 check: "+str(path))
                if not path.exists():
                    z=encode(agent,np.asarray(case["goal"],"f"))
                    cache={}
                    def direct(s,g,step):
                        key=np.asarray(s,"f").tobytes()
                        if key not in cache:
                            v=np.asarray(scores(agent,np.asarray(s,"f"),z))
                            assert v.shape==(121,) and np.isfinite(v).all()
                            if step==0:
                                np.testing.assert_allclose(v*meta["scale"],predicted[index],atol=.001,rtol=.00005)
                            cache[key]=ACTIONS[v.argmin()]
                        return cache[key]
                    item,trace=rollout(world,case,actor=direct)
                    item.update(case=name,task=t)
                    save(path,dict(model=meta["final"],direct=item,distinct=len(cache)))
                row=read(path)
                assert row["model"]==meta["final"] and row["direct"]["case"]==name
                rows.append(row["direct"])
                if (k+1)%10==0:
                    print(mode,episodes,t,k+1,summarize(rows),flush=True)
    finally:
        world.close()
    rows.sort(key=lambda x:x["case"])
    assert len(rows)==len({r["case"] for r in rows})==5*episodes
    save(dest/f"all{5*episodes}.json",dict(signature=base["signature"],results=summarize(rows),rows=rows))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--episodes",type=int,choices=(10,50),default=10)
    ap.add_argument("modes",nargs="+",choices=("cvar","ar","fixed","qrl"))
    args=ap.parse_args()
    for mode in args.modes:
        run(mode,args.episodes)
