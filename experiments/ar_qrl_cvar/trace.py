"""Post-hoc Task 4 diagnostic on the only six retained pre- and end-points per panel run."""
from . import OUT
from .evaluate import np,jax,Log,load_model,read,save,fs,digest,BANK,raw_actions
from .direction import action_derivative
from .readout import scores,encode,ACTIONS


def run():
    cases=[c for c in read(BANK)["cases"] if c["task"]==4]
    s,g=[np.asarray([c[k] for c in cases],"f") for k in ("observation","goal")]
    data={}
    log=Log("pointmaze")
    for mode in ("fixed","ar","cvar"):
        rows=[]
        for end in (3000,10000):
            template,meta,root=load_model(log,mode,end,0)
            for slot,target in (("save0_",end-500),("save1_",end-250),("",end)):
                p=root/(slot+"state.msgpack")
                model=jax.device_put(fs.from_bytes(template,p.read_bytes()))
                assert int(model.network.step)==target+1
                raw=np.asarray(raw_actions(model,s,g))
                grad=np.asarray(action_derivative(model,s,g,raw))
                direct=np.array([ACTIONS[int(np.argmin(np.asarray(scores(model,x,encode(model,y)))))] for x,y in zip(s,g)])
                row=dict(step=target,sha=digest(p),actor_mean=np.clip(raw,-1,1).mean(0),
                         actor_positive=int((raw[:,0]>0).sum()),raw_x_mean=raw[:,0].mean(),
                         saturated_left=int((raw[:,0]<-1.).sum()),direct_positive=int((direct[:,0]>0).sum()),
                         positive_grad=int((grad[:,0]>0).sum()),zero_grad=int((grad[:,0]==0).sum()))
                print(mode,target,row["actor_mean"][0],row["saturated_left"],row["direct_positive"],
                      row["positive_grad"],row["zero_grad"],flush=True)
                rows.append(row)
        data[mode]=rows
    save(OUT/"task4/trace.json",data)


if __name__=="__main__":
    run()
