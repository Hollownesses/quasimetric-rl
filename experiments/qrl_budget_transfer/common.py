"""Common experiment definitions. Only OUT or its explicitly selected replica is written."""
from pathlib import Path
import os
import json
import hashlib
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=Path(os.environ.get("QRL_BT_OUT",ROOT/"results/qrl_budget_transfer_20261213"))
METHODS=("qrl","l4","bt4")


def save(path,obj):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False,
        default=lambda a:a.tolist())+"\n")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def digest(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):
            h.update(chunk)
    return h.hexdigest()


def kappa(method):
    if method=="qrl":
        return 1
    if method.startswith("bt") and int(method[2:])>=1:
        return int(method[2:])
    raise ValueError(method)


def statistics(x,b,method,p=None):
    x=np.asarray(x,np.float64)
    z=x*x
    avg=lambda v:float(np.average(v,weights=p))
    rms2=avg(z)
    fourth=avg(z*z)**.5
    excess=avg(np.maximum(z-b,0))
    unused=avg(np.maximum(b-z,0))
    own=fourth if method=="l4" else rms2+(kappa(method)-1)*excess
    assert abs(rms2-b-excess+unused)<1e-8*max(rms2,1.)
    return dict(R2=rms2,R4=fourth,Rbt4=rms2+3*excess,own=own,budget=b,ratio=own/b,
                mean_excess=excess,mean_unused=unused,above=avg(z>b),max_violation=float(x.max()))
