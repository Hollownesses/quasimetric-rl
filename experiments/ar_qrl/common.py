"""Only run-specific artifacts go under AR_QRL_OUT."""
import os
from pathlib import Path
import numpy as np
from experiments.qrl_budget_transfer.common import ROOT, read, save, digest

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("AR_QRL_OUT",ROOT/"results/ar_qrl_20261213")).resolve()
PREV = ROOT/"results/qrl_budget_transfer_20261213"
os.environ.setdefault("MPLCONFIGDIR",str(OUT/"mplcache"))


def profile(y, q, budget):
    """Positive radial root, for y = distance / cost. All arithmetic in float64."""
    from scipy.optimize import brentq
    y = np.asarray(y, dtype=np.float64)
    if not (budget > 0 and y.max()>0 and np.isfinite(y).all()):
        raise ValueError("Need a positive budget and a non-degenerate distance")
    hi = np.min((1.01+np.sqrt(budget/q))/np.maximum(y,1e-100))
    def u(a):
        return np.maximum(a*y-1,0)
    a = brentq(lambda x:q@(u(x)**2)-budget,0.,hi,xtol=1e-14,maxiter=200)
    return a,u(a)


def reweight(q, u, cap=.5):
    """A convex mixture with the KKT estimate. Keep single-step chi^2 <= 1."""
    bar = float(q @ u)
    if bar <= 1.e-12:
        return q.copy(),0.
    ratio = u/bar
    cv = np.sqrt(q@((ratio-1)**2))
    eta = min(cap,1/max(cv,1.e-12))
    nxt = q*((1-eta)+eta*ratio)
    return nxt/nxt.sum(),eta


def gap(d, st, v):
    i,j = st["probe_edges"]
    return float(d.costs[j]+v[d.dst[j]]-d.costs[i]-v[d.dst[i]])

