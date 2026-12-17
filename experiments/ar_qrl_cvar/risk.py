"""Finite-sample CVaR of squared relative violations. No graph or labels."""
import numpy as np

CAP = 4.0

def tail_weights(y, p=None, cap=CAP):
    """Maximize q @ (a*y-1)_+^2 under 0 <= q <= cap*p for any a>0.

    On a tie at the threshold, return the base-proportional subgradient.
    """
    y = np.asarray(y, dtype=np.float64)
    if y.ndim != 1 or not len(y) or not np.isfinite(y).all() or not np.isfinite(cap) or cap < 1:
        raise ValueError("Require a finite nonempty vector and cap >= 1")
    if p is None:
        p = np.full(len(y), 1./len(y))
        k = int(np.ceil(len(y)/cap))
        pivot = np.partition(y, len(y)-k)[len(y)-k]
    else:
        p = np.asarray(p,dtype=np.float64)
        if p.shape != y.shape or p.min() <= 0 or not np.isclose(p.sum(), 1., atol=1e-10, rtol=0):
            raise ValueError("Invalid probabilities")
        order = np.argsort(-y)
        k = np.searchsorted(np.cumsum(p[order]), 1./cap)
        pivot = y[order[min(k,len(y)-1)]]
    q = np.where(y > pivot,cap*p,0.)
    tied = (y==pivot)
    q[tied] = max(0.,1.-q.sum()) * p[tied]/p[tied].sum()
    if abs(q.sum()-1.)>1.e-10 or (q-cap*p).max()>1.e-10:
        raise ArithmeticError("Infeasible tail weight")
    return q


def calibrated(y, p=None, budget=.05, cap=CAP):
    """Positive root and envelope subgradient, exact on the selected support."""
    from experiments.ar_qrl.common import profile
    y = np.asarray(y, np.float64)
    q = tail_weights(y,p,cap)
    active = q>0
    a,_ = profile(y[active],q[active],budget)
    u = np.maximum(a*y-1.,0.)
    r = q*u
    r /= r.sum()
    if abs(q@(u*u)-budget)>1.e-9:
        raise ArithmeticError("Risk root outside tolerance")
    return a,u,q,r
