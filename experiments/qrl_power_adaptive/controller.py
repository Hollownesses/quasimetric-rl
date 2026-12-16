"""Feedback from paired before/after predictions only. No paths, IDs, goals or policies."""
from dataclasses import dataclass, field
import math
import numpy as np


def utility(x):
    return 100*(np.logaddexp(0.,5.)-np.logaddexp(0.,5.-x/100))


def price_energy(z,m,k):
    r=math.exp(math.log(k)/m)
    x=np.minimum(z,r)
    a=x**m
    return np.minimum(a,k), x*a/(m+1)+k*np.maximum(0.,z-r)


def probe(edge,post,query,after,cost,m,k,weights=None,mu=None,local=False):
    """All arrays have one entry per draw. Optional weights encode a compressed batch."""
    e,h,v,w=[np.asarray(x,dtype=float) for x in (edge,post,query,after)]
    c=np.broadcast_to(np.asarray(cost,float),e.shape)
    if e.ndim!=1 or v.ndim!=1 or h.shape!=e.shape or w.shape!=v.shape or not (c>0).all():
        raise ValueError('Expected paired 1D arrays and positive costs')
    def mass(a,b):
        if a is None:
            return np.full(b.shape,1./len(b))
        a=np.asarray(a,float)
        if a.shape!=b.shape or a.min()<0 or not a.sum()>0:
            raise ValueError('Invalid batch weights')
        return a/a.sum()
    nu,q=mass(weights,e),mass(mu,v)
    z,y=e/c,h/c
    if min(z.min(),y.min(),v.min(),w.min())<0:
        raise ValueError('Distances must be nonnegative')
    l=math.log(k)/m
    r=math.exp(l)
    s=max(r,float(y.max()))
    price,before=price_energy(z,m,k)
    _,end=price_energy(y,m,k)
    u,up=utility(v),utility(w)
    dv=w-v
    dp=1./(1.+np.exp(np.minimum(v/100-5.,700.)))
    linear=q@(dp*dv) - nu@(price*(h-e))
    realised=q@(up-u)-nu@(c*(end-before))
    edge_b=nu@(c*(end-before-price*(y-z)))
    value_b=q@(dp*dv-up+u)
    motion=nu@(c*(y-z)**2)
    ceiling=.5*m*k**(1.-1./m)*motion
    tail=nu@(c*np.maximum(y-r,0.))
    undercharge=2*(q@(utility(w/r)-utility(w/s)))-k*tail
    eps=1e-9*(1+abs(linear)+abs(realised)+ceiling)
    if (abs(linear-realised-edge_b-value_b)>eps or edge_b < -eps or
            value_b < -eps or edge_b>ceiling+eps):
        raise ArithmeticError('Failed output-space secant check')
    row=dict(c=nu@c,v=q@w,motion=motion,edge_b=edge_b,value_b=value_b,
             ceiling=ceiling,linear=linear,realised=realised,tail=tail,peak=y.max(),
             charged=float(undercharge>1.e-10),cap_residual=max(0.,undercharge),
             bias=nu@c/(m+1)+2*q@(up-utility(w/r)),saturated=nu@(y>r),
             energy=nu@(c*end),risk=nu@np.maximum(h-c,0.)**2)
    if local:
        # Whole trust interval, not a derivative only at the current prediction.
        limit=min(m*math.sqrt(2.),MAX_M)
        x=np.maximum(1.,np.maximum(z,y))
        row['local_motion']=nu@(c*(y-z)**2*np.minimum(x,k**(1/limit))**(limit-1))
        row['K_used']=k
        row['p_used']=m+1
        row['coarse_residual']=max(0.,2*row['v']*(s-r)/r**2-k*tail)
    if not np.isfinite(list(row.values())).all():
        raise FloatingPointError('Nonfinite controller input')
    return row


MAX_M=1./math.sqrt(np.finfo(np.float32).eps)
MAX_K=1./np.finfo(np.float32).eps


def recommend(m,k,s,horizon):
    """One lagged window. Keep a raised ceiling, at most double it per window."""
    k2=min(k*(2. if s['charged']>.5 else 1.),1./np.finfo(np.float32).eps)
    a=s['c']+2*s['v']*math.log(k2)
    b=.5*k2*horizon*s['motion']
    limit=1./math.sqrt(np.finfo(np.float32).eps)
    candidate=limit if b<=0 else math.sqrt(a/b)
    ratio=math.sqrt(2.)
    m2=min(max(candidate,max(1.,m/ratio)),min(limit,m*ratio))
    return float(m2),float(k2),float(candidate)


@dataclass
class Controller:
    horizon:int=100
    stride:int=1
    m:float=1.
    k:float=2.
    steps:int=0
    window:list=field(default_factory=list)
    history:list=field(default_factory=list)
    local:bool=False
    coupled:bool=False
    pairs:list=field(default_factory=list)

    @property
    def p(self):
        return self.m+1.

    def observe(self,edge,post,query,after,cost=1.,weights=None,mu=None):
        if self.horizon<=0 or self.stride<=0 or self.horizon%self.stride:
            raise ValueError('stride must divide a positive window')
        obs=probe(edge,post,query,after,cost,self.m,self.k,weights,mu,self.local)
        self.window.append(obs)
        self.steps+=self.stride
        if self.coupled:
            assert self.local
            a,b,c=np.asarray(edge,float),np.asarray(post,float),np.asarray(cost,float)
            nu=np.full_like(a,1./len(a)) if weights is None else np.asarray(weights,float)
            self.pairs.append((np.maximum(1.,np.maximum(a,b)/c),nu/nu.sum()*(a-b)**2/c))
            if obs['coarse_residual']>1.e-10:
                self.k=min(2.*self.k,MAX_K)
                self.m=max(self.m,math.log2(self.k))
        elif self.local and obs['charged']:
            self.k=min(2.*self.k,MAX_K)
        if self.steps%self.horizon:
            return
        avg={key:float(np.mean([x[key] for x in self.window])) for key in self.window[0]}
        if self.local:
            # Bound each logged motion at the final cap even when it rose mid-window.
            b=.5*self.stride*sum(x['local_motion']*(self.k/x['K_used']) for x in self.window)
            if self.coupled:
                limit=min(MAX_M,self.m*math.sqrt(2.))
                b=.5*self.stride*sum(w@(np.minimum(x,self.k**(1/limit))**(limit-1))
                                    for x,w in self.pairs)
                self.pairs.clear()
            a=avg['c']+2*avg['v']*math.log(self.k)
            proposal=MAX_M if b==0 else math.sqrt(a/b)
            m=min(MAX_M,self.m*math.sqrt(2.),max(1.,self.m/math.sqrt(2.),proposal))
            if self.coupled:
                m=max(m,math.log2(self.k))
            k=self.k
            avg.update(window_K0=self.window[0]['K_used'],A=a,B=b)
        else:
            m,k,proposal=recommend(self.m,self.k,avg,self.horizon)
        self.history.append(dict(avg,step=self.steps,p=self.p,K=self.k,next_p=1+m,
                                 next_K=k,proposal=proposal+1))
        self.m,self.k=m,k
        self.window.clear()
