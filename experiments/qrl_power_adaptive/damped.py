"""Optional feedback damping from measured log-response secants, no extra gradient steps."""
import math
from dataclasses import dataclass
from .controller import Controller,MAX_M


@dataclass
class Damped(Controller):
    elasticity:float=0.

    def observe(self,*args,**kwargs):
        super().observe(*args,**kwargs)
        if self.steps%self.horizon:
            return
        h=math.log(2.)/2
        x=self.history[-1]
        y=math.log(x['p']-1.)
        target=math.log(x['proposal']-1.)
        if len(self.history)>1 and self.history[-2]['K']==self.k:
            old=self.history[-2]
            dy=y-math.log(old['p']-1.)
            dt=target-math.log(old['proposal']-1.)
            if abs(dy)>1.e-10:
                weight=min(1.,(dy/h)**2)
                self.elasticity=(1-weight)*self.elasticity+weight*max(0.,-dt/dy)
        alpha=1/(1+self.elasticity)
        move=min(h,max(-h,alpha*(target-y)))
        self.m=max(math.log2(self.k),min(MAX_M,math.exp(y+move)))
        x.update(next_p=self.p,alpha=alpha,elasticity=self.elasticity)
