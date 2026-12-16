"""Only the cost of an observed directed edge and distance to an independent log goal."""
import argparse
import jax
import jax.numpy as jnp
from experiments.path_regret.train import fit,Encoder,distance
from experiments.path_regret.tail import loss as previous,Independent
from .shared import folder

def loss(p,batch,method):
    s,_,g,live=batch
    enc=Encoder()
    a=enc.apply({'params':p['distance']},s)
    h=enc.apply({'params':p['distance']},g)
    d=distance(a[:,0],h)
    e=distance(a[:,0],a[:,1])
    power=int(method[3:])
    force=jnp.log1p(d) if method.startswith('log') else d/100.
    pull=jnp.mean(e**power)/power
    push=jnp.sum(force*live[:,0])/len(d)
    cost=pull-push
    risk=jnp.mean(jax.nn.relu(e-1.)**2)
    radial=jnp.mean((d/(1.+d)) if method.startswith('log') else d/100.)
    return cost,jnp.stack([cost,push,pull,d.mean(),e.mean(),risk,radial,power*pull])

def run(seed,name,steps=3000):
    old=name.endswith('_iid')
    fit(Independent(),name,seed,folder(seed)/name,steps=steps,
        loss_fn=previous if old else loss,dual_multiplier=10. if name=='qrlfast_iid' else 1.)

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('seed',type=int)
    cli.add_argument('names',nargs='+',choices=['log4','log8','lin8','qrl_iid','qrlfast_iid','tail_iid'])
    cli.add_argument('--steps',type=int,default=3000)
    c=cli.parse_args()
    for name in c.names:run(c.seed,name,c.steps)
