"""Subclass the pinned OGBench agent, changing only its local distance statistic."""
from agents.qrl import QRLAgent, get_config
import jax
import jax.numpy as jnp

from .common import kappa


def local_loss(distances,b,mode):
    z=jax.nn.relu(distances-1.)**2
    if mode=="l4":
        m=jnp.mean(z*z)
        # Take the zero subgradient without differentiating sqrt(0).
        return jnp.where(m>0,jnp.sqrt(jnp.where(m>0,m,1.)),0.)
    return (z+(kappa(mode)-1)*jax.nn.relu(z-b)).mean()


class BudgetQRL(QRLAgent):
    def value_loss(self,batch,grad_params):
        val=self.network.select("value")
        d_neg=val(batch["observations"],batch["value_goals"],params=grad_params)
        d_pos=val(batch["observations"],batch["next_observations"],params=grad_params)
        lam=self.network.select("lam")(params=grad_params)
        push=(100*jax.nn.softplus(5-d_neg/100)).mean()
        b=self.config["eps"]
        risk=local_loss(d_pos,b,self.config["budget_mode"])
        primal=push+risk*jax.lax.stop_gradient(lam)
        dual=lam*(b-jax.lax.stop_gradient(risk))
        total=primal+dual
        return total,dict(total_loss=total,value_loss=primal,lam_loss=dual,
            d_neg_loss=push,d_neg_mean=d_neg.mean(),d_neg_max=d_neg.max(),d_neg_min=d_neg.min(),
            d_pos_loss=risk,d_pos_mean=d_pos.mean(),d_pos_max=d_pos.max(),d_pos_min=d_pos.min(),lam=lam)


def config(env):
    h=get_config().to_dict()
    if env=="powderworld":
        h.update(batch_size=32,encoder="impala_small",discrete=True,actor_loss="awr",alpha=3.)
    elif env=="pointmaze":
        h.update(batch_size=256,encoder=None,discrete=False,actor_loss="ddpgbc",alpha=.0003)
    else:
        raise ValueError(env)
    return h


def make(env,mode,seed,s,a):
    h=config(env)
    if mode=="qrl":
        return QRLAgent.create(seed,s,a,h)
    return BudgetQRL.create(seed,s,a,dict(h,budget_mode=mode))
