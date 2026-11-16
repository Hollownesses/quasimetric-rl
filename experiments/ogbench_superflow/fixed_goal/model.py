"""Only the source distribution / goal marginal change from the original model."""
from functools import partial
import jax
import jax.numpy as jnp
from experiments.ogbench_superflow.superflow import NeuralSuperflow


class FixedGoalSuperflow(NeuralSuperflow):
    def nu(self,batch,goal):
        s,a,t=(batch[k] for k in ('observations','actions','next_observations'))
        return s,a,t,jnp.broadcast_to(goal,s.shape)

    def source(self,params,batch,queries,goal):
        return self.multiplier(params,queries,jnp.broadcast_to(goal,queries.shape)).mean()

    def _qrl_update(self,agent,batch,queries,goal):
        new_rng,rng=jax.random.split(agent.rng)
        _,actor_rng=jax.random.split(rng)

        def loss(p):
            value=partial(agent.network.select('value'),params=p)
            push=(100*jax.nn.softplus(5-value(queries,jnp.broadcast_to(goal,queries.shape))/100)).mean()
            R=(jax.nn.relu(value(batch['observations'],batch['next_observations'])-1)**2).mean()
            lam=agent.network.select('lam')(params=p)
            value_loss=push+jax.lax.stop_gradient(lam)*R+lam*(self.cfg['eps']-jax.lax.stop_gradient(R))
            dynamics_loss,_=agent.dynamics_loss(batch,p)
            actor_loss,_=agent.actor_loss(batch,p,actor_rng)
            return value_loss+dynamics_loss+actor_loss,dict(R=R,push=push,lam=lam,
                           dynamics_loss=dynamics_loss,actor_loss=actor_loss)

        network,info=agent.network.apply_loss_fn(loss_fn=loss)
        return agent.replace(network=network,rng=new_rng),info
