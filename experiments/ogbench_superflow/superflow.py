"""Neural logged superflow saddle objective; no simulator or planning imports."""
from functools import partial
import math
import flax.linen as nn
import jax
import jax.numpy as jnp
import optax


class ScalarMLP(nn.Module):
    hidden_dims: tuple = (128,128)
    bias: float = 0.

    @nn.compact
    def __call__(self,x):
        for width in self.hidden_dims:
            x = nn.LayerNorm()(nn.gelu(nn.Dense(width)(x)))
        return nn.Dense(1,kernel_init=nn.initializers.zeros,
                        bias_init=nn.initializers.constant(self.bias))(x)[...,0]


def active(s,g,radius):
    return (jnp.sum((s-g)**2,axis=-1) > radius**2).astype(jnp.float32)


class NeuralSuperflow:
    def __init__(self,base,cfg,config):
        self.base,self.cfg,self.c = base,cfg,config
        self.flow = ScalarMLP(tuple(config['hidden_dims']),math.log(math.expm1(config['flow_initial'])))
        self.dual = ScalarMLP(tuple(config['hidden_dims']),math.log(config['dual_initial']/(config['rho']-config['dual_initial'])))
        self.tx = optax.adam(config['lr'])
        self.update = jax.jit(self._update)
        self.qrl_update = jax.jit(self._qrl_update)
        self.quantities = jax.jit(self._quantities)
        self.aux_values = jax.jit(self._aux_values)
        self.actor = jax.jit(self._actor)
        self.actor_log_prob = jax.jit(self._actor_log_prob)

    def initial(self):
        keyw,keyu = jax.random.split(jax.random.PRNGKey(self.c['network_seed']))
        w = self.flow.init(keyw,jnp.zeros((1,6)))['params']
        u = self.dual.init(keyu,jnp.zeros((1,4)))['params']
        return dict(w=w,u=u,w_opt=self.tx.init(w),u_opt=self.tx.init(u))

    def weight(self,params,s,a,g):
        return active(s,g,self.c['goal_radius'])*jax.nn.softplus(
            self.flow.apply({'params':params},jnp.concatenate([s,a,g],axis=-1)))

    def multiplier(self,params,s,g):
        return active(s,g,self.c['goal_radius'])*self.c['rho']*jax.nn.sigmoid(
            self.dual.apply({'params':params},jnp.concatenate([s,g],axis=-1)))

    def nu(self,batch,goal):
        s,a,t = (batch[k] for k in ('observations','actions','next_observations'))
        return jnp.concatenate([s,s]),jnp.concatenate([a,a]),jnp.concatenate([t,t]),jnp.concatenate(
            [batch['value_goals'],jnp.broadcast_to(goal,s.shape)])

    def source(self,params,batch,atoms,goal):
        u = self.multiplier(params,batch['observations'],batch['value_goals'])
        ua = self.multiplier(params,atoms,jnp.broadcast_to(goal,atoms.shape))
        return .5*u.mean()+.05*ua[0]+.45*ua[1:].mean()

    def _quantities(self,agent,aux,batch,atoms,goal):
        s,a,t,g = self.nu(batch,goal)
        value = agent.network.select('value')
        d = active(s,g,self.c['goal_radius'])*value(s,g)
        nd = active(t,g,self.c['goal_radius'])*value(t,g)
        A = 1+nd-d
        w = self.weight(aux['w'],s,a,g)
        us,ut = self.multiplier(aux['u'],s,g),self.multiplier(aux['u'],t,g)
        risk = jax.nn.relu(value(batch['observations'],batch['next_observations'])-1)**2
        source = self.source(aux['u'],batch,atoms,goal)
        lp = agent.network.select('actor')(s,g).log_prob(a)
        return dict(w=w,A=A,risk=risk,us=us,ut=ut,source=source,log_prob=lp)

    def _update(self,agent,aux,batch,atoms,goal):
        network = agent.network
        params = network.params
        keys = ('modules_value','modules_actor')
        primal = {key:params[key] for key in keys}
        s,a,t,g = self.nu(batch,goal)

        def objective(p,wparam,uparam):
            value = partial(network.select('value'),params={'modules_value':p['modules_value']})
            dv = active(s,g,self.c['goal_radius'])*value(s,g)
            nv = active(t,g,self.c['goal_radius'])*value(t,g)
            w = self.weight(wparam,s,a,g)
            S = (w*jax.nn.relu(1+nv-dv)).mean()
            R = (jax.nn.relu(value(batch['observations'],batch['next_observations'])-1)**2).mean()
            source = self.source(uparam,batch,atoms,goal)
            coupling = (w*(self.multiplier(uparam,t,g)-self.multiplier(uparam,s,g))).mean()
            H = S+self.c['risk_weight']*R+source+coupling
            dist = network.select('actor')(s,g,params={'modules_actor':p['modules_actor']})
            actor_loss = -(jax.lax.stop_gradient(w)*dist.log_prob(a)).mean()
            return H+actor_loss,dict(H=H,S=S,R=R,source=source,coupling=coupling,
                                      w_mean=w.mean(),w_max=w.max(),actor_loss=actor_loss)

        (_,info),(gp,gw,gu) = jax.value_and_grad(objective,argnums=(0,1,2),has_aux=True)(primal,aux['w'],aux['u'])
        adam,empty = network.opt_state
        selected = (adam._replace(mu={k:adam.mu[k] for k in keys},nu={k:adam.nu[k] for k in keys}),empty)
        updates,(next_adam,_) = self.tx.update(gp,selected,primal)
        next_p = optax.apply_updates(primal,updates)
        adam = adam._replace(count=next_adam.count,mu={**adam.mu,**next_adam.mu},nu={**adam.nu,**next_adam.nu})
        dw,wopt = self.tx.update(gw,aux['w_opt'],aux['w'])
        du,uopt = self.tx.update(jax.tree_util.tree_map(lambda x:-x,gu),aux['u_opt'],aux['u'])
        aux = dict(w=optax.apply_updates(aux['w'],dw),u=optax.apply_updates(aux['u'],du),w_opt=wopt,u_opt=uopt)
        agent = agent.replace(network=network.replace(params={**params,**next_p},opt_state=(adam,empty),step=network.step+1))
        return agent,aux,info

    def _qrl_update(self,agent,batch,atoms,goal):
        new_rng,rng = jax.random.split(agent.rng)
        _,actor_rng = jax.random.split(rng)

        def loss(p):
            value = partial(agent.network.select('value'),params=p)
            native = 100*jax.nn.softplus(5-value(batch['observations'],batch['value_goals'])/100)
            fixed = 100*jax.nn.softplus(5-value(atoms,jnp.broadcast_to(goal,atoms.shape))/100)
            push = .5*native.mean()+.05*fixed[0]+.45*fixed[1:].mean()
            R = (jax.nn.relu(value(batch['observations'],batch['next_observations'])-1)**2).mean()
            lam = agent.network.select('lam')(params=p)
            value_loss = push+jax.lax.stop_gradient(lam)*R+lam*(self.cfg['eps']-jax.lax.stop_gradient(R))
            dynamics_loss,_ = agent.dynamics_loss(batch,p)
            actor_loss,_ = agent.actor_loss(batch,p,actor_rng)
            return value_loss+dynamics_loss+actor_loss,dict(R=R,push=push,lam=lam,
                         dynamics_loss=dynamics_loss,actor_loss=actor_loss)

        network,info = agent.network.apply_loss_fn(loss_fn=loss)
        return agent.replace(network=network,rng=new_rng),info

    def _aux_values(self,aux,s,a,g):
        return self.weight(aux['w'],s,a,g),self.multiplier(aux['u'],s,g)

    def _actor(self,params,s,g):
        return jnp.clip(self.base.network.select('actor')(s,g,params={'modules_actor':params}).mode(),-1,1)

    def _actor_log_prob(self,params,s,a,g):
        return self.base.network.select('actor')(s,g,params={'modules_actor':params}).log_prob(a)
