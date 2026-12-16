"""Finite marginal prices in the Fenchel representation of p-power energy."""
from .train import QRLAgent, jax, jnp

P = 32
MAX_PRICE = 256.0


def energy(edge, p=P, limit=MAX_PRICE):
    """sup_{0<=u<=limit} u * edge - u^q / q, q=p/(p-1)."""
    radius = limit**(1/(p-1))
    # Both inputs to where are evaluated. Bound the base before exponentiation.
    excess = jax.nn.relu(edge - radius)
    inside = jnp.where(edge > radius,radius,edge)
    return inside**p/p + limit*excess


class Capped(QRLAgent):
    def value_loss(self,batch,grad_params):
        value = self.network.select('value')
        d = value(batch['observations'],batch['value_goals'],params=grad_params)
        e = value(batch['observations'],batch['next_observations'],params=grad_params)
        push = self.query(d)
        pull = energy(e).mean()
        loss = push+pull
        return loss,dict(total_loss=loss,d_neg_mean=d.mean(),edge=e.mean(),d_pos_max=e.max(),
                         risk=jnp.mean(jax.nn.relu(e-1)**2),push=push,energy=pull,
                         cap_rate=jnp.mean(e > MAX_PRICE**(1/(P-1))))

    def query(self,d):
        return (100*jax.nn.softplus(5-d/100)).mean()


class LogCapped(Capped):
    def query(self,d):
        return -jnp.log1p(d).mean()


variants={'cap32':Capped, 'logcap32':LogCapped}
