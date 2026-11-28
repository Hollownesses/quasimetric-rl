"""Official QRL except fixed-penalty risk at the freshly chosen worst edge."""
import jax
import jax.numpy as jnp
from agents.qrl import QRLAgent


class WorkingMaxAgent(QRLAgent):
    def value_loss(self, batch, grad_params):
        d_neg = self.network.select("value")(
            batch["observations"], batch["value_goals"], params=grad_params)
        d_worst = self.network.select("value")(
            batch["worst_observations"], batch["worst_next_observations"], params=grad_params)
        assert d_worst.shape == (1,)
        query_loss = (100*jax.nn.softplus(5-d_neg/100)).mean()
        risk = jnp.square(jax.nn.relu(d_worst[0]-1))
        loss = query_loss+self.config["max_penalty"]*risk
        return loss, dict(total_loss=loss, value_loss=loss, d_neg_loss=query_loss,
                          d_neg_mean=d_neg.mean(), d_neg_max=d_neg.max(), d_neg_min=d_neg.min(),
                          selected_max_risk=risk, selected_edge_distance=d_worst[0])
