"""Risk-only method adaptation of the pinned official OGBench QRL agent.

The official shaped query loss, architecture, Adam, latent dynamics coupling,
DDPG+BC, RNG transitions and action extraction are inherited unchanged.
The learned mean-risk Lagrange multiplier is replaced by the maximum method's
fixed penalty. Its unused scalar remains in the parameter tree for exact
initialization compatibility; its gradient and Adam moments remain zero.
"""
import jax
import jax.numpy as jnp

from agents.qrl import QRLAgent


class CalibratedMaxAgent(QRLAgent):
    def value_loss(self, batch, grad_params):
        d_neg = self.network.select("value")(
            batch["observations"], batch["value_goals"], params=grad_params)
        d_pos = self.network.select("value")(
            batch["risk_observations"], batch["risk_next_observations"], params=grad_params)
        risks = jax.nn.relu(d_pos - 1) ** 2
        query_loss = (100 * jax.nn.softplus(5 - d_neg / 100)).mean()
        risk_estimate = jnp.mean(jax.lax.stop_gradient(batch["risk_weights"]) * risks)
        loss = query_loss + self.config["max_penalty"] * risk_estimate
        return loss, {
            "total_loss": loss, "value_loss": loss,
            "d_neg_loss": query_loss, "d_neg_mean": d_neg.mean(),
            "d_neg_max": d_neg.max(), "d_neg_min": d_neg.min(),
            "adversarial_risk_estimate": risk_estimate,
            "sampled_risk_max": risks.max(),
            "d_pos_mean": d_pos.mean(), "d_pos_max": d_pos.max(), "d_pos_min": d_pos.min(),
            # Returned from the OLD theta used for both simultaneous gradients.
            # The runner consumes this vector and excludes it from scalar CSVs.
            "dual_risks": jax.lax.stop_gradient(risks),
        }
