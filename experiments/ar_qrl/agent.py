"""AR-QRL for the pinned OGBench QRL. No path computation or labels."""
import json
from .common import np, profile, reweight
from experiments.qrl_budget_transfer.bench import distances, jax
from agents.qrl import QRLAgent
import jax.numpy as jnp

stop = jax.lax.stop_gradient


def scale_root(local, budget):
    """Batch squared hinge calibration and its exact implicit derivative.

    For y >= 0 and max y > 0 the maximum alone supplies a finite upper
    bracket. Stop-gradient around bisection avoids differentiating its branches.
    """
    y = stop(local)
    top = y.max()
    valid = top > 1.e-8
    hi = (1+jnp.sqrt(y.size*budget))/jnp.where(valid,top,1.)
    def bisect(_,bounds):
        l,r = bounds
        mid = (l+r)*.5
        low = jnp.square(jax.nn.relu(mid*y-1)).mean() < budget
        return jnp.where(low,mid,l),jnp.where(low,r,mid)
    lo,hi = jax.lax.fori_loop(0,26,bisect,(jnp.zeros_like(hi),hi))
    a0 = stop(jnp.where(valid,(lo+hi)*.5,1.))
    u = jax.nn.relu(a0*local-1)
    risk = (u*u).mean()
    slope = stop(2*(risk+u.mean()))
    a = a0 - a0*(risk-stop(risk))/jnp.maximum(slope,1.e-8)
    return a,risk,slope,valid


class ProfiledQRL(QRLAgent):
    """Actor-only execution stays inherited. The spare scalar multiplier never updates."""
    @jax.jit
    def total_loss(self,batch,grad_params,rng=None):
        v = self.network.select("value")
        local = v(batch["local_s"],batch["local_next"],params=grad_params)
        far = v(batch["observations"],batch["value_goals"],params=grad_params)
        scale,risk,slope,valid = scale_root(local,self.config["eps"])
        d = scale*far
        push = (100*jax.nn.softplus(5-d/100)).mean()
        stats = {"value/d_pos_loss":risk,"value/d_pos_mean":(scale*local).mean(),
                 "value/d_neg_mean":d.mean(),"value/d_neg_loss":push,"value/scale":scale,
                 "value/degenerate":1.-valid.astype(jnp.float32),
                 "value/active":(scale*local>1).mean(),"value/raw_local":local.mean()}
        if self.config["actor_loss"]=="ddpgbc":
            # The latent transition is unchanged. Its fit uses the same distance units
            # as the push. A positive common factor cancels in normalized DDPG.
            dyn0,_ = super().dynamics_loss(batch,grad_params)
            dyn = scale*dyn0
            _,key = jax.random.split(self.rng if rng is None else rng)
            actor,extra = super().actor_loss(batch,grad_params,key)
            stats["dynamics/dynamics_loss"] = dyn
        else:
            # Official exponential advantage, with the cap applied before exp.
            now = v(batch["observations"],batch["actor_goals"])
            after = v(batch["next_observations"],batch["actor_goals"])
            adv = stop(scale*(now-after))
            weight = jnp.exp(jnp.minimum(adv*self.config["alpha"],jnp.log(100.)))
            policy = self.network.select("actor")(batch["observations"],batch["actor_goals"],params=grad_params)
            lp = policy.log_prob(batch["actions"])
            actor = -(weight*lp).mean()
            extra = dict(actor_loss=actor,adv=adv.mean(),bc_log_prob=lp.mean(),
                         ess=(weight.mean()**2)/jnp.maximum((weight**2).mean(),1.e-12),
                         capped=(weight>=99.999).mean())
            dyn = 0.
        lam = ((d*jax.nn.sigmoid(5-d/100)).mean()-dyn)/jnp.maximum(slope,1.e-8)
        stats["value/implicit_lam"] = jnp.where(valid,lam,0.)
        stats.update({"actor/"+k:x for k,x in extra.items()})
        return push+dyn+actor,stats


def create_agent(log,seed):
    examples = log.actions[:1].copy()
    if log.env=="powderworld":
        examples[0] = log.actions.max()
    return ProfiledQRL.create(seed,log.obs[:1],examples,log.h)


def local_values(log,agent,ids):
    n = log.h["batch_size"]
    return np.concatenate([np.asarray(distances(agent,log.obs[g],log.obs[g+1]),dtype=np.float64)
                           for g in np.split(ids,len(ids)//n)])


def regularize(q):
    """Mix toward uniform only as much as needed for ESS >= 20%, with a 5% floor."""
    n = len(q)
    spread = max(n*(q@q)-1,0.)
    coeff = min(.95,2./np.sqrt(max(1.e-20,spread)))
    return coeff*q+(1.-coeff)/n


class Replay:
    """Two time scales. Only local critic inputs use this sampler, not actor goals,
    negatives or dynamics. An index is a replay key, never a network input."""
    block = 50
    panels = 16
    def __init__(self,log,seed,adaptive):
        self.log = log
        self.n = log.h["batch_size"]
        self.adaptive = adaptive
        self.rng = np.random.default_rng(np.random.SeedSequence([seed,92731]))
        self.last = np.empty((self.block,self.n),np.int32)
        self.pool = np.empty(0,np.int32)
        self.q = np.empty(0,np.float64)
        self.memory = np.ones(len(log.obs),np.float32)
        self.diag = {}

    def refresh(self,agent):
        N = self.panels*self.n
        if not self.pool.size:
            self.pool = self.rng.choice(self.last.ravel(),size=N,replace=False)
        else:
            k = N//4
            self.pool[self.rng.choice(N,k,replace=False)] = self.rng.choice(self.last.ravel(),k,replace=False)
        # For duplicate row IDs in the empirical pool all copies get the same factor.
        raw = self.memory[self.pool].astype(np.float64)
        prior = raw/raw.sum()
        y = local_values(self.log,agent,self.pool)
        if y.max()>1.e-8:
            _,u = profile(y,prior,self.log.h["eps"])
            nxt,eta = reweight(prior,u)
        else:
            nxt,eta = prior,0.
        self.q = regularize(nxt) if self.adaptive else np.full(N,1./N)
        self.memory[self.pool] = self.q*N
        assert self.q.min()>0 and abs(self.q.sum()-1.)<1.e-8
        self.diag = dict(ess=1/(N*(self.q@self.q)),mass_max=self.q.max(),
                         eta=eta if self.adaptive else 0.,distinct=len(np.unique(self.pool)),
                         unique_memory=np.count_nonzero(self.memory!=1.))

    def attach(self,agent,raw,batch,step):
        row = (step-1)%self.block
        if step>1 and row==0:
            self.refresh(agent)
        ids = raw["observations"]
        self.last[row] = ids
        if len(self.pool):
            half = self.n//2
            # Stratified resampling estimates q directly, with no large importance factors.
            points = (np.arange(half)+self.rng.random(half))/half
            cdf = np.cumsum(self.q)
            cdf[-1] = 1.
            picked = self.pool[np.searchsorted(cdf,points,side="right")]
            ids = np.concatenate([ids[:half],picked])
        batch["local_s"] = self.log.obs[ids]
        batch["local_next"] = self.log.obs[ids+1]

    def endpoint_scale(self,agent):
        # Diagnostics only. No validation rows used to fit the scalar.
        if not len(self.pool):
            raise ValueError("Run at least one full refresh")
        fresh = self.last[-self.panels:].ravel()
        y = local_values(self.log,agent,np.r_[fresh,self.pool])
        q = np.r_[np.full(len(fresh),.5/len(fresh)),.5*self.q]
        return profile(y,q,self.log.h["eps"])[0]

    def write(self,path):
        temp = path.with_suffix(".tmp")
        with temp.open("wb") as f:
            np.savez_compressed(f,pool=self.pool,q=self.q,memory=self.memory,last=self.last,
                                rng=json.dumps(self.rng.bit_generator.state),diag=json.dumps(self.diag))
        temp.replace(path)

    def load(self,path):
        with np.load(path,allow_pickle=False) as saved:
            for key in ("pool","q","memory","last"):
                setattr(self,key,saved[key])
            self.rng.bit_generator.state = json.loads(str(saved["rng"]))
            self.diag = json.loads(str(saved["diag"]))

