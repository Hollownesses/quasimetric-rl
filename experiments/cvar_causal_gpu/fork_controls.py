"""Only the intervention changes here. Training cases and labels never enter the loss."""
from hashlib import sha256
from pathlib import Path
import json
import run as ref
from run import read, digest, tree_hash, np, jax
from methods import TailPool, FixedPool
from experiments.ar_qrl.common import profile
from experiments.ar_qrl_cvar.risk import tail_weights
from assessment import BANK

SOURCE = ref.HERE/'runs/cvar1024/seed1'
SNAP = SOURCE/'snapshots/step_0100000'
TREE = '12aa51b4cb077a6b97626a0f190bcd39381318b49e650c3d4ae42868929bdd7a'
ACT = 'modules_actor'


def inactive_hash(agent):
    adam = agent.network.opt_state[0]
    return tree_hash([{k:v for k,v in t.items() if k!=ACT}
                      for t in (agent.network.params,adam.mu,adam.nu)])


class AnchorPool(TailPool):
    """Only q is chosen by the locked 100k network. Fit a and r on the live model."""
    def weights(self, agent, ids):
        anchor = self.forward(self.anchor,ids)
        q = tail_weights(anchor)
        y = self.forward(agent,ids)
        support = q>0
        a,_ = profile(y[support],q[support],self.log.h['eps'])
        u = np.maximum(a*y-1.,0.)
        r = q*u
        r /= r.sum()
        return y,a,u,q,r

    def prepare(self, agent, raw, step):
        self.insert(agent,raw,step)
        batch = self.log.gather(raw)
        ids,_ = self.contents(step)
        y,a,u,q,r = self.weights(agent,ids)
        ix = np.flatnonzero(r>0)
        n = len(ix)
        assert 0<n<=self.n
        w = np.pad(r[ix],(0,self.n-n))
        ix = np.pad(ix,(0,self.n-n),mode='edge')
        sel = ids[ix]
        for key,x,dt in [('chain',ids,'<i4'),('weight_chain',q,'<f8'),('back_chain',sel,'<i4')]:
            setattr(self,key,sha256(getattr(self,key)+x.astype(dt).tobytes()).digest())
        batch.update(local_s=self.log.obs[sel], local_next=self.log.obs[sel+1],
                     panel_a=np.float32(a),panel_denom=np.float32(r@y),panel_weight=w.astype('f'))
        z = np.maximum(y*float(batch['panel_a'])-1.,0.)**2
        live = tail_weights(y)
        return batch,dict(risk=float(q@z),r2=float(z.mean()),active=n,
                          unique=len(np.unique(sel[w>0])),exact=1,qess=1/(len(q)*(q@q)),
                          pull_ess=1/(r@r),degenerate=0,fresh_mass=float(q[:512].sum()),
                          pull_max=float(r.max()),current_tail_risk=float(live@z),
                          current_tail_overlap=float(np.minimum(q,live).sum()))

    def scale(self,agent,step):
        y,a,u,q,r = self.weights(agent,self.contents(step)[0])
        return a,float(q@(u*u))


def setup_fork(job):
    log,template,original = ref.setup('cvar1024',1)
    agent,panel,record = ref.load(SNAP,template,log,original)
    assert record['tree']==TREE and record['step']==100000
    old = read(SOURCE/'evaluations/step_0100000/summary.json')
    assert old['tree']==TREE and old['joint']['by_task'][2]==23
    assert read(SOURCE/'evaluations/step_0100000/joint/episodes.json')['identity']['bank']==digest(BANK)
    assert agent.config['actor_loss']=='ddpgbc' and agent.config['const_std']
    if job in ('B','C'):
        panel = (AnchorPool if job=='B' else FixedPool)(log,1)
        panel.recover(SNAP/'panel.npz',record['panel_hashes'])
    if job=='B':
        panel.anchor = agent
    panel.inactive = inactive_hash(agent)
    ident = dict(original, sample_seed=1, source_tree=TREE, source_snap=digest(SNAP/'state.json'),
                 modification=digest(Path(__file__)), source_nonactor=panel.inactive,
                 intervention={'A':'current_tail','B':'frozen_selector_100k',
                               'C':'uniform','D':'actor_only'}[job])
    return log,agent,panel,record,ident


@jax.jit
def actor_update(agent,batch):
    rng,key = jax.random.split(agent.rng)
    # Same Adam clock, key and actor gradient as panel_update. Preserve all other moments.
    def loss(p):
        return agent.actor_loss(batch,p,jax.random.split(key)[1])[0]
    value,grad = jax.value_and_grad(loss)(agent.network.params)
    old = agent.network
    new = old.apply_gradients(grads=grad)
    def only(oldtree,newtree):
        return dict(oldtree,modules_actor=newtree[ACT])
    prev,now = old.opt_state[0],new.opt_state[0]
    moment = now._replace(mu=only(prev.mu,now.mu),nu=only(prev.nu,now.nu))
    net = new.replace(params=only(old.params,new.params),opt_state=(moment,*old.opt_state[1:]))
    return agent.replace(network=net,rng=rng),value


def advance(job,log,agent,panel,raw,i):
    if job!='D':
        return ref.update(log,agent,panel,raw,i)
    # Advance the independent replay stream for pairing only. The actor never uses its weights.
    panel.insert(agent,raw,i)
    ids,_ = panel.contents(i)
    panel.chain = sha256(panel.chain+ids.astype('<i4').tobytes()).digest()
    new,loss = actor_update(agent,log.gather(raw))
    return new,{'actor/actor_loss':float(loss)}


def fork_audit(job,agent,panel,step):
    if job=='D':
        assert inactive_hash(agent)==panel.inactive
    if job=='B':
        assert ref.model_hash(panel.anchor)==TREE
    ids,_ = panel.contents(step)
    y = panel.forward(agent,ids)
    a,_ = panel.scale(agent,step)
    z = np.maximum(a*y-1,0)**2
    qlive = tail_weights(y)
    stats=dict(current_tail_risk=float(qlive@z), uniform_risk=float(z.mean()),
               critic=tree_hash(agent.network.params['modules_value']),
               dynamics=tree_hash(agent.network.params['modules_dynamics']),
               actor=tree_hash(agent.network.params[ACT]))
    if job=='B':
        q = tail_weights(panel.forward(panel.anchor,ids))
        stats.update(selector_unchanged=True, current_overlap=float(np.minimum(qlive,q).sum()))
    if job=='D':
        stats.update(nonactor_params_and_moments_frozen=True)
    return stats
