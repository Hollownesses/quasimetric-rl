"""Use a common compiled update also for D to remove actor rounding differences."""
from pathlib import Path
import fork_controls as controls
from fork_controls import fork_audit, ACT, digest, ref, read, tree_hash


def setup_fork(job):
    log,agent,panel,record,identity = controls.setup_fork(job)
    if job=='D':
        identity.update(actor_mask_source=digest(Path(__file__)))
    return log,agent,panel,record,identity


def advance(job,log,agent,panel,raw,i):
    if job!='D':
        return controls.advance(job,log,agent,panel,raw,i)
    # Compute the very same proposal as A. Only actor params, actor moments, shared
    # counter and RNG are accepted. Non-actor parameters and moments remain immutable.
    proposal,metrics = ref.update(log,agent,panel,raw,i)
    old,cur = agent.network,proposal.network
    def masked(x,y):
        return dict(x,modules_actor=y[ACT])
    a,b = old.opt_state[0],cur.opt_state[0]
    moments = b._replace(mu=masked(a.mu,b.mu),nu=masked(a.nu,b.nu))
    net = cur.replace(params=masked(old.params,cur.params),opt_state=(moments,*old.opt_state[1:]))
    if i==100001:
        path=Path(__file__).resolve().parent/'runs/A/audit/first_0100001.json'
        assert tree_hash(net.params[ACT]) == read(path)['actor']
    return proposal.replace(network=net),{'actor/actor_loss':metrics['actor/actor_loss']}
