"""PointMaze batch controls. Import after the pinned base runner."""
import json
import numpy as np
from agents.qrl import QRLAgent
from experiments.ar_qrl.agent import Replay, ProfiledQRL
from experiments.ar_qrl_panel.model import HALF, PanelReplay
from experiments.ar_qrl_cvar.train import CurrentTail


BATCH = {'qrl256': 256, 'qrl1024': 1024, 'cvar1024': 1024, 'fixed1024': 1024}


class Pool1024:
    """Keep two recent 256-subsets and 512 replay rows. K = M = 1024."""
    def __init__(self, log, seed):
        # PanelReplay.__init__ couples B, the fresh half, and K. Only the
        # sampler needs adaptation. Keep both pinned prepare() functions.
        Replay.__init__(self, log, seed, adaptive=False)
        assert self.n == 2 * HALF == 1024
        self.seed = seed
        self.chain = self.weight_chain = self.back_chain = bytes(32)
        self.last.fill(-1)

    def refresh(self, agent):
        # Called every 50 steps before overwriting the oldest batch.
        # The independent panel RNG never advances the offline sampler.
        previous = self.last.ravel()
        if not self.pool.size:
            assert previous.min() >= 0
            self.pool = self.rng.choice(previous, HALF, replace=False)
        else:
            fresh = self.rng.choice(previous, HALF // 4, replace=False)
            self.pool[self.rng.choice(HALF, HALF // 4, replace=False)] = fresh
        self.q = np.full(HALF, 1. / HALF)

    def contents(self, step):
        # The main batches are i.i.d. draws. Using their prefixes preserves
        # the previous mix of ages without sampling from the training RNG.
        curr = self.last[(step - 1) % self.block, :HALF // 2]
        prev = self.last[(step - 2) % self.block, :HALF // 2]
        ids = np.concatenate((curr, prev, self.pool))
        assert ids.size == self.n
        return ids, np.full(self.n, 1. / self.n)


class TailPool(Pool1024, CurrentTail):
    pass


class FixedPool(Pool1024, PanelReplay):
    pass


POOLS = {'cvar1024': TailPool, 'fixed1024': FixedPool}


def initial(log, method, seed):
    cls = ProfiledQRL if method in POOLS else QRLAgent
    # Log.initial() has a historical 256 default. Pass the explicitly
    # selected config directly to the unmodified upstream constructor.
    agent = cls.create(seed, log.obs[:1], log.actions[:1].copy(), log.h)
    assert type(agent) is cls and agent.config['batch_size'] == BATCH[method]
    assert json.loads(json.dumps(dict(agent.config))) == json.loads(json.dumps(log.h))
    return agent


def update(log, agent, panel, raw, step):
    assert raw['observations'].size == log.h['batch_size']
    if panel is None:
        # No scaling, sample pool or warmup for either baseline.
        updated, stats = agent.update(log.gather(raw))
        names = ('value/d_pos_loss', 'value/lam', 'value/d_neg_mean',
                 'actor/actor_loss', 'grad/norm', 'dynamics/dynamics_loss')
        extra = {}
    else:
        updated, stats, extra = panel.step(agent, raw, step)
        names = ('value/scale', 'value/d_neg_mean', 'actor/actor_loss', 'grad/norm')
        if step > 50:
            assert extra['exact'] == 1 and extra['degenerate'] == 0
            assert abs(extra['risk'] - log.h['eps']) < 1.e-5
    metrics = {name: float(stats[name]) for name in names}
    metrics.update(extra)
    if not np.isfinite(list(metrics.values())).all():
        raise FloatingPointError((step, metrics))
    return updated, metrics
