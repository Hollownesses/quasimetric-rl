"""Full-panel critic calibration, with bounded local backpropagation cost."""
from . import OUT
from experiments.ar_qrl.common import np,profile
from experiments.ar_qrl.agent import Replay
from experiments.ar_qrl.panel import support, panel_update
from experiments.ar_qrl.train import distances,Log,create
import hashlib

HALF = 512
WARM = 50


class PanelReplay(Replay):
    """The independent RNG in Replay owns only the composition of the panel."""
    def __init__(self,log,seed,adaptive):
        super().__init__(log,seed,adaptive)
        assert HALF%self.n==0 and HALF//self.n<=self.block
        self.panels = HALF//self.n
        self.seed = seed
        self.chain = bytes(32)
        self.weight_chain = bytes(32)
        self.back_chain = bytes(32)
        self.last_change = 0.

    def contents(self,step):
        latest = (step-1-np.arange(self.panels))%self.block
        ids = np.r_[self.last[latest].ravel(),self.pool]
        q = np.r_[np.full(HALF,.5/HALF),.5*self.q]
        assert len(ids)==2*HALF and abs(q.sum()-1.)<1.e-8 and q.min()>0
        return ids,q

    def insert(self,agent,raw,step):
        row = (step-1)%self.block
        if row==0 and step>1:
            self.refresh(agent)
        self.last[row] = raw["observations"]

    def forward(self,agent,ids):
        # A single vectorized pass for all panel rows. No cached distances.
        return np.asarray(distances(agent,self.log.obs[ids],self.log.obs[ids+1]),np.float64)

    def prepare(self,agent,raw,step):
        self.insert(agent,raw,step)
        batch = self.log.gather(raw)
        if step<=WARM:
            batch.update(local_s=batch["observations"],local_next=batch["next_observations"])
            return batch,{}
        ids,q = self.contents(step)
        self.chain = hashlib.sha256(self.chain+ids.astype("<i4").tobytes()).digest()
        self.weight_chain = hashlib.sha256(self.weight_chain+q.astype("<f8").tobytes()).digest()
        y = self.forward(agent,ids)
        if not np.isfinite(y).all():
            raise FloatingPointError("nonfinite panel distances")
        # Per-step RNG keys avoid drift when only one group can integrate exactly.
        rng = np.random.default_rng(np.random.SeedSequence([self.seed,45319,step]))
        if y.max()<=1e-8:
            a,ix,w,den,k = 1.,np.arange(self.n),np.zeros(self.n),1.,0
        else:
            a,ix,w,den,k = support(y,q,self.log.h["eps"],self.n,rng)
        selected = ids[ix]
        self.back_chain = hashlib.sha256(self.back_chain+selected.astype("<i4").tobytes()).digest()
        batch.update(local_s=self.log.obs[selected],local_next=self.log.obs[selected+1],
                     panel_a=np.float32(a),panel_denom=np.float32(den),panel_weight=w.astype("f"))
        u = np.maximum(y*float(batch["panel_a"])-1,0.)
        risk = q@(u*u)
        pull = q*u
        stat = dict(risk=float(risk),r2=float(u@u/len(u)),active=k,
                    unique=int(len(np.unique(selected[w>0]))),
                    exact=int(k<=self.n),qess=float(1/(len(q)*np.sum(q*q))),
                    pull_ess=float(pull.sum()**2/max(pull@pull,1e-30)),
                    max_mass=float(q.max()),degenerate=int(k==0))
        if k>0 and abs(risk-self.log.h["eps"])>1.e-5:
            raise ArithmeticError("panel root outside tolerance")
        return batch,stat

    def step(self,agent,raw,i):
        batch,metrics = self.prepare(agent,raw,i)
        if i<=WARM:
            updated,stats = agent.update(batch)
        else:
            updated,stats = panel_update(agent,batch)
        return updated,stats,metrics

    def hashes(self):
        return {k:getattr(self,k).hex() for k in ("chain","weight_chain","back_chain")}

    def recover(self,path,hashes):
        self.load(path)
        for k,v in hashes.items():
            setattr(self,k,bytes.fromhex(v))

    def scale(self,agent,step):
        ids,q = self.contents(step)
        raw = self.forward(agent,ids)
        a,u = profile(raw,q,self.log.h["eps"])
        return a,float(q@(u*u))

