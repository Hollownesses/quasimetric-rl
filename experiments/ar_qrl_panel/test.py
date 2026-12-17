"""Check matched data, scale, cached state and the local gradient formula."""
from . import OUT
from .model import PanelReplay,Log,create,panel_update,profile,np
from experiments.ar_qrl.train import tree_hash,identical
from experiments.ar_qrl.agent import local_values
from experiments.ar_qrl.common import save
import hashlib


def run(env):
    log = Log(env)
    a = create(log,0,"ar")
    np.random.seed(0)
    stream = hashlib.sha256()
    states = [PanelReplay(log,0,j) for j in (False,True)]
    for i in range(1,51):
        raw = log.draw(stream)
        for r in states:
            r.insert(a,raw,i)
    raw = log.draw(stream)
    raw_next = log.draw(stream)
    first_panels = []
    metrics = []
    for r in states:
        batch,stat = r.prepare(a,raw,51)
        first_panels.append(r.chain.hex())
        ids,q = r.contents(51)
        y = r.forward(a,ids)
        np.testing.assert_allclose(y,local_values(log,a,ids),atol=2e-5,rtol=2e-5)
        s,u = profile(y,q,.05)
        v = np.random.default_rng(78467).normal(size=len(y))
        derivative = -s*((q*u)@v)/((q*u)@y)
        fd = (profile(y+v*1e-6,q,.05)[0]-profile(y-v*1e-6,q,.05)[0])/2.e-6
        np.testing.assert_allclose(derivative,fd,atol=1.e-7,rtol=1.e-5)
        new,stats = panel_update(a,batch)
        assert all(np.isfinite(np.asarray(x)).all() for x in stats.values())
        assert tree_hash(new.network.params)!=tree_hash(a.network.params)
        identical(new.network.params["modules_lam"],a.network.params["modules_lam"])
        metrics.append(dict(**stat,scale=s,derivative=derivative,fd=fd))
        path = OUT/env/"replay_test.npz"
        path.parent.mkdir(parents=True,exist_ok=True)
        r.write(path)
        again = PanelReplay(log,0,r.adaptive)
        again.recover(path,r.hashes())
        b1,d1 = r.prepare(a,raw_next,52)
        b2,d2 = again.prepare(a,raw_next,52)
        assert r.hashes()==again.hashes() and d1==d2
        for key in b1:
            np.testing.assert_array_equal(b1[key],b2[key])
    f,t = states
    assert f.chain==t.chain and f.weight_chain!=t.weight_chain
    assert np.allclose(f.q,1/512) and np.ptp(t.q)>0
    assert first_panels[0]==first_panels[1]
    info = dict(env=env,first_panel=first_panels[0],panel_hash_52=f.hashes()["chain"],init=tree_hash(a.network.params),
                paired=True,reload=True,fixed=metrics[0],ar=metrics[1])
    save(OUT/env/"test.json",info)
    print(info,flush=True)


if __name__=="__main__":
    for name in ("pointmaze","powderworld"):
        run(name)

