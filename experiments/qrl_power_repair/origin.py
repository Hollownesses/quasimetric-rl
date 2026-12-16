"""At fixed initial weights, intervene only on observation coordinates, keeping all transitions."""
import hashlib
from .assess import Log,OUT,save,np,jnp,jax


def main():
    log=Log('pointmaze')
    np.random.seed(0)
    agent = log.initial('qrl',0)
    x = log.obs[log.ids].astype(np.float64)
    mu = x.mean(axis=0)
    scale = np.sqrt(np.mean((x-mu)**2))
    phi = agent.network.params['modules_value']['phi']['Dense_0']
    bias = jax.random.normal(jax.random.PRNGKey(4267),phi['bias'].shape)
    # Independent constant dimension with initial magnitude equal to the input's RMS over the log.
    b = bias*jnp.sqrt(jnp.mean(phi['kernel']**2)*2)
    h=hashlib.sha256()
    samples = [log.gather(log.draw(h)) for _ in range(128)]
    obs = np.array([p['observations'] for p in samples])
    nex = np.array([p['next_observations'] for p in samples])
    goals = np.array([p['value_goals'] for p in samples])
    @jax.jit
    def f(agent,o,n,g):
        return agent.network.select('value')(o,n),agent.network.select('value')(o,g)
    out={}
    for key,center,sc,offset in [('original',np.zeros(2),1,0),('translated',mu,1,0),
                                 ('scaled',mu,scale,0),('lifted',mu,scale,b)]:
        import copy
        par=copy.deepcopy(agent.network.params)
        par['modules_value']['phi']['Dense_0']['bias'] += offset
        current=agent.replace(network=agent.network.replace(params=par))
        arr=[((a-center)/sc).astype('f') for a in (obs,nex,goals)]
        pred=[f(current,o,n,g) for o,n,g in zip(*arr)]
        e,d=[np.concatenate(t).astype(float) for t in zip(*pred)]
        top=e>=np.quantile(e,.999)
        loc=obs.reshape(-1,2)[top]
        values=dict(max_e=e.max(),median_e=np.median(e),mean_query=d.mean(),
                     p999=np.quantile(e,.999),max_price=e.max()**31,
                     fraction_within_one_of_coordinate_origin=(np.linalg.norm(loc-center,axis=-1)<1).mean(),
                     radius_median=np.median(np.linalg.norm(loc-center,axis=-1)))
        out[key]=values
        print(key,values,flush=True)
    save(OUT/'origin.json',dict(stats=out,center=mu,scale=scale,stream=h.hexdigest()))


if __name__=='__main__':
    main()
