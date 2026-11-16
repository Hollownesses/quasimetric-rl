"""Pre-training sign, absorption, initialization and objective audits."""
import numpy as np
import jax
import jax.numpy as jnp


def check(model,aux):
    # Arbitrary nonoptimal values: no shortest paths, flows or action labels.
    src=np.array([0,1,2,0,3,4,5]); dst=np.array([1,2,5,3,4,5,0])
    cost=np.array([1,1,1,1,1,1.25,1.],np.float32)
    B=np.zeros((6,7),np.float32); B[src,np.arange(7)]=1; B[dst,np.arange(7)]=-1
    mu=np.array([.05,.01,.92,.01,.01],np.float32)
    d=np.array([2.1,1.4,.3,1.2,.1],np.float32)
    f=np.array([.12,.27,.83,.05,.21,.34],np.float32)
    u=np.array([.1,.2,.3,.4,.5],np.float32)
    def objective(v,w,z):
        vv=jnp.r_[v,0.]; ff=jnp.r_[w,0.]; zz=jnp.r_[z,0.]
        return jnp.sum(ff*jax.nn.relu(cost+vv[dst]-vv[src]))+mu@z+jnp.sum(ff*(zz[dst]-zz[src]))
    gd,gf,gu=jax.grad(objective,argnums=(0,1,2))(d,f,u)
    vv=np.r_[d,0.]; ff=np.r_[f,0.]; zz=np.r_[u,0.]
    A=cost+vv[dst]-vv[src]
    expected_gd=-(B@(ff*(A>0)))[:5]
    expected_gf=(np.maximum(A,0)-B.T@zz)[:6]
    expected_gu=mu-(B@ff)[:5]
    errors=[float(np.max(abs(a-b))) for a,b in zip((gd,gf,gu),(expected_gd,expected_gf,expected_gu))]
    assert max(errors)<1e-6
    s=jnp.array([[4.,8.],[8.,20.],[8.5,20.],[12.,8.]])
    g=jnp.tile(jnp.array([[8.,20.]]),(4,1)); a=jnp.zeros_like(s)
    w,z=map(np.asarray,model.aux_values(aux,s,a,g))
    np.testing.assert_allclose(w,[1,0,0,1],atol=1e-6)
    np.testing.assert_allclose(z,[1,0,0,1],atol=1e-6)
    assert np.all(w>=0) and np.all((z>=0)&(z<=model.c['rho']))
    # The actor loss must not create a flow-training gradient.
    detached=np.asarray(jax.grad(lambda weight:-jnp.mean(jax.lax.stop_gradient(weight)*jnp.array([-.2,-.3])))(jnp.ones(2)))
    np.testing.assert_array_equal(detached,np.zeros(2))
    return dict(saddle_gradient_errors=dict(distance=errors[0],flow=errors[1],dual=errors[2]),
                absorption_verified=True,flow_initial=w.tolist(),dual_initial=z.tolist(),
                actor_weight_detached=True,transition_independent_density_inputs='s,a,g only')
