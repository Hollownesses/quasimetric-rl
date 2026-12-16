"""Critic-only rank-one preconditioner. The objective and Adam states stay native."""
import jax
import jax.numpy as jnp
import optax

tree = jax.tree_util.tree_map
leaves = jax.tree_util.tree_leaves
VALUE = 'modules_value'
FLOOR = 0.1  # current gradient coefficient in Adam with beta1=.9
DIAGS = ('ess_fraction', 'attenuation', 'slope_adam', 'slope_before_guard',
         'slope_final', 'quadratic', 'guard', 'grad_norm', 'step_norm_ratio',
         'step_change_ratio', 'actual_slope', 'model_loss')


def dot(a, b):
    return sum(jnp.sum(u*v) for u, v in zip(leaves(a), leaves(b)))


def price_shape(edge, exponent, cap):
    """The edge derivative of kernel.Adaptive.value_loss, up to a common factor."""
    radius = jnp.exp(jnp.log(cap)/exponent)
    base = jnp.where(edge > radius, radius, edge)
    price = jnp.where(edge > radius, cap, base**exponent)
    # Peak normalization keeps moments finite; the projector ignores the scale.
    peak = price.max()
    scaled = price / jnp.where(peak > 0, peak, 1.)
    mean = scaled.mean()
    rms = jnp.sqrt((scaled**2).mean())
    r = jnp.where(rms > 0, mean / jnp.where(rms > 0, rms, 1.), 1.)
    return jax.lax.stop_gradient(scaled-mean), jnp.clip(r, 1/jnp.sqrt(float(edge.size)), 1.)


def direction(g, h, diag, adam, r, protect=True):
    """Return positive direction d in theta' = theta - lr*d, in raw critic coordinates.

    P = D - (1-r) (D h)(D h)^T/(h^T D h). For h=0 use P=D.
    Project P*mhat in the inverse-P norm onto g^T d >= FLOOR*g^T P g.
    adam is the ordinary positive D*mhat (computed by the pinned optimizer).
    """
    dh = tree(jnp.multiply, diag, h)
    dg = tree(jnp.multiply, diag, g)
    hh = dot(h, dh)
    attenuation = jnp.where(hh > 0, r, 1.)
    coeff = (1.-attenuation) / jnp.where(hh > 0, hh, 1.)
    beta_g = coeff*dot(g, dh)
    beta_m = coeff*dot(h, adam)
    pg = tree(lambda a, b: a-b*beta_g, dg, dh)
    nominal = tree(lambda a, b: a-b*beta_m, adam, dh)
    curvature = dot(g, pg)
    old = dot(g, adam)
    before = dot(g, nominal)
    gg = dot(g, g)
    active = gg > 0
    safe_curvature = jnp.where(curvature > 0, curvature, 1.)
    shift = jnp.where(protect, jnp.maximum(0., FLOOR-before/safe_curvature), 0.)
    d = tree(lambda a, b: jnp.where(protect, jnp.where(active, a+shift*b, jnp.zeros_like(a)), a), nominal, pg)
    diff = tree(jnp.subtract, d, adam)
    scale = jnp.maximum(dot(adam, adam), 1e-30)
    info = (r*r, attenuation, old, before, dot(g,d), curvature,
            (active & (shift > 0)).astype(jnp.float32), jnp.sqrt(gg),
            jnp.sqrt(dot(d,d)/scale), jnp.sqrt(dot(diff,diff)/scale))
    return d, info


def functions(center, scale, shift):
    from kernel import physical
    def transform(params):
        return physical(params, center, scale, shift)

    def effective(a):
        return a.replace(network=a.network.replace(params=transform(a.network.params)))

    @jax.jit
    def step(a, b, flags):
        precondition,protect = flags
        new_rng, rng = jax.random.split(a.rng)
        before = effective(a)
        net = a.network
        def objective(params):
            return before.total_loss(b, transform(params), rng=rng)
        (_, metrics), grads = jax.value_and_grad(objective, has_aux=True)(net.params)
        # Adam moments see exactly the native gradients, including all noncritic modules.
        updates, state = net.tx.update(grads, net.opt_state, net.params)
        lr = a.config['lr']
        exp, cap = b['controller']
        centered, r = price_shape(metrics['value/before'], exp, cap)
        def contrast(vparams):
            params = transform(dict(net.params, modules_value=vparams))
            edges = before.network.select('value')(b['observations'], b['next_observations'],
                                                    params=params)
            return jnp.mean(centered*edges)
        h = jax.grad(contrast)(net.params[VALUE])
        # optax.adam(lr) in the frozen bundle uses b2=.999, eps=1e-8, eps_root=0.
        moment = state[0]
        bc = 1. - jnp.asarray(.999, jnp.float32)**moment.count
        diag = tree(lambda nu: 1./(jnp.sqrt(nu/bc)+1e-8), moment.nu[VALUE])
        vanilla = tree(lambda u: -u/lr, updates[VALUE])
        d, info = direction(grads[VALUE], h, diag, vanilla, jnp.where(precondition,r,1.),protect)
        # When both switches are off keep the native update bit-for-bit.
        modify = precondition | (protect & ((info[6]>0) | (info[7]==0)))
        change = tree(lambda u,w: jnp.where(modify,-lr*u,w),d,updates[VALUE])
        updates = dict(updates, modules_value=change)
        params = optax.apply_updates(net.params, updates)
        actual = tree(lambda x,y:(x-y)/lr, net.params[VALUE], params[VALUE])
        slope = dot(grads[VALUE], actual)
        network = net.replace(step=net.step+1, params=params, opt_state=state)
        after = a.replace(network=network, rng=new_rng)
        # Evaluate finite changes on the actual draw, other modules held fixed.
        fixed = dict(before.network.params,modules_value=effective(after).network.params[VALUE])
        loss2,_ = before.value_loss(b,fixed)
        dyn2,_ = before.dynamics_loss(b,fixed)
        gain = metrics['value/loss'] - loss2
        joint = gain + (metrics['dynamics/dynamics_loss'] - dyn2)
        return after, jnp.stack((r*r,*info[1:],slope,metrics['value/loss'],gain,joint))
    return effective, step


ARMS = {'adam':(False,False),'pc':(True,False),'guard':(False,True),'both':(True,True)}
METRICS = DIAGS + ('distance_gain','joint_gain')
