"""Post-hoc check for reweighting versus simple amplification. No optimizer steps."""
import argparse
import numpy as np
from .common import OUT, METHODS, read, save, digest, kappa
from .bench import Log, fs, tree_hash, distances
from .agent import local_loss
import jax
import jax.numpy as jnp

MODES = (*METHODS, "bt16")
BATCHES = 16


def build_measure(template, budget):
    value = template.network.select("value")

    def dot(a, b):
        return sum(jnp.vdot(x, y) for x, y in
                   zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)))

    @jax.jit
    def measure(params, states, successors):
        d, vjp = jax.vjp(lambda p: value(states, successors, params=p), params)

        def gradient(mode):
            dy = jax.grad(lambda y: local_loss(y, budget, mode))(d)
            return vjp(dy)[0]

        standard = gradient("qrl")
        norms = []
        for mode in MODES[1:]:
            alt = gradient(mode)
            factor = kappa(mode) if mode != "l4" else 1.
            dif = jax.tree_util.tree_map(lambda a, b: a - factor * b, alt, standard)
            norms.append(jnp.array([dot(standard, standard), dot(alt, alt),
                                    dot(standard, alt), dot(dif, dif)]))
        return d, jnp.stack(norms)

    return measure


def compute(env):
    log = Log(env)
    template = log.initial("qrl", 0)
    b = log.h["eps"]
    batch = log.h["batch_size"]
    measure = build_measure(template, b)
    summary = {}
    for mode in MODES:
        path = OUT / env / "seed0" / mode
        if not (path / "result.json").exists():
            continue
        endpoint = read(path / "result.json")
        assert digest(path / "state.msgpack") == endpoint["sha256"]
        # All four agents use the same network and differ only in the objective.
        state = fs.from_bytes(template, (path / "state.msgpack").read_bytes())
        params = state.network.params
        assert tree_hash(params) == endpoint["final"]
        with np.load(path / "probe.npz") as probes:
            idx = probes["indices"]
            saved = probes["local"].astype(np.float64)
        assert len(idx) >= batch * BATCHES
        if mode == "qrl":
            first = idx
        np.testing.assert_array_equal(idx, first)
        z = np.maximum(saved - 1., 0.)**2
        row = dict(model=endpoint["final"], checked_batches=BATCHES,
                   checked_samples=batch * BATCHES, all_probe_samples=len(z),
                   above_mass=z[z > b].sum() / z.sum(), local={})
        grams = []
        max_delta = 0.
        crossed = 0
        for i in range(BATCHES):
            s = slice(i * batch, (i+1) * batch)
            x, y = log.obs[idx[s]], log.obs[idx[s]+1]
            original = np.asarray(distances(state, x, y))
            np.testing.assert_array_equal(original, saved[s])
            d, g = measure(params, x, y)
            # The XLA program including the pullback need not fuse in the same order.
            np.testing.assert_allclose(d, saved[s], rtol=1e-4, atol=2e-4)
            max_delta = max(max_delta, np.max(np.abs(np.asarray(d) - saved[s])))
            crossed += int(((np.asarray(d) > 1 + np.sqrt(b)) != (z[s] > b)).sum())
            grams.append(np.asarray(g, np.float64))
        row["max_abs_fused_forward_error"] = max_delta
        row["fused_threshold_changes"] = crossed
        grams = np.asarray(grams)
        assert np.isfinite(grams).all()
        for alt, (xx, yy, xy, dd) in zip(MODES[1:], grams.sum(axis=0)):
            cosine = xy / np.sqrt(xx * yy)
            assert abs(cosine) <= 1.00001
            entry = dict(norm_ratio=np.sqrt(yy/xx), cosine=np.clip(cosine, -1., 1.))
            if alt != "l4":
                entry["relative_to_k_times_qrl"] = np.sqrt(dd/xx) / kappa(alt)
            row["local"][alt] = entry
        row["grams"] = grams
        summary[mode] = row
        print(env, mode, "mass %.5f" % row["above_mass"],
              [(m, round(e["norm_ratio"], 4), round(e["cosine"], 7))
               for m, e in row["local"].items()], flush=True)
    if len(summary) == len(MODES):
        save(OUT / env / "gradients.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("env", choices=("pointmaze", "powderworld"))
    compute(p.parse_args().env)
