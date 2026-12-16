"""Evaluate AWR weights for logged actions, split by the three native input stages."""
import numpy as np
from .common import OUT, METHODS, read, save, digest
from .bench import Log, PW, distances, fs, tree_hash


def analyze():
    env = "powderworld"
    log = Log(env)
    template = log.initial("qrl", 0)
    h = log.h
    assert h["actor_loss"] == "awr" and h["actor_p_trajgoal"] == 1.
    base = OUT / env / "seed0"
    with np.load(base / "qrl" / "probe.npz") as probe:
        idx = probe["indices"]
    np.random.seed(73901)
    batch = log.gc.sample(len(idx), idxs=idx, evaluation=True)
    goal = batch["actor_goals"]
    np.testing.assert_array_equal(idx, batch["observations"])
    last = np.flatnonzero(np.load(PW / "terminals.npy"))
    start = np.r_[0, last[:-1]+1]
    episode = np.searchsorted(last, idx)
    assert ((goal >= idx) & (goal <= last[episode])).all()
    phase = (idx - start[episode]) % 3
    angles = dict(indices=idx, goals=goal, phase=phase)
    report = {}
    for m in (*METHODS, "bt16"):
        folder = base / m
        meta = read(folder / "result.json")
        with np.load(folder / "probe.npz") as probe:
            np.testing.assert_array_equal(idx, probe["indices"])
        assert digest(folder / "state.msgpack") == meta["sha256"]
        agent = fs.from_bytes(template, (folder / "state.msgpack").read_bytes())
        assert tree_hash(agent.network.params) == meta["final"]
        parts = []
        for start_idx in range(0, len(idx), h["batch_size"]):
            sl = slice(start_idx, start_idx + h["batch_size"])
            targets = log.obs[goal[sl]]
            now, nxt = [np.asarray(distances(agent, log.obs[idx[sl] + offset], targets))
                        for offset in (0, 1)]
            parts.append(now - nxt)
        a = np.concatenate(parts).astype(np.float64)
        assert np.isfinite(a).all()
        angles[m] = a
        details = []
        for stage in range(3):
            adv = a[phase == stage]
            log_w = h["alpha"] * adv
            weights = np.minimum(100., np.exp(np.minimum(log_w, np.log(100.))))
            details.append(dict(stage=stage, count=len(adv), near_zero=np.mean(np.abs(adv)<.01),
                                median_abs=np.median(np.abs(adv)), capped=np.mean(log_w>=np.log(100.)),
                                ess_fraction=np.mean(weights)**2 / np.mean(weights**2)))
        report[m] = dict(model=meta["final"], stages=details)
        print(m, "near_zero", [round(r["near_zero"], 4) for r in details], "capped",
              [round(r["capped"], 4) for r in details], flush=True)
    np.savez_compressed(OUT / env / "actor_probe.npz", **angles)
    save(OUT / env / "actor_probe.json", report)


if __name__ == "__main__":
    analyze()
