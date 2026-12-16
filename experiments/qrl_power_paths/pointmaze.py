"""Official PointMaze training, from scratch by default. Recover using --resume."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

import numpy as np

from experiments.qrl_budget_transfer.common import ROOT, read, save, digest
from experiments.qrl_geometry_flow import official as pilot
from experiments.qrl_budget_transfer.bench import Log, tree_hash, PIN, UPSTREAM, fs


STEPS = 10000
ENV = "pointmaze-medium-navigate-v0"
HERE = ROOT / "results/qrl_power_paths_20261213/pointmaze"
RUN = HERE / "log8"
PILOT = ROOT / "results/qrl_geometry_flow_20261213/official/log8/model.json"


def snapshot(agent, folder, info):
    folder.mkdir(parents=True, exist_ok=True)
    data = fs.to_bytes(agent)
    tmp = folder/"state.part"
    tmp.write_bytes(data)
    tmp.replace(folder/"state.msgpack")
    record = dict(info, sha256=hashlib.sha256(data).hexdigest(), final=tree_hash(agent.network.params))
    save(folder/"model.json", record)
    return record


def train(resume):
    RUN.mkdir(parents=True, exist_ok=True)
    status = RUN/"progress.json"
    if status.exists() and not resume:
        raise FileExistsError("Existing run. Use --resume to continue this exact run.")
    started = time.monotonic()
    common = dict(pid=os.getpid(), env=ENV, seed=0, target=STEPS, method='log8')
    previous = read(status) if status.exists() else {}
    if previous.get('phase') == 'completed':
        return
    save(status, dict(**common, phase='loading', step=previous.get('step',0)))
    print('loading', common, flush=True)
    log = Log('pointmaze')
    ref = read(PILOT)
    assert ref['data_sha'] == log.data_sha and ref['config'] == json.loads(json.dumps(log.h))
    assert PIN == ref['pin'] and digest(UPSTREAM/'impls/agents/qrl.py') == ref['upstream']
    np.random.seed(0)
    agent = pilot.PowerAgent.create(0, log.obs[:1], log.actions[:1].copy(), log.h)
    init = tree_hash(agent.network.params)
    assert init == ref['initial']
    manifest = dict(initial=init, pin=PIN, upstream=ref['upstream'], config=log.h,
                    data_sha=log.data_sha, pilot=digest(PILOT), objective=digest(Path(pilot.__file__)),
                    source=digest(Path(__file__)), seed=0, env=ENV)
    stream = hashlib.sha256()
    slots = [RUN/'rolling0', RUN/'rolling1']
    first, slot, check, replicate = 0, 0, None, None
    if resume:
        valid = []
        for folder in slots + [RUN]:
            if (folder/'model.json').exists():
                info = read(folder/'model.json')
                if info['sha256'] == digest(folder/'state.msgpack'):
                    valid.append((info['steps'],folder,info))
        if valid:
            first, folder, info = max(valid, key=lambda x:x[0])
            assert all(info[k] == v for k,v in json.loads(json.dumps(manifest)).items())
            agent = fs.from_bytes(agent, (folder/'state.msgpack').read_bytes())
            assert tree_hash(agent.network.params) == info['final']
            for _ in range(first):
                log.draw(stream)
            assert stream.hexdigest() == info['batches']
            slot = int(folder == slots[0])
            check = first
            replicate = info.get('pilot_replay')
    print('starting at', first, 'initial', init, 'training to', STEPS, flush=True)
    for i in range(first+1, STEPS+1):
        agent, stats = agent.update(log.gather(log.draw(stream)))
        if i != 1 and i % 50:
            continue
        row = {k:float(v) for k,v in stats.items()}
        if not np.isfinite(list(row.values())).all():
            raise FloatingPointError((i,row))
        if i == ref['steps']:
            replicate = dict(same_batches=ref['batches']==stream.hexdigest(),
                             same_parameters=ref['final']==tree_hash(agent.network.params))
            print('pilot replay', replicate, flush=True)
        if i == 1 or i % 500 == 0:
            info = dict(**manifest, steps=i, batches=stream.hexdigest(), pilot_replay=replicate)
            snapshot(agent, RUN if i == STEPS else slots[slot], info)
            check, slot = i, 1-slot
        elapsed = time.monotonic() - started
        save(status, dict(**common, phase='training', step=i, resumed_from=first, seconds=elapsed,
                          checkpoint_step=check, metrics=row, pilot_replay=replicate))
        print(i, 'seconds', round(elapsed,1), 'value_loss', row['value/total_loss'],
              'mean_d', row['value/d_neg_mean'], 'risk', row['value/risk'], flush=True)
    save(status, dict(**common, phase='evaluating', step=STEPS, checkpoint_step=STEPS, pilot_replay=replicate))
    # Same 50 resets and independent 250-state ranking audit as the pilot, only after training.
    pilot.HERE = HERE
    pilot.evaluate('log8')
    ev = read(RUN/'evaluation.json')
    assert len(ev['rows']) == 50
    save(status, dict(**common, phase='completed', step=STEPS, checkpoint_step=STEPS,
                      pilot_replay=replicate, successes=ev['successes'], tasks=ev['tasks']))
    print('completed', ev['successes'], '/ 50', ev['tasks'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    try:
        train(args.resume)
    except Exception:
        path = RUN/'progress.json'
        if path.exists() and read(path).get('pid') == os.getpid():
            save(path, {**read(path), 'phase':'failed', 'error':traceback.format_exc()})
        raise
