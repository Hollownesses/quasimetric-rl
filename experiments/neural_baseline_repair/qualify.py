"""Run the frozen one-graph baseline protocol in isolated processes, then audit it.

The same config also works with the ordinary sequential mechanism_suite run CLI.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from pathlib import Path
import shutil
import time

from mechanism_suite.io import file_hash, object_hash, read_json, write_json


def worker(case, output, slot, method, settings, deadline):
    from mechanism_suite.runner import train
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return dict(status='not_started_budget_exhausted')
    settings = dict(settings, wall_seconds=min(settings['wall_seconds'], remaining))
    try:
        return train(case, output, method['name'], method['config'], seed=slot['seed'],
                     sampler_seed=slot['sampler_seed'], label=slot['label'], **settings)
    except Exception as exc:
        return dict(status='setup_failed', error=type(exc).__name__+': '+str(exc))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--workers', type=int, default=2, choices=[1,2])
    args = p.parse_args()
    from mechanism_suite.tasks import prepare_case
    from mechanism_suite.report import write_report
    from mechanism_suite.baseline import qualify
    from mechanism_suite.runner import reevaluate
    config, root = read_json(args.config), args.out.resolve()
    t = config['tasks']
    assert all(len(t[k]) == 1 for k in ('nodes','families','arms','seeds'))
    task = dict(nodes=t['nodes'][0],family=t['families'][0],arm=t['arms'][0],seed=t['seeds'][0])
    root.mkdir(parents=True,exist_ok=False)
    write_json(root/'config.json',config)
    import mechanism_suite
    archive = root/'source/mechanism_suite'
    archive.mkdir(parents=True)
    for source in Path(mechanism_suite.__file__).parent.glob('*.py'):
        shutil.copy2(source, archive/source.name)
    case = root/'cases'/'fixed_graph'
    cm = prepare_case(case,task,[m['config']['risk_budget'] for m in config['methods']])
    slots = [dict(path='runs/%s_s%d'%(m['label'],seed),task_id=cm['task_id'],seed=seed,
                  sampler_seed=config['sampler_seed'],label=m['label'],status='planned')
             for seed in config['train_seeds'] for m in config['methods']]
    matrix = dict(schema_version=1, config_hash=object_hash(config), status='running', runs=slots,
                  workers=args.workers, launcher_sha256=file_hash(__file__))
    write_json(root/'matrix.json',matrix)
    started = time.monotonic()
    deadline = started + config['matrix_wall_seconds']
    methods = {m['label']:m for m in config['methods']}
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        jobs = {pool.submit(worker,case,root/s['path'],s,methods[s['label']],config['training'],deadline):s for s in slots}
        for future in as_completed(jobs):
            slot = jobs[future]
            result = future.result()
            slot.update(status=result['status'], evaluation_status=result.get('evaluation_status','not_evaluated'))
            if 'error' in result: slot['error'] = result['error']
            write_json(root/'matrix.json',matrix)
            print(slot['path'],slot['status'],flush=True)
    matrix.update(elapsed_seconds=time.monotonic()-started,
                  status='completed' if all(s['status']=='completed' and s['evaluation_status']=='completed' for s in slots) else 'incomplete')
    write_json(root/'matrix.json',matrix)
    write_report(root)
    result = qualify(root)
    rechecks = []
    for slot in slots:
        if slot['evaluation_status'] != 'completed': continue
        run = root/slot['path']
        reevaluate(run,run/'evaluation_recheck.json')
        same = read_json(run/'evaluation.json') == read_json(run/'evaluation_recheck.json')
        rechecks.append(dict(run=slot['path'],identical=same))
    write_json(root/'checkpoint_rechecks.json',rechecks)
    print(dict(qualified=result['passed'], checkpoint_rechecks=rechecks),flush=True)
    return 0 if result['passed'] and all(c['identical'] for c in rechecks) else 1


if __name__ == '__main__':
    raise SystemExit(main())
