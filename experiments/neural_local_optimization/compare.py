"""Freeze a bounded optimizer screen, reuse certified QRL, and run paired repeats."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import importlib
import importlib.util
import multiprocessing
from pathlib import Path
import shutil
import subprocess
import sys
import time

from mechanism_suite.io import file_hash, object_hash, read_json, write_json
from experiments.neural_baseline_repair.qualify import worker


SCREENS = ('common_schedule','slower_dual','extra_balanced','extra_slow')


def select(root):
    rows=[]
    for name in SCREENS:
        run=root/(name+'_s2001')
        r,e=read_json(run/'run.json'),read_json(run/'evaluation.json')
        assert r['gradient_evaluations']==15000 and r['status']=='completed'
        p,f=e['probes'][0],e['diagnostics']['flow']
        rows.append(dict(name=name,path=str(run.resolve()),bad_probability=p['bad_probability'],
                         defined=p['defined'],proper=e['execution']['proper'],regret=e['execution']['regret'],
                         corrected=p['corrected'],**{k:f[k] for k in ('S','R','D','P','H','absorption','dual_saturated_fraction')}))
    feasible=[r for r in rows if r['defined'] and r['proper']]
    corrected=[r for r in feasible if r['corrected']]
    candidates=corrected or feasible
    if not candidates:
        raise RuntimeError('no screen has a defined, proper policy; retain the failed screen')
    chosen=min(candidates,key=lambda r:(r['bad_probability'],r['P'],r['name']))
    result=dict(selected=chosen['name'],selected_run=chosen['path'],any_corrected=bool(corrected),screen=rows,
                selection_rule='corrected and proper first; otherwise proper; then bad probability, P, name',
                note='a selected diagnostic candidate is not necessarily an effective improvement')
    write_json(root/'selection.json',result)
    return result


def qrl_equivalence(baseline, data):
    import torch
    from mechanism_suite.methods import create_method
    from mechanism_suite.data import Sampler
    torch.set_num_threads(1)
    package=baseline/'source/mechanism_suite'
    spec=importlib.util.spec_from_file_location('_certified_qrl',package/'__init__.py',submodule_search_locations=[str(package)])
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    old=importlib.import_module('_certified_qrl.methods')
    checked=[]
    for method in read_json(baseline/'config.json')['methods']:
        a=old.create_method('qrl',data,method['config'],2001)
        b=create_method('qrl',data,method['config'],2001)
        sampler=Sampler(data,3001,'stratified')
        for clock in (0,5999):
            a.steps=b.steps=clock
            for _ in range(16):
                batch=sampler.sample(512);a.update(batch);b.update(batch)
                for key,v in a.networks.state_dict().items():
                    torch.testing.assert_close(v,b.networks.state_dict()[key],rtol=0,atol=0)
        checked.append(dict(label=method['label'],identical_updates=32,included_decay_phase=True))
    return checked


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',required=True,type=Path)
    parser.add_argument('--baseline',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args()
    root,baseline,out=args.root.resolve(),args.baseline.resolve(),args.out.resolve()
    selection=select(root)
    chosen=Path(selection['selected_run']); chosen_record=read_json(chosen/'run.json')
    config=read_json(baseline/'config.json')
    config['description']='Frozen local-method diagnostic candidate versus reused certified QRL budgets; seed 2001 is development'
    config['matrix_wall_seconds']=1500
    config['training']['wall_seconds']=300
    local=dict(label='local_complementarity',name='local_complementarity',config=chosen_record['method_config'])
    if chosen_record['planned_steps']!=config['training']['steps']:
        local['training']=dict(steps=chosen_record['planned_steps'],checkpoint_every=chosen_record['checkpoint_every'])
    config['methods'].append(local)
    write_json(Path('configs/mechanism_suite/local_comparison.json'),config)
    out.mkdir(parents=True,exist_ok=False)
    write_json(out/'config.json',config);write_json(out/'selection.json',selection)
    shutil.copytree(baseline/'cases/fixed_graph',out/'cases/fixed_graph')
    shutil.copytree(baseline/'source',out/'sources/qrl')
    import mechanism_suite
    current=out/'sources/current/mechanism_suite';current.mkdir(parents=True)
    for p in Path(mechanism_suite.__file__).parent.glob('*.py'):shutil.copy2(p,current/p.name)
    from mechanism_suite.data import LoggedGraph
    data=LoggedGraph.load(out/'cases/fixed_graph/train/log.npz')
    equivalence=qrl_equivalence(baseline,data)
    manifest=read_json(out/'cases/fixed_graph/manifest.json')
    slots=[]
    for seed in config['train_seeds']:
        for label in ('qrl','qrl_tight','local_complementarity'):
            slot=dict(path='runs/%s_s%d'%(label,seed),task_id=manifest['task_id'],seed=seed,
                      sampler_seed=config['sampler_seed'],label=label,status='planned',source_directory='sources/current')
            source=None
            if label!='local_complementarity':
                source=baseline/slot['path'];slot['source_directory']='sources/qrl'
            elif seed==2001:
                source=chosen;slot['source_directory']=slot['path']+'/source'
            if source is not None:
                shutil.copytree(source,out/slot['path'])
                r=read_json(out/slot['path']/'run.json')
                slot.update(status=r['status'],evaluation_status=r['evaluation_status'],reused_from=str(source))
            slots.append(slot)
    matrix=dict(schema_version=1,config_hash=object_hash(config),runs=slots,status='running',
                launcher_sha256=file_hash(__file__),qrl_equivalence=equivalence,
                note='ten certified QRL runs and the selected development run are reused without changing their metadata')
    write_json(out/'matrix.json',matrix)
    settings=dict(config['training'],**local.get('training',{}))
    start=time.monotonic();deadline=start+config['matrix_wall_seconds']
    with ProcessPoolExecutor(2,mp_context=multiprocessing.get_context('spawn')) as pool:
        jobs={pool.submit(worker,out/'cases/fixed_graph',out/s['path'],s,local,settings,deadline):s
              for s in slots if s['status']=='planned'}
        for future in as_completed(jobs):
            s=jobs[future];r=future.result()
            s.update(status=r['status'],evaluation_status=r.get('evaluation_status','not_evaluated'))
            if r.get('error'):s['error']=r['error']
            write_json(out/'matrix.json',matrix)
            print(s['path'],s['status'],flush=True)
    matrix.update(new_training_elapsed_seconds=time.monotonic()-start,
                  status='completed' if all(s['status']=='completed' and s.get('evaluation_status')=='completed' for s in slots) else 'incomplete')
    write_json(out/'matrix.json',matrix)
    from mechanism_suite.report import write_report
    from mechanism_suite.baseline import qualify
    write_report(out);qrl_gate=qualify(out)
    rechecks=[]
    for s in slots:
        if s.get('evaluation_status')!='completed':continue
        run=out/s['path'];destination=run/'comparison_recheck.json'
        subprocess.run([sys.executable,'-m','mechanism_suite','evaluate','--run',str(run),'--out',str(destination)],
                       cwd=out/s['source_directory'],check=True,capture_output=True,text=True)
        rechecks.append(dict(run=s['path'],identical=read_json(destination)==read_json(run/'evaluation.json')))
    write_json(out/'checkpoint_rechecks.json',rechecks)
    print(dict(selected=selection['selected'],qrl_qualified=qrl_gate['passed'],
               rechecks=len(rechecks),identical=all(r['identical'] for r in rechecks)),flush=True)
    return 0 if matrix['status']=='completed' and qrl_gate['passed'] and all(r['identical'] for r in rechecks) else 1


if __name__=='__main__':
    raise SystemExit(main())
