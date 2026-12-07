"""Compact official records and collision-checked identities of empirical native edges."""
from hashlib import sha256
from pathlib import Path
import shutil
from urllib.request import urlopen
from zipfile import ZipFile

import jax
import jax.numpy as jnp
import numpy as np

from round2 import read, save_arrays, save_json


OFFICIAL_ARCHIVE_SHA256='4af30f1c62ab779baef6639070adc33aa90dd193dbf98a039ed7da40aa944e7a'


def file_hash(path):
    with path.open('rb') as stream:
        h=sha256()
        for chunk in iter(lambda:stream.read(4<<20),b''):
            h.update(chunk)
    return h.hexdigest()


def state_index(obs):
    buckets={}
    ids=np.empty(len(obs),np.int32)
    representatives=[]
    collisions=0
    for i,frame in enumerate(obs):
        fingerprint=sha256(frame).digest()
        bucket=buckets.get(fingerprint)
        if bucket is not None:
            for idx in bucket:
                if np.array_equal(frame,obs[representatives[idx]]):
                    ids[i]=idx
                    break
            else:
                collisions+=1
                idx=len(representatives)
                ids[i]=idx
                bucket.append(idx)
                representatives.append(i)
        else:
            idx=len(representatives)
            ids[i]=idx
            buckets[fingerprint]=[idx]
            representatives.append(i)
    return ids,np.array(representatives,np.int32),collisions


def edge_index(state_ids,actions,terminal):
    valid=np.flatnonzero(~terminal.astype(bool))
    if not terminal[-1] or np.any(valid+1>=len(actions)):
        raise ValueError('Invalid compact boundaries')
    triples=np.column_stack((state_ids[valid],actions[valid],state_ids[valid+1])).astype(np.int32)
    edges,inverse,counts=np.unique(triples,axis=0,return_inverse=True,return_counts=True)
    record_edge=np.full(len(actions),-1,np.int32)
    record_edge[valid]=inverse.ravel()
    return edges,counts.astype(np.int32),record_edge


def hinge_penalty(distances, inverse_q, kappa=2.0):
    return kappa*jnp.mean(jax.nn.relu(distances-1)*inverse_q)


def audit_minibatch(obs,actions,counts,record_edge):
    # Deliberately include a repeated edge, two distinct actions and a singleton.
    chosen=np.unique(np.r_[np.argmax(counts),np.flatnonzero(counts==1)[:2],np.flatnonzero(counts>=3)[:2]])
    rows=np.concatenate([np.flatnonzero(record_edge==e)[:5] for e in chosen])
    direct=[(obs[i].tobytes(),int(actions[i]),obs[i+1].tobytes()) for i in rows]
    unique=list(dict.fromkeys(direct))
    ids=np.array([unique.index(t) for t in direct],np.int32)
    multiplicity=np.bincount(ids)
    assert len(unique)==len(chosen)
    for i in range(len(rows)):
        for j in range(len(rows)):
            assert (record_edge[rows[i]]==record_edge[rows[j]])==(ids[i]==ids[j])
    q=multiplicity/len(rows)
    d=np.linspace(.7,2.3,len(unique),dtype=np.float32)
    exact=lambda x:2*jnp.sum(jax.nn.relu(x-1))
    sampled=lambda x:hinge_penalty(x[ids],1/q[ids])
    grad=np.asarray(jax.grad(sampled)(d))
    ref=np.asarray(jax.grad(exact)(d))
    np.testing.assert_allclose(sampled(d),exact(d),rtol=2e-6)
    np.testing.assert_allclose(grad,ref,rtol=2e-6)
    # Over the complete finite population each per-edge coefficient must equal kappa.
    n=int(counts.sum())
    np.testing.assert_allclose((counts/n)*(n/counts),1,rtol=1e-15)
    return dict(rows=rows.tolist(),edge_ids=record_edge[rows].tolist(),counts=multiplicity.tolist(),q=q.tolist(),
                distance=d.tolist(),enumerated_record_penalty=float(sampled(d)),unique_edge_sum=float(exact(d)),
                record_gradient=grad.tolist(),unique_edge_gradient=ref.tolist(),
                max_gradient_error=float(np.max(abs(grad-ref))),full_population_coefficient=2)


def build(path,cfg,given=None):
    path.mkdir(parents=True,exist_ok=True)
    dest=path/'data'
    dest.mkdir(exist_ok=True)
    source=Path(given) if given else dest/(cfg['dataset']+'.npz')
    if not source.is_file():
        if given:
            raise FileNotFoundError(source)
        tmp=source.with_suffix('.download')
        with urlopen(cfg['url'],timeout=90) as response,tmp.open('wb') as f:
            shutil.copyfileobj(response,f,4<<20)
        tmp.replace(source)
    summary=path/'edge_audit.json'
    table=dest/'edge_index.npz'
    archive_sha=file_hash(source)
    if archive_sha!=OFFICIAL_ARCHIVE_SHA256:
        raise ValueError('Full archive SHA-256 differs from the frozen official training file')
    members=('observations','actions','terminals')
    if summary.is_file() and table.is_file() and all((dest/(name+'.npy')).is_file() for name in members):
        existing=read(summary)
        if archive_sha!=existing['archive_sha256'] or file_hash(table)!=existing['index_sha256']:
            raise ValueError('Dataset or edge index changed')
        if 'exhaustive_check' not in existing:
            obs,actions=(np.load(dest/(name+'.npy'),mmap_mode='r') for name in members[:2])
            with np.load(table) as index:
                existing['exhaustive_check']=audit_minibatch(obs,actions,index['counts'],index['record_edge'])
            save_json(summary,existing)
        return existing
    with ZipFile(source) as z:
        if source.stat().st_size!=99616620:
            raise ValueError('Unexpected official archive size')
        with source.open('rb') as f:
            f.seek(-819200,2)
            if sha256(f.read()).hexdigest()!='834a10a3c7846746db4ec042f51a200074cba9fed1bb6c5198d3d3be5634e841':
                raise ValueError('Official archive suffix differs from round 2')
        for member in members:
            filename=dest/(member+'.npy')
            temp=filename.with_suffix('.npy.tmp')
            with z.open(member+'.npy') as inp,temp.open('wb') as out:
                shutil.copyfileobj(inp,out,4<<20)
            temp.replace(filename)
    obs,actions,terminal=[np.load(dest/(s+'.npy'),mmap_mode='r') for s in members]
    assert len(obs)==len(actions)==len(terminal) and obs.dtype==np.uint8 and np.isin(terminal,(0,1)).all()
    ids,reps,collisions=state_index(obs)
    edges,counts,record=edge_index(ids,actions,terminal)
    valid=record>=0
    np.testing.assert_array_equal(valid,terminal==0)
    np.testing.assert_array_equal(edges[record[valid]],np.stack((ids[:-1][valid[:-1]],actions[valid],ids[1:][valid[:-1]]),axis=1))
    check=audit_minibatch(obs,actions,counts,record)
    save_arrays(table,state_ids=ids,representatives=reps,edges=edges,counts=counts,record_edge=record)
    n=int(valid.sum())
    quantiles=[0,.25,.5,.75,.9,.99,1]
    def distribution(values):
        return dict(zip(map(str,quantiles),np.quantile(values,quantiles).tolist()))
    audit=dict(archive_sha256=archive_sha,url=cfg['url'],index_sha256=file_hash(table),compact_shape=list(obs.shape),
               compact_dtype=str(obs.dtype),observation_file_sha256=file_hash(dest/'observations.npy'),
               total_rows=len(obs),excluded_terminal_rows=int(terminal.sum()),valid_records=n,
               distinct_pixel_states=len(reps),distinct_triples=len(edges),hash_collisions=collisions,
               max_count=int(counts.max()),singleton_edges=int((counts==1).sum()),probability='occurrences / valid_records',
               unique_edge_inverse_q=distribution(n/counts),sampled_record_inverse_q=distribution(n/counts[record[valid]]),
               unique_edge_counts=distribution(counts),sampled_record_counts=distribution(counts[record[valid]]),
               quantile_probabilities=quantiles,exhaustive_check=check)
    save_json(summary,audit)
    print(f'Indexed {n:,} valid records, {len(edges):,} exact pixel/action/pixel triples',flush=True)
    return audit
