"""Pre-outcome discovery of logged commuting strokes, simulator witnesses and grouped held-out pairs."""
from collections import defaultdict, deque
from dataclasses import replace
from functools import lru_cache
from itertools import combinations

import gymnasium as gym
import numpy as np

from fixture import collect_routes, digest, shortest_paths
from round2 import read, save_arrays, save_json
from small import archive
from training import schedule
from mixed_suffix import extend, lower_bound


def xy(cell):
    return divmod(cell,8)


def ledger(actions,terminals):
    following=defaultdict(set)
    locations=defaultdict(list)
    prefixes={0:[]}
    ends=np.flatnonzero(terminals)+1
    for ep,(start,end) in enumerate(zip(np.r_[0,ends[:-1]],ends),1):
        mask=0
        prefix=[]
        for i in range(int(start),int(end)-3,3):
            e,x,y=map(int,actions[i:i+3])
            if e!=0:
                break
            cell=8*x+y
            locations[mask,cell].append((ep,i))
            nxt=mask|(1<<cell)
            if nxt!=mask:
                following[mask].add(cell)
            prefix.append(cell)
            if nxt not in prefixes:
                prefixes[nxt]=prefix.copy()
            mask=nxt
    return following,locations,prefixes


def candidates(following,max_depth):
    @lru_cache(maxsize=None)
    def paths(root,limit):
        found={root:()}
        queue=deque([root])
        while queue:
            m=queue.popleft()
            if len(found[m])>=limit:
                continue
            for cell in sorted(following.get(m,())):
                nxt=m|(1<<cell)
                if nxt not in found:
                    found[nxt]=(*found[m],cell)
                    queue.append(nxt)
        return found
    choices=[]
    for m in sorted(following):
        if len(following[m])<2:
            continue
        for a,b in combinations(sorted(following[m]),2):
            if m==0 and (xy(a),xy(b))==((3,5),(3,6)):
                continue
            left,right=paths(m|(1<<a),max_depth-1),paths(m|(1<<b),max_depth-1)
            common=left.keys()&right.keys()
            if not common:
                continue
            merge_depth=min(j.bit_count()-m.bit_count() for j in common)
            best=None
            for j in sorted(j for j in common if j.bit_count()-m.bit_count()==merge_depth):
                suffixes=paths(j,max_depth-merge_depth)
                goal=min(suffixes,key=lambda g:(-g.bit_count(),g))
                ra=(a,*left[j],*suffixes[goal])
                rb=(b,*right[j],*suffixes[goal])
                score=(-len(ra),ra,rb)
                if best is None or score<best[0]:
                    best=(score,ra,rb)
            _,ra,rb=best
            same_x=xy(a)[0]==xy(b)[0]
            choices.append(dict(root=m,source_phase=2 if same_x else 1,x=xy(a)[0] if same_x else None,
                                a=a,b=b,routes=[ra,rb],merge_strokes=merge_depth,goal_strokes=len(ra),
                                preferred=(m==0 and (xy(a),xy(b))==((7,4),(7,5)))))
    return sorted(choices,key=lambda c:(not c['preferred'],-c['merge_strokes'],-c['goal_strokes'],c['root'],c['a'],c['b']))


def exact_remaining(meta,s,g):
    """Evaluation includes a graph shortest path only when it attains this physical lower bound."""
    if meta['cursors'][g][0]!=0:
        return None
    return lower_bound(meta['cells'][s],meta['cells'][g],meta['stone'][s],meta['stone'][g],meta['cursors'][s])


def split_pairs(pairs,successors,seed,frac):
    keys={(s,g) for s,g,_ in pairs}
    if len(keys)<2:
        return set()
    a,b=successors
    matched=[((a,g),(b,g)) for g in sorted({g for _,g in keys}) if (a,g) in keys and (b,g) in keys]
    paired={k for group in matched for k in group}
    singles=[(k,) for k in sorted(keys-paired)]
    rng=np.random.default_rng(seed)
    rng.shuffle(matched)
    rng.shuffle(singles)
    # Stratify fork pairs when both splits can contain them. Single groups fill the rounded quota.
    want=max(1,min(len(keys)-1,int(np.floor(len(keys)*frac+.5))))
    n_fork=min(len(matched),max(1,int(len(matched)*frac+.5))) if matched else 0
    if len(matched)>1:
        n_fork=min(n_fork,len(matched)-1)
    selected={k for group in matched[:n_fork] for k in group}
    selected.update(s[0] for s in singles[:max(0,want-len(selected))])
    if len(selected)==len(keys):
        return set()  # A single inseparable pair cannot populate both splits.
    return selected


def verify_induced(graph,meta,prefix,seed):
    paths={}
    for r in meta['traces'].values():
        for i,s in enumerate(r['nodes']):
            paths.setdefault(s,r['actions'][:i])
    env=gym.make('powderworld-easy-v0',mode='data_collection')
    try:
        for s,a,t in graph.edges:
            np.random.seed(seed)
            ob,_=env.reset(seed=seed)
            for x,y in prefix:
                for choice in (0,x,y):
                    ob,*_=env.step(int(choice))
            for choice in paths[s]:
                ob,*_=env.step(choice)
            np.testing.assert_array_equal(ob,graph.pixels[s])
            ob,*_=env.step(int(a))
            np.testing.assert_array_equal(ob,graph.pixels[t])
            assert digest(env.unwrapped._world)==meta['worlds'][t]
    finally:
        env.close()


def assemble(item,settings,locations,prefixes,arrays,index,split_seed):
    obs,actions,terminals=arrays
    ids,full_edges,full_counts,record=index
    root=item['root']
    prefix=[xy(k) for k in prefixes[root]]
    cfg={**settings,'painted':prefix}
    routes={name:[xy(k) for k in route] for name,route in zip(('a','b'),item['routes'])}
    graph,meta=collect_routes(cfg,settings['replay_seed'],routes,'a')
    other,meta2=collect_routes(cfg,settings['verification_seed'],routes,'a')
    np.testing.assert_array_equal(other.pixels,graph.pixels)
    assert meta==meta2
    local_to_official={}
    sources={}
    for name,route in zip(('a','b'),item['routes']):
        mask=root
        trace=meta['traces'][name]['nodes']
        sources[name]=[]
        for j,cell in enumerate(route):
            occ=locations[mask,cell]
            ep,i=occ[0]
            sources[name].append(dict(cell=xy(cell),episode=ep,record=i,episodes=sorted({e for e,_ in occ})))
            for offset,node in enumerate(trace[3*j:3*j+4]):
                np.testing.assert_array_equal(graph.pixels[node],obs[i+offset])
                assert local_to_official.setdefault(node,int(ids[i+offset]))==ids[i+offset]
            mask|=1<<cell
    assert len(local_to_official)==len(graph.pixels)
    graph,extension=extend(graph,meta,routes,prefix,item,local_to_official,arrays,ids,settings)
    reverse={v:k for k,v in local_to_official.items()}
    incl=np.flatnonzero(np.isin(full_edges[:,0],list(reverse)) & np.isin(full_edges[:,2],list(reverse)))
    natural=sorted((reverse[int(s)],int(a),reverse[int(t)],int(idx)) for idx in incl for s,a,t in [full_edges[idx]])
    edges=np.array([r[:3] for r in natural],np.int32)
    global_edges=np.array([r[3] for r in natural],np.int32)
    weights=full_counts[global_edges]
    assert set(map(tuple,graph.edges))<=set(map(tuple,edges))
    lengths=shortest_paths(edges,len(graph.pixels))
    graph=replace(graph,edges=edges,groups=np.array(['natural']*len(edges)),reach=lengths>=0)
    verify_induced(graph,meta,prefix,settings['verification_seed'])
    p=item['source_phase']
    traces=meta['traces']
    start=traces['a']['nodes'][p]
    succ=[traces[n]['nodes'][p+1] for n in ('a','b')]
    assert traces['a']['nodes'][:p+1]==traces['b']['nodes'][:p+1] and succ[0]!=succ[1]
    pairs=[]
    certified={}
    for g in range(len(graph.pixels)):
        if meta['cursors'][g][0]!=0:
            continue
        for s in np.flatnonzero(lengths[:,g]>=0):
            d=int(lengths[s,g])
            if exact_remaining(meta,s,g)==d:
                certified[int(s),g]=d
                if d>=settings['long_min_native_steps']:
                    pairs.append((int(s),g,d))
    goals={}
    for g in range(len(graph.pixels)):
        if all((s,g) in certified for s in succ):
            costs=[certified[s,g] for s in succ]
            if costs[0]==costs[1]:
                goals['long' if g==graph.final_goal else f'goal_{g}']=dict(node=g,remaining=costs)
    assert 'long' in goals
    held=split_pairs(pairs,succ,split_seed,settings['heldout_fraction'])
    queries,actor_goals=schedule(graph,settings,4096,held)
    drawn=set(map(tuple,np.unique(queries.reshape(-1,2),axis=0)))
    assert not held&drawn and all((s,g) in drawn or (s,g) in held for s,g,_ in pairs)
    for g in goals.values():
        assert ((succ[0],g['node']) in held)==((succ[1],g['node']) in held)
    ranking=[]
    for start_node in np.unique(edges[:,0]):
        out=edges[edges[:,0]==start_node]
        for l,r in combinations(out.tolist(),2):
            for g in range(len(graph.pixels)):
                if (l[2],g) in certified and (r[2],g) in certified:
                    ranking.append([int(start_node),l[1],r[1],l[2],r[2],g,certified[l[2],g],certified[r[2],g]])
    # Independent record recount for every selected edge from exact observed global IDs.
    valid=np.flatnonzero((record>=0)&np.isin(ids,list(reverse)))
    occurrences=defaultdict(list)
    for i in valid:
        if ids[i+1] in reverse:
            occurrences[reverse[ids[i]],int(actions[i]),reverse[ids[i+1]]].append(int(i))
    assert [len(occurrences[tuple(e)]) for e in edges]==weights.tolist()
    truth=dict(start=start,successors=succ,actions=[traces[n]['actions'][p] for n in ('a','b')],
               goals=goals,long_pairs=pairs,heldout_pairs=sorted(held),ranking=ranking,action_count=meta['action_count'],
               traces=traces,plant_cells=[sorted(c) for c in meta['cells']],stone_pixels=meta['stone'],
               logged_extension=extension,cursors=meta['cursors'],
               state_world_sha256=meta['worlds'],state_pixel_sha256=[digest(ob) for ob in graph.pixels],
               local_to_official=[local_to_official[i] for i in range(len(graph.pixels))],
               official_edge_ids=global_edges.tolist(),observed_records=[occurrences[tuple(e)] for e in edges],
               graph_sha256=digest(graph.pixels,edges,graph.groups,graph.reach),prefix=prefix,witnesses=sources,
               split_seed=split_seed,tape_sha256=digest(queries,actor_goals),training_long_pairs=len(pairs)-len(held),
               heldout_long_pairs=len(held),merge_strokes=item['merge_strokes'])
    data=dict(pixels=graph.pixels,edges=edges,groups=graph.groups,reach=graph.reach,final_goal=graph.final_goal,
              queries=queries,actor_goals=actor_goals,weight_natural=weights)
    return truth,data


def select(out,cfg):
    folder=out/'small'
    folder.mkdir(exist_ok=True)
    spec=cfg['small']
    import json
    from pathlib import Path
    protocol=read(Path(__file__).with_name('natural_extension.json'))
    protocol_file=folder/'natural_protocol.json'
    if protocol_file.exists():
        assert read(protocol_file)==protocol
    else:
        save_json(protocol_file,protocol)
    settings={**read(archive(cfg)/'round2_manifest.json')['settings'],'heldout_fraction':spec['heldout_fraction'],
              'long_min_native_steps':spec['long_min_steps'],
              'max_fresh_strokes':spec['max_fresh_strokes']}
    data=out/'public'/'data'
    arrays=[np.load(data/(k+'.npy'),mmap_mode='r') for k in ('observations','actions','terminals')]
    with np.load(data/'edge_index.npz') as f:
        index=[f[k] for k in ('state_ids','edges','counts','record_edge')]
    following,locations,prefixes=ledger(*arrays[1:])
    eligible=candidates(following,spec['max_fresh_strokes'])
    chosen={}
    seen=set()
    for item in eligible:
        src=item['root'],item['source_phase'],item['x']
        if src in seen:
            continue
        seen.add(src)
        a,b=xy(item['a']),xy(item['b'])
        case=f'natural_{len(chosen)+1}_{a[0]}{a[1]}_{b[0]}{b[1]}'
        chosen[case]=item
        if len(chosen)==spec['max_new_cases']:
            break
    info=dict(rule=spec['selection'],split_rule=spec['query_split'],extension_protocol=protocol,eligible_fork_pairs=len(eligible),
              distinct_eligible_sources=len({(c['root'],c['source_phase'],c['x']) for c in eligible}),cases={})
    for i,(case,item) in enumerate(chosen.items()):
        truth,inputs=assemble(item,settings,locations,prefixes,arrays,index,spec['split_seed']+i)
        dest=folder/'graphs'/case
        dest.mkdir(parents=True,exist_ok=True)
        truth=json.loads(json.dumps(truth))
        if (dest/'replay.json').exists():
            assert read(dest/'replay.json')==truth
            with np.load(dest/'inputs.npz') as old:
                for k,v in inputs.items():
                    np.testing.assert_array_equal(old[k],v)
        else:
            save_json(dest/'replay.json',truth)
            save_arrays(dest/'inputs.npz',**inputs)
        info['cases'][case]=dict(first_cells=[xy(item['a']),xy(item['b'])],prefix=truth['prefix'],
            phase=item['source_phase'],merge_strokes=item['merge_strokes'],true_remaining=truth['goals']['long']['remaining'],
            edges=len(inputs['edges']),source_episodes={k:[s['episode'] for s in v] for k,v in truth['witnesses'].items()},
            logged_extension=truth['logged_extension'],graph_sha256=truth['graph_sha256'],tape_sha256=truth['tape_sha256'],heldout=truth['heldout_long_pairs'],
            train=truth['training_long_pairs'],heldout_queries=truth['heldout_pairs'])
    info=json.loads(json.dumps(info))
    if (folder/'selection.json').exists():
        assert read(folder/'selection.json')==info
    else:
        save_json(folder/'selection.json',info)
    print('Frozen natural cases:',[(k,v['true_remaining'],v['heldout'],v['train']) for k,v in info['cases'].items()],flush=True)
