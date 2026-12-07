"""Extend a merged fork along a real logged mixed-material suffix with certified physical cost."""
from dataclasses import replace

import gymnasium as gym
import numpy as np

from fixture import digest


def lower_bound(source,target,stone_source,stone_target,cursor):
    missing=target-source
    stone_brushes=(max(0,stone_target-stone_source)+15)//16
    k=len(missing)+stone_brushes
    phase,elem,x,_=cursor
    if phase==0:
        return 3*k
    usable=(elem==0 and any(phase==1 or c==x for c,_ in missing)) or (elem==1 and stone_brushes>0)
    return 3*(k+int(not usable))-phase


def walk(prefix,route,seed,obs,actions,terminals,offset,max_strokes):
    env=gym.make('powderworld-easy-v0',mode='data_collection')
    np.random.seed(seed)
    steps=[]
    try:
        env.reset(seed=seed)
        for x,y in [*prefix,*route]:
            for a in (0,x,y):
                ob,*_=env.step(a)
        np.testing.assert_array_equal(ob,obs[offset])
        for i in range(offset,min(len(actions)-1,offset+3*max_strokes)):
            if terminals[i]:
                break
            ob,*_=env.step(int(actions[i]))
            if not np.array_equal(ob,obs[i+1]):
                break
            u=env.unwrapped
            plant=u.pw.get_bool(u._world,'plant')[0,0]
            blocks=plant.reshape(8,4,8,4).sum(axis=(1,3))
            capacity=(~u.pw.get_bool(u._world,'wall')[0,0]).reshape(8,4,8,4).sum(axis=(1,3))
            if np.any((blocks!=0)&(blocks!=capacity)):
                break
            cells=frozenset((int(x),int(y)) for y,x in np.argwhere(blocks))
            stone=int(u.pw.get_bool(u._world,'stone').sum())
            cursor=(u._action_step,u._action_elem_id,u._action_x,u._action_y)
            steps.append((ob.copy(),digest(u._world),cursor,cells,stone))
    finally:
        env.close()
    return steps


def extend(graph,meta,routes,prefix,item,local_to_official,arrays,ids,settings):
    obs,actions,terminals=arrays
    p=item['source_phase']
    succ=[meta['traces'][n]['nodes'][p+1] for n in ('a','b')]
    old_goal=graph.final_goal
    meta['stone']=[0]*len(graph.pixels)
    best=[]
    location=None
    remaining=settings['max_fresh_strokes']-item['goal_strokes']
    for off in np.flatnonzero(ids==local_to_official[old_goal]):
        off=int(off)
        steps=walk(prefix,routes['a'],settings['replay_seed'],obs,actions,terminals,off,remaining)
        for n in range(3,len(steps)+1,3):
            _,_,_,cells,stone=steps[n-1]
            cost=len(meta['traces']['a']['actions'])-(p+1)+n
            if n>len(best) and all(lower_bound(meta['cells'][s],cells,0,stone,meta['cursors'][s])==cost for s in succ):
                other=walk(prefix,routes['b'],settings['verification_seed'],obs,actions,terminals,off,n//3)
                if len(other)!=n or any(v[1:]!=w[1:] for v,w in zip(steps[:n],other)):
                    continue
                best=steps[:n]
                location=off
    if not best:
        return graph,dict(plant_goal=old_goal,extra_native_actions=0)
    frames=list(graph.pixels)
    local={ob.tobytes():i for i,ob in enumerate(frames)}
    for k,(ob,world,cursor,cells,stone) in enumerate(best):
        idx=local.get(ob.tobytes())
        if idx is None:
            idx=len(frames)
            local[ob.tobytes()]=idx
            frames.append(ob)
            for name,val in (('worlds',world),('cursors',cursor),('cells',cells),('stone',stone)):
                meta[name].append(val)
            local_to_official[idx]=int(ids[location+k+1])
        else:
            assert (meta['worlds'][idx],meta['cursors'][idx],meta['cells'][idx],meta['stone'][idx])==(world,cursor,cells,stone)
        for trace in meta['traces'].values():
            trace['nodes'].append(idx)
            trace['actions'].append(int(actions[location+k]))
    return replace(graph,pixels=np.stack(frames),final_goal=idx),dict(plant_goal=old_goal,
        extra_native_actions=len(best),source_record=location,episode=int(np.sum(terminals[:location]))+1,
        logged_actions=actions[location:location+len(best)].tolist())
