"""Pair against the archived QRL models and recheck all trained endpoints."""
import csv

from .neural import (ROOT, OUT, REF, UV, SEEDS, CASES, case, QRL, rare_model, shared, iqe,
                     torch, np, digest, read, save)
from .optimum import certificate, utility


OLD6 = ROOT / 'results/qrl_b_six_node_paired_20261206'
OLD256 = ROOT / 'results/suite_calibrated_max_20261120/comparison/runs'


def measure(d, st, ref, v, e):
    a, b = st["probe_edges"]
    v, e = np.array(v, float), np.array(e, float)
    gap = d.costs[b] + v[d.dst[b]] - d.costs[a] - v[d.dst[a]]
    assert abs(v[d.goals[0]]) < 1e-5 and (v[d.src]-v[d.dst]-e).max() < 1e-4
    costs = [float(d.costs[r].sum()) for r in st['branch_edges']]
    assert costs[0] < costs[1] and abs(costs[1]-costs[0]-ref['truth']) < 1e-7
    error = abs(v - ref['qrl']['truth'])
    return dict(gap=gap, right=bool(gap>1e-6), wrong=bool(gap< -1e-6),
                choice_cost=costs[0] if gap>1e-6 else costs[1] if gap< -1e-6 else np.mean(costs),
                short_successor=v[d.dst[a]], long_successor=v[d.dst[b]],
                gap_error=abs(gap-ref['truth']), query_mae=d.mu[0]@error, mean_mae=error.mean(),
                max_error=error.max(), local_ratio=(e/d.costs).max(), mean_edge=e.mean(),
                scale_free_gap=gap/(v[d.dst[a]]+v[d.dst[b]])*2)


def old(name, seed, d, st, ref):
    info = dict(method='qrl', case=name, seed=seed)
    if name == 'long':
        folder = OLD256/f'qrl_s{seed}'
        file = folder/'checkpoint.pt'
        ck = torch.load(file, map_location='cpu', weights_only=False)
        m, s = ck['method'], ck['sampler']
        assert m['seed'] == seed and m['steps'] == 15000 and m['output_scale'] == 1.
        model = QRL({'observation_dim':2}, m['config'], seed)
        info.update(steps=m['steps'], initial=shared.state_hash(model.networks.state_dict()),
                    samples=s['samples'], edge_hash=s['edge_hash'], query_hash=s['query_hash'])
        model.load_state_dict(m)
        e = model.distance(d.observations[d.src],d.observations[d.dst])
        v = model.distance(d.observations,d.observations[d.goals[0]])
        ev = read(folder/'evaluation.json')['diagnostics']['distance']
        np.testing.assert_allclose(v, ev['goal_values'], atol=1e-5)
    else:
        if name.endswith('heavy'):
            file = OLD6/'uv'/f'qrl_{name}'/'trace.npz'
            initial = torch.load(UV/'initial.pt', map_location='cpu', weights_only=True)
            info.update(steps=10000,initial=shared.state_hash(initial))
        else:
            file = OLD6/'rare_edge'/str(seed)/name/'trace.npz'
            model = rare_model(seed)
            assert iqe.digest(model) == read(OLD6/'verification.json')['checks'][f'{seed}/{name}']['initial']
            info.update(steps=12000,initial=shared.state_hash(model.state_dict()))
        with np.load(file) as z:
            arr = z['distances']
            assert len(arr) == (10001 if name.endswith('heavy') else 120)
            field = arr[-1]
        e, v = field[d.src,d.dst], field[:,5]
    info.update(measure(d, st, ref, v, e))
    if seed == SEEDS[name][0]:
        repeat = read(REF/name/'qrl/end.json')
        np.testing.assert_allclose(v, repeat['values'], atol=1e-5)
        assert info['initial'] == repeat['initial']
    info.update(source=str(file.relative_to(ROOT)), sha256=digest(file), optimal_gap=ref['qrl']['margin'])
    return info


def new(name, base, method, d, st, ref, solution):
    folder = OUT/'graphs'/name/method/str(base['seed'])
    r = read(folder/'end.json')
    file = folder/'model.pt'
    assert digest(file) == r['file_sha']
    for k in ('seed','initial','steps','samples','edge_hash','query_hash'):
        if k in base:
            assert r[k] == base[k], (name, method, k)
    with np.load(folder/'trace.npz') as trace:
        if name == 'long':
            data = trace['edge_values']
            assert len(data) == 30
            e, v = data[-1,:d.e], data[:,d.e:]
        else:
            data = trace['fields']
            assert len(data)*100 == r['steps']
            e, v = data[-1,d.src,d.dst], data[:,:,5]
    np.testing.assert_array_equal(v[-1],r['values'])
    np.testing.assert_array_equal(e,r['edges'])
    info = dict(method=method,case=name,seed=r['seed'],steps=r['steps'],source=str(file.relative_to(ROOT)),
                sha256=r['file_sha'],initial=r['initial'])
    info.update(measure(d, st, ref, v[-1], e))
    np.testing.assert_allclose(info['gap'],r['margin'],atol=1e-6)
    a, b = st['probe_edges']
    gaps = d.costs[b] + v[:,d.dst[b]] - d.costs[a] - v[:,d.dst[a]]
    p = int(method[3:])
    u = method[:3]+'8'
    utility_value = d.mu[0] @ utility(v[-1].astype(float), u)
    score = utility_value - (d.p_risk*d.costs) @ (e/d.costs)**p / p
    assert score <= solution['upper'] + 1e-5
    info.update(optimal_gap=solution['margin'], power_objective_shortfall=solution['upper']-score,
                last5_correct=int((gaps[-5:]>1e-6).sum()), final_five_min=gaps[-5:].min(),
                final_five_max=gaps[-5:].max(), first_to_last_mean_field=float(v[-1].mean()-v[0].mean()))
    return info


def main():
    torch.set_num_threads(1)
    refs = read(OUT/'graphs/theory.json')
    rows, summary = [], {}
    for name in CASES:
        d, st, _ = case(name)
        ref = refs[name]
        baselines = [old(name, seed, d, st, ref) for seed in SEEDS[name]]
        rows.extend(baselines)
        summary[name] = {}
        methods = ['qrl','log8','lin8','log32','lin32'] + (['log128'] if name=='long' else [])
        for m in methods:
            if m == 'qrl':
                group = baselines
            else:
                sol = certificate(d,st,m[:3]+'8',int(m[3:]))
                limit = 1 if name=='long' and m in ('lin32','log128') else len(baselines)
                group = [new(name,b,m,d,st,ref,sol) for b in baselines[:limit]]
                rows.extend(group)
            stats = {k:np.mean([r[k] for r in group]) for k in
                     ('gap','choice_cost','gap_error','query_mae','mean_mae','scale_free_gap','max_error')}
            stats.update(n=len(group), right=sum(r['right'] for r in group), wrong=sum(r['wrong'] for r in group),
                         min_gap=min(r['gap'] for r in group),max_gap=max(r['gap'] for r in group),
                         optimal_gap=group[0]['optimal_gap'],true_gap=ref['truth'])
            summary[name][m] = stats
            print(f"{name:8s} {m:6s} {stats['right']}/{stats['n']} "
                  f"{stats['gap']:+.6f} opt {stats['optimal_gap']:+.6f} queryMAE {stats['query_mae']:.5f}")
    save(OUT/'graphs/summary.json',summary)
    save(OUT/'graphs/endpoints.json',rows)
    with (OUT/'graphs/endpoints.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
