"""Five-case, single-seed paired experiment with step-indexed Adam checkpoints."""
from hashlib import sha256
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import fcntl
from importlib.metadata import version
import json
import platform
from time import perf_counter

from flax import serialization
import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import brentq

from fixture import Graph, digest, edge_weights, replay, verify_fixture
from play import play_fixture, read_log, verify_prefix_counts
from training import budget_multiplier, critic_objective, endpoint, initialize, probabilities, schedule, tree_digest, update


METHODS = ("squared", "max", "A", "B", "budget")


def read(path):
    return json.loads(path.read_text())


def atomic_bytes(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def save_json(path, value):
    atomic_bytes(path, (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n").encode())


def save_arrays(path, **arrays):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    tmp.replace(path)


def groups(case, spec):
    if case == "play":
        return [(m, "natural") for m in METHODS]
    return [(m, w) for m in METHODS for w in (("a","b") if m in ("squared","budget") else (spec["single_mirror"],))]


def inputs(out, spec, cfg, given, verify=False):
    actions, ends, source = read_log(spec["play"], out, given)
    cases = {}
    for case in [*spec["layouts"], "play"]:
        path = out / case
        path.mkdir(exist_ok=True)
        if case == "play":
            graph, truth, weights = play_fixture(cfg, actions, ends, spec["play"])
            truth["source"] = source
        else:
            lay = spec["layouts"][case]
            local = {**cfg, **lay, "goal_suffix_strokes": dict(short=0, middle=3, long=len(lay["suffix"]))}
            graph, meta = replay(local, cfg["replay_seed"])
            truth = verify_fixture(graph, meta, local)
            weights = {w: edge_weights(graph, cfg, w) for w in ("a","b")}
            truth["merge_after_native_steps"] = 3*(2+len(lay.get("between", [])))
            if lay.get("redraw_switch_column"):
                path_nodes = truth["traces"]["switch_column"]["nodes"][3:]
                truth["alternate_redraw_continuation"] = dict(nodes=path_nodes, steps=len(path_nodes)-1,
                                                              revisits_fork=truth["start"] in path_nodes)
        queries, actor_goals = schedule(graph, cfg, spec["readout_steps"][-1])
        arrays = dict(pixels=graph.pixels, edges=graph.edges, groups=graph.groups, reach=graph.reach,
                      final_goal=graph.final_goal, queries=queries, actor_goals=actor_goals,
                      **{"weight_"+k:v for k,v in weights.items()})
        truth = json.loads(json.dumps(truth))
        if verify:
            if read(path/"replay.json") != truth:
                raise ValueError(f"Simulator oracle differs for {case}")
            if case == "play":
                verify_prefix_counts(actions, ends, graph, truth, weights["natural"])
            with np.load(path/"inputs.npz") as f:
                for k,v in arrays.items():
                    np.testing.assert_array_equal(f[k], v)
        else:
            save_json(path/"replay.json", truth)
            save_arrays(path/"inputs.npz", **arrays)
        cases[case] = dict(graph_sha256=truth["graph_sha256"], tape_sha256=digest(queries, actor_goals),
                           weight_sha256={k:digest(v) for k,v in weights.items()},
                           states=len(graph.pixels), edges=len(graph.edges), long_pairs=len(truth["long_pairs"]),
                           arms=groups(case,spec))
    return cases


def read_inputs(path):
    with np.load(path/"inputs.npz") as f:
        g = Graph(f["pixels"],f["edges"],f["groups"],f["reach"],int(f["final_goal"]))
        weights = {k[7:]: f[k] for k in f if k.startswith("weight_")}
        return g, weights, f["queries"], f["actor_goals"], read(path/"replay.json")


def encode(agent, cursor, identity):
    return serialization.msgpack_serialize(dict(cursor=cursor, identity=identity,
                                                state=serialization.to_state_dict(jax.device_get(agent))))


def decode(blob, template, cursor, identity):
    saved = serialization.msgpack_restore(blob)
    if saved["cursor"] != cursor or saved["identity"] != identity:
        raise ValueError("Checkpoint cursor, optimizer setup or input fingerprint differs")
    agent = jax.device_put(serialization.from_state_dict(template, saved["state"]))
    if int(agent.network.opt_state[0].count) != cursor or int(agent.network.step) != cursor+1:
        raise ValueError("Adam count disagrees with the next query index")
    return agent


def chunk(agent, pixels, edges, p, ap, method, queries, goals):
    # Use the same one-update executable as round 1. Keep only scalar losses in flight.
    losses=[]
    for q,g in zip(queries,goals):
        agent,loss=update(agent,pixels,edges,p,ap,method,q,g)
        losses.append(loss)
    return agent,np.asarray(jax.device_get(losses))


def independent_scale(d, p, budget):
    d,p = np.asarray(d,np.float64), np.asarray(p,np.float64)
    i = np.argmax(d)
    return brentq(lambda s:p @ np.maximum(s*d-1,0)**2-budget, 0., (2+np.sqrt(budget/p[i]))/d[i])


def gradient_check(budget):
    d = np.array([0.45,1.8,2.4,1.2], np.float32)
    p = np.array([0.37,0.23,0.11,0.29], np.float32)
    q = 2.9
    objective = lambda v: critic_objective(4, q, v, p, 1., budget, 1.)[0]
    grad = np.asarray(jax.grad(objective)(d))
    dirs = np.eye(len(d))*1e-4
    ref = np.array([-q*(independent_scale(d+h,p,budget)-independent_scale(d-h,p,budget))/2e-4 for h in dirs])
    np.testing.assert_allclose(grad,ref,rtol=3e-5,atol=2e-6)
    s = float(budget_multiplier(d,p,budget))
    risk = float(p @ np.maximum(s*d-1,0)**2)
    np.testing.assert_allclose(risk,budget,atol=2e-7)
    def delivered_risk(v):
        return jnp.dot(p, jax.nn.relu(budget_multiplier(v,p,budget)*v-1)**2)
    residual = float(np.max(np.abs(jax.grad(delivered_risk)(d))))
    assert residual < 2e-6 and np.linalg.norm(grad) > 0
    return dict(multiplier=s, delivered_risk=risk, grad_push_loss=grad.tolist(),
                independent_central_difference=ref.tolist(), max_abs_gradient_error=float(np.max(abs(grad-ref))),
                max_abs_delivered_risk_gradient=residual)


def smoke(out, manifest):
    cfg = manifest["settings"]
    checks = gradient_check(cfg["squared_budget"])
    g, weights, q, ag, truth = read_inputs(out/"shifted")
    p, ap = probabilities(g, weights["a"])
    template = initialize(g,truth["action_count"],cfg)
    agent = template
    risks = []
    t = perf_counter()
    for i in range(10):
        agent, loss = update(agent,g.pixels,g.edges,p,ap,4,q[i],ag[i])
        raw, delivered, denom, _, _ = endpoint(agent,g.pixels,g.edges,p,4,truth["start"],np.array([g.final_goal]))
        d = np.asarray(delivered)[g.edges[:,0],g.edges[:,2]]
        risk = float(np.dot(p,np.maximum(d-1,0)**2))
        np.testing.assert_allclose(risk, cfg["squared_budget"], atol=5e-7)
        direct = independent_scale(np.asarray(raw)[g.edges[:,0],g.edges[:,2]],p,cfg["squared_budget"])
        np.testing.assert_allclose(1/float(denom),direct,rtol=2e-6)
        risks.append(risk)
        if i == 1:
            after_warm = perf_counter()
    duration = perf_counter()-after_warm
    restored = decode(encode(agent,10,"smoke"),template,10,"smoke")
    a,loss1 = chunk(agent,g.pixels,g.edges,p,ap,4,q[10:14],ag[10:14])
    b,loss2 = chunk(restored,g.pixels,g.edges,p,ap,4,q[10:14],ag[10:14])
    np.testing.assert_array_equal(loss1,loss2)
    if tree_digest(a.network.params) != tree_digest(b.network.params) or tree_digest(a.network.opt_state) != tree_digest(b.network.opt_state):
        raise ValueError("Restored Adam trajectory diverged from uninterrupted continuation")
    save_json(out/"smoke.json",dict(gradient=checks, pixel_risks=risks, total_seconds=perf_counter()-t,
              timed_update_with_readout_seconds=duration/8, resume_cursor=10, matched_through_step=14))
    print(f"Smoke passed, delivered risks {min(risks):.8f}–{max(risks):.8f}.",flush=True)


def risk_stats(raw, delivered, edges, p, denom, lam):
    s,_,t = edges.T
    rd,dd = raw[s,t].astype(np.float64),delivered[s,t].astype(np.float64)
    return dict(raw_risk=float(p@np.maximum(rd-1,0)**2), delivered_risk=float(p@np.maximum(dd-1,0)**2),
                delivery_multiplier=1/float(denom), raw_edge_mean=float(rd.mean()),
                delivered_edge_mean=float(dd.mean()), delivered_weighted_edge_mean=float(p@dd),
                lambda_parameter=float(lam))


def train_arm(case_dir, case, method, freq, manifest, data, template, target):
    spec, cfg = manifest["design"], manifest["settings"]
    graph, weights, queries, goals, truth = data
    frames, edges = graph.pixels, graph.edges
    idx = METHODS.index(method)
    p, ap = probabilities(graph,weights[freq])
    path = case_dir/"runs"/f"{method}_{freq}"
    path.mkdir(parents=True,exist_ok=True)
    marks = spec["readout_steps"]
    identity = digest(np.frombuffer(json.dumps([manifest["run_sha256"],case,method,freq],separators=(",",":")).encode(),np.uint8))
    ckpt = lambda k:path/f"step_{k:04d}.msgpack"
    if ckpt(target).is_file() and (path/f"step_{target:04d}.npz").is_file():
        return
    start = max([k for k in marks if k < target and ckpt(k).exists()],default=0)
    if target == marks[-1] and start < marks[1]:
        raise ValueError(f"Missing 2048 checkpoint for continuation of {case}/{method}/{freq}")
    if start:
        blob = ckpt(start).read_bytes()
        agent = decode(blob,template,start,identity)
        if target == marks[-1]:
            save_json(path/"continuation.json",dict(from_cursor=start,checkpoint_sha256=sha256(blob).hexdigest(),
                      restored_params_sha256=tree_digest(agent.network.params),restored_adam_sha256=tree_digest(agent.network.opt_state),
                      first_batch_index=start, tape_sha256=manifest["cases"][case]["tape_sha256"]))
    else:
        agent = template
    history = read(path/"curve.json") if (path/"curve.json").exists() else {}
    history = {k:v for k,v in history.items() if int(k)<=start}
    probe_goals = np.array([g["node"] for g in truth["goals"].values()],np.int32)
    frm, edg, pp, aa = jax.device_put((frames,edges,p,ap))
    now = start
    ticks = sorted({start,*range(spec["curve_interval"],target+1,spec["curve_interval"]),*marks,target})
    began = perf_counter()
    for k in (n for n in ticks if start<=n<=target):
        while now < k:
            end = min(k,now+64)
            agent, values = chunk(agent,frm,edg,pp,aa,idx,queries[now:end],goals[now:end])
            if not np.isfinite(np.asarray(values)).all():
                raise FloatingPointError(f"Nonfinite loss in {case}/{method}/{freq} at {now}:{end}")
            now = end
        raw, delivered, denom, lam, probs = jax.device_get(endpoint(agent,frm,edg,pp,idx,truth["start"],probe_goals))
        stats = risk_stats(raw,delivered,edges,p,denom,lam)
        if method == "budget" and abs(stats["delivered_risk"] - cfg["squared_budget"]) > 1e-6:
            raise ValueError(f"Delivered risk missed the exact budget at {k}")
        history[str(k)] = stats
        save_json(path/"curve.json",history)
        if k in marks and k != start:
            if int(agent.network.opt_state[0].count) != k:
                raise ValueError("Incorrect Adam update count")
            fields = dict(cursor=k,identity=identity,params_sha256=tree_digest(agent.network.params),
                          adam_sha256=tree_digest(agent.network.opt_state), init_sha256=manifest["init_sha256"])
            save_arrays(path/f"step_{k:04d}.npz",raw=raw,delivered=delivered,denominator=denom,
                        lam=lam,actor_probs=probs,metadata=json.dumps(fields))
            atomic_bytes(ckpt(k),encode(agent,k,identity))
            print(f"{case}/{method}_{freq}  {k} updates  {perf_counter()-began:.1f}s since cursor {start}",flush=True)


@lru_cache(maxsize=5)
def training_case(out, case, fingerprint):
    manifest=read(out/"round2_manifest.json")
    if manifest["run_sha256"]!=fingerprint:
        raise ValueError("Manifest changed during training")
    data=read_inputs(out/case)
    template=initialize(data[0],data[-1]["action_count"],manifest["settings"])
    if tree_digest(template.network.params)!=manifest["init_sha256"] or tree_digest(template.network.opt_state)!=manifest["initial_adam_sha256"]:
        raise ValueError("Shared initialization changed")
    case_info=manifest["cases"][case]
    if (digest(data[2],data[3])!=case_info["tape_sha256"] or
            digest(data[0].pixels,data[0].edges,data[0].groups,data[0].reach)!=case_info["graph_sha256"] or
            {k:digest(v) for k,v in data[1].items()}!=case_info["weight_sha256"]):
        raise ValueError(f"Frozen training inputs changed on {case}")
    return manifest,data,template


def train_job(job):
    out,case,method,freq,target,fingerprint=job
    manifest,data,template=training_case(out,case,fingerprint)
    path=out/case/"runs"/f"{method}_{freq}"
    path.mkdir(parents=True,exist_ok=True)
    with (path/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        train_arm(out/case,case,method,freq,manifest,data,template,target)


def resolve_design(path):
    spec = read(path)
    if "design" in spec:
        return spec["design"],spec["settings"]
    base = read(path.parent/spec["base_config"])
    keys = ("env_id","network_seed","schedule_seed","replay_seed","verification_seed","encoder","hidden_dims","latent_dim",
            "learning_rate","squared_budget","max_lambda","awr_alpha","query_batch_uniform","query_batch_final_goal",
            "long_min_native_steps","tie_tolerance_steps","route_weights")
    cfg = {k:base[k] for k in keys}
    cfg["network_seed"] = spec["network_seed"]
    return spec,cfg


def run_round2(args, commit):
    out = args.out
    out.mkdir(parents=True,exist_ok=True)
    dest = out/"round2_manifest.json"
    if args.command == "verify":
        from round2_report import verify
        verify(out)
        return
    if args.command == "report":
        from round2_report import summarize
        summarize(out)
        return
    if args.steps is not None:
        raise ValueError("Round 2 uses the readout_steps in the configuration")
    spec,cfg = resolve_design(args.config)
    if dest.exists():
        manifest = read(dest)
        if manifest["design"] != spec or manifest["settings"] != cfg or manifest["ogbench_commit"] != commit:
            raise ValueError("Result directory belongs to another frozen run")
    else:
        cases = inputs(out,spec,cfg,args.play_data)
        first,_,_,_,truth = read_inputs(out/next(iter(cases)))
        template = initialize(first,truth["action_count"],cfg)
        manifest = dict(design=spec,settings=cfg,cases=cases,init_sha256=tree_digest(template.network.params),
                        initial_adam_sha256=tree_digest(template.network.opt_state),ogbench_commit=commit,
                        python=platform.python_version(),device=str(jax.devices()[0]),
                        packages={k:version(k) for k in ("numpy","jax","jaxlib","flax","optax","gymnasium","distrax")})
        manifest["run_sha256"] = sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
        save_json(dest,manifest)
    if args.command == "smoke" or not (out/"smoke.json").is_file():
        smoke(out,manifest)
    if args.command == "smoke":
        return
    if args.workers<1:
        raise ValueError("Set --workers to a positive count")
    selected=args.case or list(manifest["cases"])
    if not set(selected)<=manifest["cases"].keys():
        raise ValueError(f"Unknown case. Choose from {list(manifest['cases'])}")
    pool=ProcessPoolExecutor(max_workers=args.workers) if args.workers>1 else None
    try:
        for phase in (("initial","continuation") if args.phase=="all" else (args.phase,)):
            target=spec["readout_steps"][1 if phase=="initial" else 2]
            jobs=[(out,case,m,w,target,manifest["run_sha256"])
                  for case in selected for m,w in groups(case,spec) if phase=="initial" or m in spec["continuation"]]
            if pool:
                list(pool.map(train_job,jobs))
            else:
                for job in jobs:
                    train_job(job)
            if not args.case:
                from round2_report import summarize
                summarize(out)
    finally:
        if pool:
            pool.shutdown()
