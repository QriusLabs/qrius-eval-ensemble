"""Reproduce the headline result: 24 policies x 200 tasks, clean and knocked, in MuJoCo and inside five world models.

    python reproduce.py --workers 6

Writes out/results.json and compares it with expected/results.json. CPU only."""
import argparse, json, os
from multiprocessing import get_context
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); W = os.path.join(HERE, "weights")
SEED0, TASKS, RNG_TAG = 10_000_000, 200, 42
POL = [(f"bc_n{n}_s{s}", f"bc_n{n}_s{s}.pt", None, 0.0) for n in (125, 250, 500, 1000, 2000) for s in (1, 2, 3)]
POL += [(f"bc_base + noise {x}", "bc_base.pt", None, x) for x in (0.05, 0.1, 0.2, 0.3)]
POL += [("pusher", None, {}, 0.0), ("pusher, other settings", None, dict(behind=0.045, gain=6, lat_gain=1.0, z_high=0.06), 0.0),
        ("pusher + noise 0.1", None, {}, 0.1), ("pusher + noise 0.2", None, {}, 0.2), ("bc_pusher", "bc_pusher.pt", None, 0.0)]
JOBS = [(i, c, s) for i, p in enumerate(POL) for c in (0, 1) for s in ((1, 2, 3) if p[3] else (0,))]


def run(job):
    import torch
    from qrius_eval import BCPolicy, EnsembleJudge
    from qrius_eval.fetchpush import KNOCK_M, KNOCK_STEP, knock_dir, make_env, move_block
    from qrius_eval.pusher import ScriptedPusher
    torch.set_num_threads(1)
    idx, cond, ns = job; _, wf, push, sigma = POL[idx]
    base = BCPolicy.load(os.path.join(W, wf)) if wf else ScriptedPusher(**push)
    noise = [np.random.default_rng([RNG_TAG, idx, ns, j, cond]).normal(0, sigma, (50, 4)) if sigma else np.zeros((50, 4))
             for j in range(TASKS)]

    def act(o, g, j, t):
        return np.clip(np.asarray(base(o, g), np.float64) + noise[j][t], -1, 1)

    env, real, obs0, goal = make_env(), [], [], []
    knock = np.stack([KNOCK_M * knock_dir(j, SEED0) for j in range(TASKS)])
    for j in range(TASKS):
        o, _ = env.reset(seed=SEED0 + j); obs0.append(o["observation"].copy()); goal.append(o["desired_goal"].copy())
        for t in range(50):
            if cond and t == KNOCK_STEP:
                move_block(env, knock[j]); o = env.unwrapped._get_obs()
            o, _, _, _, info = env.step(act(o["observation"], o["desired_goal"][:2], j, t))
        real.append(bool(info["is_success"]))
    batch = lambda x, g, t: np.stack([act(x[j], g[j], j, t) for j in range(TASKS)])
    _, _, d = EnsembleJudge.load(W)(batch, np.stack(obs0), np.stack(goal), knock=knock if cond else None)
    return job, real, d.tolist()


def summarise(res):
    from scipy.stats import spearmanr
    from qrius_eval.judge import vote
    real = np.concatenate([np.array(r) for _, r, _ in res]); d = np.concatenate([np.array(x) for _, _, x in res], 1)
    pol = np.concatenate([np.full(len(r), j[0]) for j, r, _ in res]); verdict, conf = vote(d)
    order = np.argsort(-conf, kind="stable"); n = int(np.ceil(0.7 * len(real) - 1e-9)); called = order[:n]
    ok = verdict == real; single = []
    for m in d:
        k = np.argsort(-np.abs(np.log(np.maximum(m, 1e-3) / 0.05)), kind="stable")[:n]; single.append(np.mean((m[k] < 0.05) == real[k]))
    r = np.array([real[pol == i].mean() for i in range(24)]); share = np.array([(d[:, pol == i] < 0.05).mean() for i in range(24)])
    is_called = np.zeros(len(real), bool); is_called[called] = True
    sp = np.where(is_called, verdict, (d < 0.05).mean(0)); est = np.array([sp[pol == i].mean() for i in range(24)])
    hyb = np.where(is_called, verdict, real); h = np.array([hyb[pol == i].mean() for i in range(24)])
    return {"trials": len(real), "judged": n, "accuracy_judged_70pct": 100 * ok[called].mean(), "accuracy_all_trials": 100 * ok.mean(),
            "accuracy_single_model_70pct": 100 * float(np.mean(single)), "rank_correlation": float(spearmanr(r, est).statistic),
            "median_rate_error_points": 100 * float(np.median(abs(est - r))), "mean_rate_error_points": 100 * float(np.mean(abs(est - r))),
            "mean_rate_error_with_declined_trials_run": 100 * float(np.mean(abs(h - r))), "confidence_threshold_70pct": float(conf[order[n - 1]]),
            "policies": [{"policy": POL[i][0], "true_success": 100 * r[i], "predicted_success": 100 * est[i]} for i in range(24)]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=6); ap.add_argument("--out", default=os.path.join(HERE, "out"))
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); res = []
    with get_context("spawn").Pool(a.workers) as p:
        for k, x in enumerate(p.imap_unordered(run, JOBS), 1):
            res.append(x); print(f"{k}/{len(JOBS)} {POL[x[0][0]][0]} {'knocked' if x[0][1] else 'clean'}", flush=True)
    res.sort(key=lambda x: x[0]); s = summarise(res)
    json.dump(s, open(os.path.join(a.out, "results.json"), "w"), indent=1); json.dump(res, open(os.path.join(a.out, "trials.json"), "w"))
    print(json.dumps({k: v for k, v in s.items() if k != "policies"}, indent=1)); f = os.path.join(HERE, "expected", "results.json")
    if os.path.exists(f):
        e = json.load(open(f)); print("published accuracy on judged trials:", round(e["accuracy_judged_70pct"], 2))
