#!/usr/bin/env python
"""Discovery loop: which validation-subset strategies keep GEPA's selection quality
at a fraction of the evaluation cost?

    python experiments/racing_replay/discover.py --trials 300 --out experiments/racing_replay/results.json

Offline replay on the HotpotQA oracle matrix (21 GEPA candidates x 300 val items x
10 recorded rollouts). No LLM calls.

Protocol (per trial):
  * Items are split at random into a SEARCH half S (150) and a HELD-OUT half H (150).
    Strategies only ever see S. Truth for a candidate = its mean success rate on H
    over all 10 rollouts. Regret on H is the "does the chosen prompt generalize" number.
  * Observations are real recorded rollouts (a random rep per cell, distinct reps for
    repeats), shared across strategies within a trial (common random numbers).
  * Two regimes for where item statistics come from:
      online      candidates arrive in random order; the first W are evaluated on all
                  of S once (warm-up, charged). Strategies learn item stats from those
                  noisy rollouts only. Selection pool = all 21.
      calibrated  10 random candidates act as a PRIOR RUN (one rollout per S item, not
                  charged). Pool = the other 11, all evaluated by the strategy.
  * A strategy may never look at oracle p; it sees only drawn rollouts.

Metrics: regret_H (pp), top-1 rate, Kendall tau vs truth, optimism of the chosen
candidate (estimate - S-truth), parent-sampling fidelity (GEPA Pareto-front weights),
and rollouts per evaluated candidate.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
ORACLE = REPO / "data" / "hotpot_qwen3_8b_oracle_r10.jsonl"


def load():
    rows = [json.loads(l) for l in ORACLE.read_text().splitlines()]
    C = 1 + max(int(r["cand"]) for r in rows)
    V = 1 + max(int(r["item"]) for r in rows)
    S = np.zeros((C, V, 10), dtype=np.int8)
    for r in rows:
        S[int(r["cand"]), int(r["item"])] = r["scores"]
    return S


# ----------------------------------------------------------------------------- utils
def kendall(x, y):
    x, y = np.asarray(x), np.asarray(y)
    dx = np.sign(x[:, None] - x[None, :])
    dy = np.sign(y[:, None] - y[None, :])
    iu = np.triu_indices(len(x), 1)
    return float((dx[iu] * dy[iu]).sum() / len(iu[0]))


def item_total_corr(Y):
    """Leave-item-out point-biserial correlation per item on history matrix Y (n x m)."""
    tot = Y.sum(1, keepdims=True)
    rest = (tot - Y) / max(Y.shape[1] - 1, 1)
    yc = Y - Y.mean(0)
    rc = rest - rest.mean(0)
    num = (yc * rc).sum(0)
    den = np.sqrt((yc ** 2).sum(0) * (rc ** 2).sum(0))
    out = np.zeros(Y.shape[1])
    ok = den > 0
    out[ok] = num[ok] / den[ok]
    return out


def kmeans_medoids(X, k, rng, iters=25):
    """Plain k-means on rows of X; return (medoid index per cluster, cluster sizes)."""
    n = len(X)
    k = min(k, n)
    cent = X[rng.choice(n, k, replace=False)].astype(float)
    for _ in range(iters):
        d = ((X[:, None, :] - cent[None]) ** 2).sum(-1)
        lab = d.argmin(1)
        for j in range(k):
            m = lab == j
            if m.any():
                cent[j] = X[m].mean(0)
    d = ((X[:, None, :] - cent[None]) ** 2).sum(-1)
    lab = d.argmin(1)
    med, size = [], []
    for j in range(k):
        m = np.where(lab == j)[0]
        if len(m) == 0:
            continue
        med.append(m[d[m, j].argmin()])
        size.append(len(m))
    return np.array(med), np.array(size, float)


def fit_2pl(Y, iters=400, lr=0.05, l2=0.1):
    """Tiny 2PL IRT fit by gradient ascent. Y: n_cands x m_items in {0,1}."""
    n, m = Y.shape
    th = np.zeros(n)
    a = np.ones(m)
    b = np.zeros(m)
    for _ in range(iters):
        z = a[None] * (th[:, None] - b[None])
        p = 1 / (1 + np.exp(-z))
        r = Y - p
        g_th = (r * a[None]).sum(1) - th
        g_a = (r * (th[:, None] - b[None])).sum(0) - l2 * (a - 1)
        g_b = (-r * a[None]).sum(0) - l2 * b
        th += lr * g_th / m * 10
        a += lr * g_a / n
        b += lr * g_b / n
        a = np.clip(a, 0.05, 4)
        b = np.clip(b, -5, 5)
        th = th - th.mean()
    return th, a, b


THETA_GRID = np.linspace(-4, 4, 161)


def irt_ability(y, a, b):
    z = a[None] * (THETA_GRID[:, None] - b[None])
    p = np.clip(1 / (1 + np.exp(-z)), 1e-6, 1 - 1e-6)
    ll = (y[None] * np.log(p) + (1 - y[None]) * np.log(1 - p)).sum(1) - THETA_GRID ** 2 / 2
    return THETA_GRID[ll.argmax()]


def pareto_weights(M):
    """GEPA parent sampling: candidate weight ∝ #items where it is (tied-)best,
    ignoring items where nobody scores > 0."""
    best = M.max(0)
    win = (M == best[None]) & (best[None] > 0)
    w = win.sum(1).astype(float)
    return w / w.sum() if w.sum() > 0 else np.full(len(M), 1 / len(M))


# ---------------------------------------------------------------------- strategies
# A "subset strategy" returns (items, weights, reps) chosen from S using history only.
def sel_random(ctx, b):
    return ctx["rng"].choice(ctx["m"], b, replace=False), None, 1


def sel_prune_random(ctx, b):
    """Drop items whose history outcomes are identical across all history candidates."""
    inf = ctx["informative"]
    pool = np.where(inf)[0]
    rest = np.where(~inf)[0]
    rng = ctx["rng"]
    if len(pool) >= b:
        return rng.choice(pool, b, replace=False), None, 1
    return np.concatenate([pool, rng.choice(rest, b - len(pool), replace=False)]), None, 1


def sel_prune_all(ctx, b):
    """Evaluate every informative item once (budget is an output, b ignored)."""
    return np.where(ctx["informative"])[0], None, 1


def sel_discrim(ctx, b):
    """Top-b items by history item-total correlation (ties random)."""
    r = ctx["itc"] + 1e-6 * ctx["rng"].random(ctx["m"])
    return np.argsort(-r)[:b], None, 1


def sel_discrim_nonneg(ctx, b):
    """Random among items with positive discrimination (drop flat + anti-correlated)."""
    pos = np.where(ctx["itc"] > 0)[0]
    rng = ctx["rng"]
    if len(pos) >= b:
        return rng.choice(pos, b, replace=False), None, 1
    rest = np.setdiff1d(np.arange(ctx["m"]), pos)
    return np.concatenate([pos, rng.choice(rest, b - len(pos), replace=False)]), None, 1


def sel_stratified(ctx, b):
    """Strata by history mean difficulty; Neyman allocation using between-candidate SD;
    estimator reweights strata to their share of S."""
    hm = ctx["hist_mean"]
    edges = [-0.01, 0.0, 0.25, 0.5, 0.75, 0.999, 1.01]
    lab = np.digitize(hm, edges[1:-1], right=True)
    strata = [np.where(lab == h)[0] for h in range(len(edges) - 1)]
    strata = [s for s in strata if len(s)]
    sd = np.array([ctx["hist_sd"][s].mean() + 0.02 for s in strata])  # floor keeps constants
    N = np.array([len(s) for s in strata], float)
    alloc = N * sd
    alloc = np.maximum(1, np.floor(b * alloc / alloc.sum())).astype(int)
    alloc = np.minimum(alloc, N.astype(int))
    while alloc.sum() < b:  # give leftovers to the largest N*sd per allocated unit
        gain = N * sd / (alloc + 1)
        gain[alloc >= N] = -1
        alloc[gain.argmax()] += 1
    items, w = [], []
    for s, a_h, n_h in zip(strata, alloc, N):
        pick = ctx["rng"].choice(s, a_h, replace=False)
        items.append(pick)
        w.append(np.full(a_h, n_h / a_h))
    return np.concatenate(items), np.concatenate(w), 1


def sel_anchor(ctx, b):
    """Anchor points: cluster items by their history outcome vectors, take medoids,
    weight by cluster size (Vivek et al. 2023 / tinyBenchmarks)."""
    X = ctx["H"].T.astype(float)
    med, size = kmeans_medoids(X, b, ctx["rng"])
    return med, size, 1


def sel_irt(ctx, b):
    """Top-b by 2PL Fisher information averaged over history abilities; score = ability."""
    th, a, bb = ctx["irt"]
    p = 1 / (1 + np.exp(-a[None] * (th[:, None] - bb[None])))
    info = (a[None] ** 2 * p * (1 - p)).mean(0)
    return np.argsort(-(info + 1e-9 * ctx["rng"].random(ctx["m"])))[:b], "irt", 1


def sel_tiers(ctx, b):
    """User's skip / once / repeat idea: skip history-constant items, run 2x the items
    whose history mean is closest to 0.5, once otherwise. Cost matched to b."""
    inf = np.where(ctx["informative"])[0]
    hm = ctx["hist_mean"][inf]
    order = inf[np.argsort(np.abs(hm - 0.5))]  # most uncertain first
    # choose n items, r of them repeated, with n + r = b and r = n // 3
    n = min(len(order), int(round(b * 3 / 4)))
    r = b - n
    items = order[:n]
    reps = np.ones(n, int)
    reps[:r] = 2
    return items, None, reps


STRATEGIES = {
    "random": sel_random,
    "prune+random": sel_prune_random,
    "discriminative": sel_discrim,
    "pos-discrim+random": sel_discrim_nonneg,
    "stratified-neyman": sel_stratified,
    "anchor-points": sel_anchor,
    "irt-fisher": sel_irt,
    "skip/once/repeat": sel_tiers,
}


# --------------------------------------------------------------------------- trial
def run_trial(S_all, seed, regime, budgets, W, race_z):
    rng = np.random.default_rng(seed)
    C, V, R = S_all.shape
    perm = rng.permutation(V)
    Sidx, Hidx = perm[: V // 2], perm[V // 2 :]
    m = len(Sidx)
    P = S_all.mean(2)
    truth_H = P[:, Hidx].mean(1)
    truth_S = P[:, Sidx].mean(1)
    # rollout draws: obs[k][c, j] = k-th distinct rollout of cand c on S item j
    rep_order = np.argsort(rng.random((C, m, R)), axis=2)
    Ssub = S_all[:, Sidx, :]
    obs = [np.take_along_axis(Ssub, rep_order[:, :, k : k + 1], 2)[:, :, 0].astype(float) for k in range(3)]

    order = rng.permutation(C)
    if regime == "online":
        hist_c = order[:W]
        pool = order
        evaluated = order[W:]  # charged at strategy cost; warm-up charged at m
        warm_cost = W * m
    else:
        hist_c = order[:10]
        pool = order[10:]
        evaluated = pool
        warm_cost = 0
    Hm = obs[0][hist_c]  # history matrix (n_hist x m), one noisy rollout each
    ctx = {
        "rng": rng, "m": m, "H": Hm,
        "hist_mean": Hm.mean(0), "hist_sd": Hm.std(0),
        "informative": Hm.std(0) > 0,
        "itc": item_total_corr(Hm),
    }
    ctx["irt"] = fit_2pl(Hm)
    in_hist = set(hist_c.tolist()) if regime == "online" else set()

    best_H = truth_H[pool].max()
    out = {}

    def record(name, est, cost_per_eval, pareto_M=None):
        est = np.asarray(est, float)
        pick = pool[int(np.argmax(est))]
        res = {
            "regret_H": float((best_H - truth_H[pick]) * 100),
            "top1": float(truth_H[pick] == best_H),
            "tau": kendall(est, truth_H[pool]),
            "optimism": None,
            "cost": float(cost_per_eval),
            "total": float(warm_cost + cost_per_eval * len(evaluated)),
        }
        if pareto_M is not None:
            ref = pareto_weights(P[np.ix_(pool, Sidx)])
            res["pareto_tv"] = float(0.5 * np.abs(pareto_weights(pareto_M) - ref).sum())
        out[name] = res
        return pick

    # --- controls
    est = obs[0][pool].mean(1)
    record("full-S once (control)", est, m, obs[0][pool])
    est2 = (obs[0][pool] + obs[1][pool]) / 2
    record("full-S twice", est2.mean(1), 2 * m, est2)
    record("noise-free full-S (ceiling)", truth_S[pool], np.nan)
    # prune + full: evaluate every informative item once
    inf = np.where(ctx["informative"])[0]
    record("prune-only (all informative)", obs[0][np.ix_(pool, inf)].mean(1) if len(inf) else est,
           len(inf), obs[0][np.ix_(pool, inf)])

    # --- fixed-subset strategies at each budget
    for b in budgets:
        for name, fn in STRATEGIES.items():
            items, w, reps = fn(ctx, b)
            if isinstance(reps, int):
                reps = np.full(len(items), reps)
            M = obs[0][np.ix_(pool, items)].copy()
            two = reps >= 2
            if two.any():  # history candidates in online regime only have 1 rollout per item
                M2 = obs[1][np.ix_(pool, items)]
                for k, c in enumerate(pool):
                    if c not in in_hist:
                        M[k, two] = (M[k, two] + M2[k, two]) / 2
            cost = reps.sum()
            if isinstance(w, str):  # irt ability
                th, a, bb = ctx["irt"]
                est = [irt_ability(M[k], a[items], bb[items]) for k in range(len(pool))]
            elif w is None:
                est = M.mean(1)
            else:
                est = (M * w[None]).sum(1) / w.sum()
            record(f"{name}@{b}", est, cost, M)

    # --- racing (sequential, paired against incumbent)
    for variant in ("race-random-order", "race-informative-first"):
        if variant == "race-random-order":
            item_order = rng.permutation(m)
        else:
            inf_ = np.where(ctx["informative"])[0]
            item_order = np.concatenate([rng.permutation(inf_), rng.permutation(np.where(~ctx["informative"])[0])])
        for z in race_z:
            est = {}
            costs = []
            if regime == "online":
                for c in hist_c:
                    est[c] = obs[0][c].mean()
                inc = max(hist_c, key=lambda c: est[c])
                todo = order[W:]
            else:
                inc = pool[0]
                est[inc] = obs[0][inc].mean()
                costs.append(m)
                todo = pool[1:]
            for c in todo:
                y_c = obs[0][c, item_order]
                y_i = obs[0][inc, item_order]
                n_eval = m
                for n in range(20, m + 1, 10):
                    d = y_c[:n] - y_i[:n]
                    se = d.std(ddof=1) / np.sqrt(n) if d.std() > 0 else 1.0 / n
                    if d.mean() + z * se < 0:
                        n_eval = n
                        break
                costs.append(n_eval)
                if n_eval == m:
                    est[c] = y_c.mean()
                    if est[c] > est[inc]:
                        inc = c
                else:
                    est[c] = est[inc] + (y_c[:n_eval] - y_i[:n_eval]).mean()
            vec = [est[c] for c in pool]
            # selection is the incumbent; force it to be argmax for record()
            vec = np.array(vec)
            vec[list(pool).index(inc)] = vec.max() + 1
            record(f"{variant} z={z}", vec, np.mean(costs))
    return out


def summarize(all_out):
    names = list(all_out[0].keys())
    summ = {}
    for n in names:
        rows = [o[n] for o in all_out if n in o]
        s = {}
        for k in rows[0]:
            vals = [r[k] for r in rows if r[k] is not None]
            if not vals:
                continue
            a = np.array(vals, float)
            s[k] = float(np.nanmean(a))
            if k in ("regret_H", "tau"):
                s[k + "_se"] = float(np.nanstd(a) / np.sqrt(len(a)))
        summ[n] = s
    return summ


def paired_vs(all_out, a, b, key="regret_H"):
    d = np.array([o[a][key] - o[b][key] for o in all_out])
    return float(d.mean()), float(d.std() / np.sqrt(len(d)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=300)
    ap.add_argument("--budgets", default="15,30,45,75")
    ap.add_argument("--warmup", type=int, default=4)
    ap.add_argument("--race-z", default="0.5,1.0,2.0")
    ap.add_argument("--out", default=str(Path(__file__).with_name("results.json")))
    args = ap.parse_args()
    S = load()
    budgets = [int(x) for x in args.budgets.split(",")]
    zs = [float(x) for x in args.race_z.split(",")]
    result = {}
    for regime in ("online", "calibrated"):
        t0 = time.time()
        outs = [run_trial(S, 1000 + t, regime, budgets, args.warmup, zs) for t in range(args.trials)]
        summ = summarize(outs)
        ctrl = "full-S once (control)"
        for n in summ:
            if n != ctrl:
                mu, se = paired_vs(outs, n, ctrl)
                summ[n]["d_regret_vs_control"] = mu
                summ[n]["d_regret_vs_control_se"] = se
            if "@" in n and not n.startswith("random@"):
                rnd = "random@" + n.split("@")[1]
                mu, se = paired_vs(outs, n, rnd)
                summ[n]["d_regret_vs_random"] = mu
                summ[n]["d_regret_vs_random_se"] = se
        result[regime] = summ
        print(f"\n=== {regime}  ({args.trials} trials, {time.time()-t0:.0f}s) ===")
        print(f"{'strategy':38s} {'cost/cand':>9s} {'regretH':>8s} {'top1':>5s} {'tau':>5s} {'vsCtrl':>13s} {'vsRandom':>13s} {'paretoTV':>8s}")
        for n, s in summ.items():
            vc = f"{s.get('d_regret_vs_control', 0):+.2f}±{s.get('d_regret_vs_control_se', 0):.2f}" if "d_regret_vs_control" in s else ""
            vr = f"{s['d_regret_vs_random']:+.2f}±{s['d_regret_vs_random_se']:.2f}" if "d_regret_vs_random" in s else ""
            print(f"{n:38s} {s['cost']:9.1f} {s['regret_H']:8.2f} {s['top1']:5.2f} {s['tau']:5.2f} {vc:>13s} {vr:>13s} {s.get('pareto_tv', float('nan')):8.2f}")
    Path(args.out).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
