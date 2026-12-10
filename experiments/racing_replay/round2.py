#!/usr/bin/env python
"""Round 2 of the discovery loop: combine round-1 winners and probe WHICH items matter.

    python experiments/racing_replay/round2.py --trials 1000

Same oracle replay protocol as discover.py (search half S / held-out half H, real
recorded rollouts, regret measured on H). New arms:

  A. Equal-cost reallocation: spend the control's 150 rollouts/candidate on informative
     items only, repeating them (skip constants, repeat the rest). Does that BEAT control?
  B. Race + confirm: race challengers against the incumbent with one rollout per item;
     a challenger that survives the full race gets a second full pass before it can
     replace the incumbent. Target: match "full-S twice" at below control cost.
  C. Race over informative items only (constants skipped outright).
  D. Warm-up size sensitivity for pruning (W = 2, 4, 8).
  E. Item-category ablation (cross-fitted): categorize items from a disjoint set of
     calibration candidates using all 10 rollouts, then select among the remaining
     candidates using ONLY items of one category. Shows which kinds of items help
     or hurt selection.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from discover import item_total_corr, kendall, load


def draws(S_all, Sidx, rng):
    C, _, R = S_all.shape
    m = len(Sidx)
    order = np.argsort(rng.random((C, m, R)), axis=2)
    Ssub = S_all[:, Sidx, :]
    return np.take_along_axis(Ssub, order, 2).astype(float)  # C x m x R, shuffled reps


def race(obs, cands, init_inc, init_est, item_order, z, confirm, informative_only_items=None):
    """Sequential paired race. obs: C x m x R. Returns (incumbent, total cost, n evaluated)."""
    items = item_order if informative_only_items is None else informative_only_items
    inc, est_inc, inc_reps = init_inc, init_est, 1
    cost = 0
    m_eff = len(items)
    for c in cands:
        y_c = obs[c, items, 0]
        y_i = obs[inc, items, 0]
        n_eval = m_eff
        for n in range(20, m_eff + 1, 10):
            d = y_c[:n] - y_i[:n]
            sd = d.std(ddof=1)
            se = sd / np.sqrt(n) if sd > 0 else 1.0 / n
            if d.mean() + z * se < 0:
                n_eval = n
                break
        cost += n_eval
        if n_eval < m_eff:
            continue
        est_c = y_c.mean()
        if est_c <= est_inc:
            continue
        if confirm:
            # second pass on the challenger, and on the incumbent if it only has one
            cost += m_eff
            est_c = obs[c, items, :2].mean()
            if inc_reps < 2:
                cost += m_eff
                est_inc = obs[inc, items, :2].mean()
                inc_reps = 2
            if est_c > est_inc:
                inc, est_inc, inc_reps = c, est_c, 2
        else:
            inc, est_inc = c, est_c
    return inc, cost


def trial(S_all, seed, regime, W=4, zs=(0.5, 1.0, 2.0)):
    rng = np.random.default_rng(seed)
    C, V, R = S_all.shape
    perm = rng.permutation(V)
    Sidx, Hidx = perm[: V // 2], perm[V // 2 :]
    m = len(Sidx)
    P = S_all.mean(2)
    tH = P[:, Hidx].mean(1)
    obs = draws(S_all, Sidx, rng)
    order = rng.permutation(C)
    out = {}

    if regime == "online":
        pool = order
        best = tH[pool].max()

        def rec(name, pick, cost_per):
            out[name] = {"regret_H": float((best - tH[pick]) * 100), "top1": float(tH[pick] == best),
                         "cost": float(cost_per)}

        n_new = C - W
        hist = order[:W]
        Hm = obs[hist, :, 0]
        inf = np.where(Hm.std(0) > 0)[0]
        # controls
        e1 = obs[pool, :, 0].mean(1)
        rec("control: full-S once", pool[e1.argmax()], m)
        e2 = obs[pool, :, :2].mean((1, 2))
        rec("full-S twice", pool[e2.argmax()], 2 * m)

        # A. equal-cost reallocation onto informative items
        for target in (75, 150):
            k = max(1, min(R, target // max(len(inf), 1)))
            est = np.array([obs[c, inf, :k].mean() if c not in hist else obs[c, inf, 0].mean() for c in pool])
            rec(f"A prune+repeat x{k} (~{target}/cand)", pool[est.argmax()], len(inf) * k)
            # warm-up candidates also get re-measured to k reps on informative items (charged)
            est = np.array([obs[c, inf, :k].mean() for c in pool])
            extra = W * len(inf) * (k - 1) / n_new
            rec(f"A prune+repeat x{k} incl. warm-up re-measure (~{target}/cand)", pool[est.argmax()],
                len(inf) * k + extra)

        # B/C. racing variants
        init = hist[obs[hist, :, 0].mean(1).argmax()]
        for z in zs:
            ro = rng.permutation(m)
            inc, cost = race(obs, order[W:], init, obs[init, :, 0].mean(), ro, z, confirm=False)
            rec(f"race z={z}", inc, cost / n_new)
            inc, cost = race(obs, order[W:], init, obs[init, :, 0].mean(), ro, z, confirm=True)
            rec(f"B race+confirm z={z}", inc, cost / n_new)
            if len(inf) >= 20:
                inf_o = rng.permutation(inf)
                inc, cost = race(obs, order[W:], init, obs[init, inf, 0].mean(), None, z, confirm=False,
                                 informative_only_items=inf_o)
                rec(f"C race informative-only z={z}", inc, cost / n_new)
                inc, cost = race(obs, order[W:], init, obs[init, inf, 0].mean(), None, z, confirm=True,
                                 informative_only_items=inf_o)
                rec(f"C race informative-only+confirm z={z}", inc, cost / n_new)

        # D. warm-up size sensitivity for prune-only
        for w in (2, 4, 8):
            hist_w = order[:w]
            inf_w = np.where(obs[hist_w, :, 0].std(0) > 0)[0]
            est = obs[pool][:, inf_w, 0].mean(1)
            truly_const = (P[:, Sidx].std(0) == 0)
            dropped_signal = float((~truly_const[np.setdiff1d(np.arange(m), inf_w)]).mean())
            rec(f"D prune-only W={w}", pool[est.argmax()], len(inf_w) * (C - w) / n_new)
            out[f"D prune-only W={w}"]["dropped_items_with_signal"] = dropped_signal
        return out

    # ---------------- E. cross-fitted item-category ablation (calibrated regime)
    calib, pool = order[:10], order[10:]
    best = tH[pool].max()
    Pc = obs[calib].mean(2)  # calibration candidates, all 10 rollouts per S item
    mean = Pc.mean(0)
    disc = item_total_corr(Pc)
    noise = (Pc * (1 - Pc)).mean(0)  # within-candidate rollout noise
    cats = {
        "always-fail": mean == 0,
        "always-pass": mean == 1,
        "near-floor/ceiling (0<p<.1 or .9<p<1)": ((mean > 0) & (mean < 0.1)) | ((mean > 0.9) & (mean < 1)),
        "noisy, flat (disc<0.1, mid p)": (disc < 0.1) & (mean >= 0.1) & (mean <= 0.9),
        "anti-discriminative (disc<-0.2)": disc < -0.2,
        "discriminative (disc>0.3)": disc > 0.3,
        "discriminative & low-noise": (disc > 0.3) & (noise < np.median(noise[(mean > 0) & (mean < 1)]) if ((mean > 0) & (mean < 1)).any() else False),
    }
    for name, mask in cats.items():
        idx = np.where(mask)[0]
        out_name = f"E only {name}"
        if len(idx) < 5:
            continue
        pick_items = rng.choice(idx, min(20, len(idx)), replace=False)
        est = obs[pool][:, pick_items, 0].mean(1) + 1e-9 * rng.random(len(pool))
        pick = pool[est.argmax()]
        out[out_name] = {"regret_H": float((best - tH[pick]) * 100), "top1": float(tH[pick] == best),
                         "cost": 20.0, "n_items_in_category": float(len(idx)),
                         "tau": kendall(est, tH[pool])}
    idx = rng.choice(m, 20, replace=False)
    est = obs[pool][:, idx, 0].mean(1) + 1e-9 * rng.random(len(pool))
    out["E random 20 (reference)"] = {"regret_H": float((best - tH[pool[est.argmax()]]) * 100),
                                      "top1": float(tH[pool[est.argmax()]] == best), "cost": 20.0,
                                      "n_items_in_category": float(m), "tau": kendall(est, tH[pool])}
    # well-calibrated selection at budget: top discriminative-by-calibration items
    for b in (15, 30, 45):
        top = np.argsort(-(disc + 1e-9 * rng.random(m)))[:b]
        est = obs[pool][:, top, 0].mean(1)
        out[f"E oracle-calibrated discriminative@{b}"] = {
            "regret_H": float((best - tH[pool[est.argmax()]]) * 100),
            "top1": float(tH[pool[est.argmax()]] == best), "cost": float(b),
            "tau": kendall(est, tH[pool])}
    est = obs[pool][:, :, 0].mean(1)
    out["E control full-S once"] = {"regret_H": float((best - tH[pool[est.argmax()]]) * 100),
                                    "top1": float(tH[pool[est.argmax()]] == best), "cost": 150.0,
                                    "tau": kendall(est, tH[pool])}
    return out


def summarize(outs, ref):
    names = list(dict.fromkeys(n for o in outs for n in o))
    res = {}
    for n in names:
        rows = [o for o in outs if n in o and ref in o]
        s = {k: float(np.mean([o[n][k] for o in rows])) for k in rows[0][n]}
        d = np.array([o[n]["regret_H"] - o[ref]["regret_H"] for o in rows])
        s["d_regret_vs_control"] = float(d.mean())
        s["d_regret_vs_control_se"] = float(d.std() / np.sqrt(len(d)))
        s["n"] = len(rows)
        res[n] = s
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=1000)
    ap.add_argument("--out", default=str(Path(__file__).with_name("round2.json")))
    a = ap.parse_args()
    S = load()
    result = {}
    for regime, ref in (("online", "control: full-S once"), ("calibrated", "E control full-S once")):
        t0 = time.time()
        outs = [trial(S, 5000 + t, regime) for t in range(a.trials)]
        summ = summarize(outs, ref)
        result[regime] = summ
        print(f"\n=== {regime} ({a.trials} trials, {time.time()-t0:.0f}s) ===")
        print(f"{'arm':58s} {'cost/cand':>9s} {'regretH':>8s} {'top1':>5s} {'vs control':>12s}  extra")
        for n, s in summ.items():
            extra = {k: round(v, 3) for k, v in s.items() if k in ("tau", "n_items_in_category", "dropped_items_with_signal")}
            print(f"{n:58s} {s['cost']:9.1f} {s['regret_H']:8.2f} {s['top1']:5.2f} "
                  f"{s['d_regret_vs_control']:+6.2f}±{s['d_regret_vs_control_se']:.2f}  {extra if extra else ''}")
    Path(a.out).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
