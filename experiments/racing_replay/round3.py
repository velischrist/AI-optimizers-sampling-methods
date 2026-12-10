#!/usr/bin/env python
"""Round 3 of the discovery loop: refine the two leads from round 2.

    python experiments/racing_replay/round3.py --trials 3000

  F. Close-call confirmation (the "50/50 tasks get repeated" idea at candidate level):
     race with one rollout per item; if a challenger finishes the race and its score is
     within delta of the incumbent, run a second pass on both before deciding. Clear
     wins and clear losses are not repeated.
  G. Calibrated racing order: with a prior run's item statistics, race on the most
     discriminative items first (constants last) instead of a random order.
  H. Full evaluation minus harmful items: drop items that a prior run marks as constant
     and/or anti-discriminative, evaluate everything else once.
Calibration quality is either realistic (one rollout per item from 10 prior candidates)
or rich (all 10 rollouts).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from discover import item_total_corr, load
from round2 import draws, summarize


def race(obs, cands, inc, items, z, delta=None, always_confirm=False):
    """Paired race vs incumbent over `items` in order. delta: close-call threshold for a
    second pass (None = never). Returns (incumbent, total cost)."""
    m = len(items)
    reps = {inc: 1}
    est = {inc: obs[inc, items, 0].mean()}
    cost = 0
    for c in cands:
        y_c, y_i = obs[c, items, 0], obs[inc, items, 0]
        n_eval = m
        for n in range(20, m + 1, 10):
            d = y_c[:n] - y_i[:n]
            sd = d.std(ddof=1)
            se = sd / np.sqrt(n) if sd > 0 else 1.0 / n
            if d.mean() + z * se < 0:
                n_eval = n
                break
        cost += n_eval
        if n_eval < m:
            continue
        e_c = y_c.mean()
        close = delta is not None and abs(e_c - est[inc]) <= delta
        if always_confirm and e_c > est[inc]:
            close = True
        if close:
            cost += m
            e_c = obs[c, items, :2].mean()
            if reps[inc] < 2:
                cost += m
                est[inc] = obs[inc, items, :2].mean()
                reps[inc] = 2
            reps[c] = 2
        else:
            reps[c] = 1
        if e_c > est[inc]:
            inc = c
            est[inc] = e_c
    return inc, cost


def trial(S_all, seed, W=4):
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

    # ----- online regime (F)
    pool = order
    best = tH[pool].max()
    n_new = C - W
    hist = order[:W]
    init = hist[obs[hist, :, 0].mean(1).argmax()]

    def rec(key, name, pick, cost, best_):
        out.setdefault(key, {})[name] = {"regret_H": float((best_ - tH[pick]) * 100),
                                         "top1": float(tH[pick] == best_), "cost": float(cost)}

    e1 = obs[pool, :, 0].mean(1)
    rec("online", "control: full-S once", pool[e1.argmax()], m, best)
    e2 = obs[pool, :, :2].mean((1, 2))
    rec("online", "full-S twice", pool[e2.argmax()], 2 * m, best)
    ro = rng.permutation(m)
    for z in (1.0, 2.0):
        inc, cost = race(obs, order[W:], init, ro, z)
        rec("online", f"race z={z}", inc, cost / n_new, best)
        inc, cost = race(obs, order[W:], init, ro, z, always_confirm=True)
        rec("online", f"race+confirm-every-win z={z}", inc, cost / n_new, best)
        for delta in (0.02, 0.04, 0.06):
            inc, cost = race(obs, order[W:], init, ro, z, delta=delta)
            rec("online", f"F race+close-call confirm z={z} delta={delta}", inc, cost / n_new, best)

    # ----- calibrated regime (G, H)
    calib, pool = order[:10], order[10:]
    best = tH[pool].max()
    e1 = obs[pool, :, 0].mean(1)
    rec("calibrated", "control: full-S once", pool[e1.argmax()], m, best)
    for qual, Pc in (("1-rollout calib", obs[calib, :, 0]), ("10-rollout calib", obs[calib].mean(2))):
        disc = item_total_corr(Pc)
        const = Pc.std(0) == 0
        # G. race order
        dorder = np.argsort(-(disc + 1e-9 * rng.random(m)))
        dorder = np.concatenate([dorder[~const[dorder]], dorder[const[dorder]]])
        rorder = rng.permutation(m)
        for z in (1.0, 2.0):
            for oname, o in (("random order", rorder), ("discriminative-first", dorder)):
                inc, cost = race(obs, pool[1:], pool[0], o, z)
                rec("calibrated", f"G race {oname} z={z} [{qual}]", inc, (cost + m) / len(pool), best)
                inc, cost = race(obs, pool[1:], pool[0], o, z, delta=0.04)
                rec("calibrated", f"G race {oname} +close-call z={z} [{qual}]", inc, (cost + m) / len(pool), best)
        # H. drop harmful items, evaluate the rest once
        for hname, drop in (("drop constants", const),
                            ("drop anti-disc (disc<0)", (disc < 0) & ~const),
                            ("drop anti-disc (disc<-0.2)", disc < -0.2),
                            ("drop constants + anti-disc (disc<0)", const | (disc < 0)),
                            ("drop constants + disc<0.1", const | (disc < 0.1))):
            keep = np.where(~drop)[0]
            if len(keep) < 5:
                continue
            est = obs[pool][:, keep, 0].mean(1)
            rec("calibrated", f"H {hname} [{qual}]", pool[est.argmax()], len(keep), best)
            if len(keep) <= 75:
                est = obs[pool][:, keep, :2].mean((1, 2))
                rec("calibrated", f"H {hname}, kept items x2 [{qual}]", pool[est.argmax()], 2 * len(keep), best)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=3000)
    ap.add_argument("--out", default=str(Path(__file__).with_name("round3.json")))
    a = ap.parse_args()
    S = load()
    t0 = time.time()
    outs = [trial(S, 9000 + t) for t in range(a.trials)]
    result = {}
    for regime in ("online", "calibrated"):
        summ = summarize([o[regime] for o in outs], "control: full-S once")
        result[regime] = summ
        print(f"\n=== {regime} ({a.trials} trials, {time.time()-t0:.0f}s) ===")
        print(f"{'arm':62s} {'cost/cand':>9s} {'regretH':>8s} {'top1':>5s} {'vs control':>12s}")
        for n, s in summ.items():
            print(f"{n:62s} {s['cost']:9.1f} {s['regret_H']:8.2f} {s['top1']:5.2f} "
                  f"{s['d_regret_vs_control']:+6.2f}±{s['d_regret_vs_control_se']:.2f}")
    Path(a.out).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
