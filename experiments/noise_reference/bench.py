#!/usr/bin/env python
"""Offline test bench for racing validation (no model calls).

Datasets
  A   the oracle matrix: 21 candidates x 300 items x 10 recorded rollouts (GEPA artifact program).
      Rollouts are drawn from the recorded ones.
  B   the live `mid` runs: 53 prompts with every validation item scored, mostly 1-2 rollouts per cell.
      Rollouts are drawn from a reconstructed success rate per cell (see `shrink`).
  A1  A cut to one recorded rollout per cell (a quarter of the candidates keep two) and
      reconstructed like B. Used to check that the reconstruction reproduces results on A.

Protocol (paired, as in experiments/racing_replay/round3.py): each trial splits items into
a search half S and a held-out half H, draws one set of rollouts shared by all strategies,
and visits candidates in a random order. The first `warmup` candidates get a full pass and
the best becomes the incumbent. Regret = best true H accuracy in the pool minus the pick's, in pp.
Cost counts every rollout, including warm-up, confirmation and incumbent re-measures.

    python experiments/noise_reference/bench.py --trials 2000
"""
from __future__ import annotations

import argparse
import gzip
import json
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ORACLE = ROOT / 'data' / 'hotpot_qwen3_8b_oracle_r10.jsonl'
LIVE = ROOT / 'data' / 'live_mid_matrix.json.gz'


# ----------------------------------------------------------------------------- data
@dataclass
class Dataset:
    name: str
    P: np.ndarray                  # C x N true success rate per cell
    reps: np.ndarray | None = None  # C x N x R recorded rollouts (draw from these), else Bernoulli(P)
    world: object | None = None     # synth.World: draw a fresh matched world per trial


def shrink(cells, n_items, a):
    """Per-cell success rate from few rollouts: (sum + a * item_mean) / (n + a)."""
    tot = np.zeros(n_items); cnt = np.zeros(n_items)
    for c in cells:
        for i, s in c.items():
            tot[i] += sum(s); cnt[i] += len(s)
    m = tot / np.maximum(cnt, 1)
    return np.array([[(sum(c[i]) + a * m[i]) / (len(c[i]) + a) for i in range(n_items)] for c in cells])


def choose_a(cells, n_items, grid=(0.25, 0.5, 1, 2, 4, 8, 16)):
    """Pick the shrinkage strength by leave-one-rollout-out prediction in cells with 2+ rollouts."""
    tot = np.zeros(n_items); cnt = np.zeros(n_items)
    for c in cells:
        for i, s in c.items():
            tot[i] += sum(s); cnt[i] += len(s)
    held = []   # (rollout, rest_sum, rest_n, item mean without it)
    for c in cells:
        for i, s in c.items():
            if len(s) >= 2:
                for y in s:
                    held.append((y, sum(s) - y, len(s) - 1, (tot[i] - y) / (cnt[i] - 1)))
    y, rs, rn, m = map(np.array, zip(*held))
    best = None
    for a in grid:
        p = np.clip((rs + a * m) / (rn + a), 1e-4, 1 - 1e-4)
        ll = float(np.sum(np.where(y > 0, np.log(p), np.log(1 - p))))
        if best is None or ll > best[1]:
            best = (a, ll)
    return best[0], len(held)


def load_A():
    rows = [json.loads(l) for l in ORACLE.read_text().splitlines()]
    C = 1 + max(int(r['cand']) for r in rows); N = 1 + max(int(r['item']) for r in rows)
    S = np.zeros((C, N, 10))
    for r in rows:
        S[int(r['cand']), int(r['item'])] = r['scores']
    return Dataset('A', S.mean(2), S)


def a1_cells(seed=0):
    A = load_A(); rng = np.random.default_rng(seed)
    C, N, R = A.reps.shape
    two = set(rng.choice(C, max(1, C // 4), replace=False).tolist())
    return [{i: list(A.reps[c, i, :2 if c in two else 1]) for i in range(N)} for c in range(C)], N


def load_A1(seed=0):
    cells, N = a1_cells(seed)
    a, _ = choose_a(cells, N)
    return Dataset('A1', shrink(cells, N, a)), a


def load_A1w(seed=0):
    from synth import World
    cells, N = a1_cells(seed)
    w = World(cells, N)
    return Dataset('A1w', w.sample(np.random.default_rng(0)), world=w), w


def load_Bw():
    from synth import World
    d = json.loads(gzip.decompress(LIVE.read_bytes()))
    N = d['n_items']
    allc = [{int(i): s for i, s in v['scores'].items()} for v in d['candidates'].values()]
    full = [c for c in allc if len(c) == N]
    w = World(full, N)
    return Dataset('Bw', w.sample(np.random.default_rng(0)), world=w), w


def load_B():
    d = json.loads(gzip.decompress(LIVE.read_bytes()))
    N = d['n_items']
    allc = [{int(i): s for i, s in v['scores'].items()} for v in d['candidates'].values()]
    full = [c for c in allc if len(c) == N]
    a, n_multi = choose_a(full, N)
    return Dataset('B', shrink(full, N, a)), a, n_multi


# ----------------------------------------------------------------------------- strategies
@dataclass(frozen=True)
class Race:
    z: float = 1.0
    delta: float | None = 0.02     # close-call threshold; None = never confirm
    confirm: str = 'full'          # full | raced | ahead
    delta_se: float | None = None  # if set, close call = |diff| <= delta_se * SE(paired diff)
    delta_noise: float | None = None  # if set, close call = |diff| <= k * rollout-noise SE, noise measured
                                      # from repeated passes so far (fixed delta until a repeat exists)
    min_items: int = 20
    block: int = 10


def race_select(obs, cands, order, s: Race, warmup):
    """Return (pick, cost). obs[c, i, k] = k-th fresh rollout of candidate c on search item i."""
    m = len(order)
    bounds = list(range(s.min_items, m, s.block)) + [m]
    cost = 0
    st = dict(raced_out=0, confirmed=0, confirm_cost=0, challengers=0)
    noise_sq, noise_n = 0., 0       # sum of squared differences between two passes of the same cell
    # warm-up: full pass, best becomes incumbent
    w = cands[:warmup]
    e = obs[w, :, 0].mean(1)
    inc = w[int(e.argmax())]
    cost += warmup * m
    inc_sum = obs[inc, :, 0].copy(); inc_n = np.ones(m)
    for c in cands[warmup:]:
        incs = inc_sum / inc_n
        y = obs[c, :, 0]
        done = m; out = False
        for end in bounds:
            if end < m:
                d = y[order[:end]] - incs[order[:end]]
                if _stop(d, s.z):
                    done, out = end, True
                    break
        cost += done
        st['challengers'] += 1
        if out:
            st['raced_out'] += 1
            continue
        est, inc_est = y.mean(), incs.mean()
        d = y - incs
        close = False
        if s.delta is not None or s.delta_se is not None or s.delta_noise is not None:
            if s.delta_noise is not None:
                thr = s.delta if noise_n == 0 else s.delta_noise * np.sqrt(2 * (noise_sq / noise_n / 2) / m)
            elif s.delta_se is not None:
                thr = s.delta_se * d.std(ddof=1) / np.sqrt(m)
            else:
                thr = s.delta
            close = abs(est - inc_est) <= thr
            if s.confirm == 'ahead':
                close = close and est >= inc_est
        y_n = np.ones(m); y_sum = y.copy()
        c0 = cost
        if close:
            st['confirmed'] += 1
            if s.confirm in ('full', 'ahead'):
                y_sum += obs[c, :, 1]; y_n += 1; cost += m
                noise_sq += float(((obs[c, :, 0] - obs[c, :, 1]) ** 2).sum()); noise_n += m
                need = inc_n < 2
                if need.any():
                    noise_sq += float(((inc_sum[need] - obs[inc, need, 1]) ** 2).sum()); noise_n += int(need.sum())
                inc_sum[need] += obs[inc, need, 1]; cost += int(need.sum()); inc_n[need] += 1
            else:  # raced: second pass in blocks; stop once the two-pass paired difference is clearly negative
                for k, end in enumerate(bounds):
                    blk = order[(bounds[k-1] if k else 0):end]
                    y_sum[blk] += obs[c, blk, 1]; y_n[blk] += 1; cost += len(blk)
                    need = blk[inc_n[blk] < 2]
                    inc_sum[need] += obs[inc, need, 1]; inc_n[need] += 1; cost += len(need)
                    seen = order[:end]
                    dd = y_sum[seen] / y_n[seen] - inc_sum[seen] / inc_n[seen]
                    if end < m and _stop(dd, s.z):
                        break
            st['confirm_cost'] += cost - c0 + m
        if (y_sum / y_n).mean() > (inc_sum / inc_n).mean():
            inc, inc_sum, inc_n = c, y_sum, y_n
    return inc, cost, st


def _stop(d, z):
    n = len(d)
    sd = d.std(ddof=1) if n > 1 else 0.
    se = sd / np.sqrt(n) if sd > 0 else 1. / n
    return d.mean() + z * se < 0


STRATEGIES = {
    'race z1 d.02 (shipped)': Race(),
    'race z1 no confirm': Race(delta=None),
    'race z1 d.02 confirm-if-ahead': Race(confirm='ahead'),
    'race z1 d.02 raced confirm': Race(confirm='raced'),
    'race z1 d.04 raced confirm': Race(delta=.04, confirm='raced'),
    'race z1 close=1SE': Race(delta_se=1.),
    'race z1 close=1SE raced confirm': Race(delta_se=1., confirm='raced'),
    'race z1 close=1 noise-SE': Race(delta_noise=1.),
    'race z1 close=0.5 noise-SE': Race(delta_noise=.5),
    'race z2 d.02 (shipped)': Race(z=2.),
    'race z2 d.02 raced confirm': Race(z=2., confirm='raced'),
}


# ----------------------------------------------------------------------------- trials
def draw(D: Dataset, cands, items, rng, R=2):
    if D.reps is not None:   # distinct recorded rollouts per cell
        sub = D.reps[np.ix_(cands, items)]
        idx = np.argsort(rng.random(sub.shape), axis=2)[..., :R]
        return np.take_along_axis(sub, idx, 2)
    p = D.P[np.ix_(cands, items)]
    return (rng.random(p.shape + (R,)) < p[..., None]).astype(float)


def trial(D: Dataset, seed, pool, warmup, strategies):
    rng = np.random.default_rng(seed)
    if D.world is not None:
        D = Dataset(D.name, D.world.sample(rng))
    C, N = D.P.shape
    cands = rng.permutation(C)[:pool]
    perm = rng.permutation(N); Sidx, Hidx = perm[:N // 2], perm[N // 2:]
    tH = D.P[cands][:, Hidx].mean(1)
    obs = draw(D, cands, Sidx, rng)
    local = np.arange(len(cands))
    order = rng.permutation(len(Sidx))
    best = tH.max()
    out = {}
    e1 = obs[:, :, 0].mean(1)
    out['full once'] = ((best - tH[int(e1.argmax())]) * 100, pool * len(Sidx))
    e2 = obs[:, :, :2].mean((1, 2))
    out['full twice'] = ((best - tH[int(e2.argmax())]) * 100, 2 * pool * len(Sidx))
    for name, s in strategies.items():
        pick, cost, st = race_select(obs, local, order, s, warmup)
        out[name] = ((best - tH[pick]) * 100, cost, st)
    return out, pool * len(Sidx)


def run(D, trials, pool, warmup, strategies=STRATEGIES, seed0=0):
    rows = [trial(D, seed0 + t, pool, warmup, strategies) for t in range(trials)]
    full_cost = rows[0][1]
    names = list(rows[0][0])
    ctrl = np.array([r[0]['full once'][0] for r in rows])
    ship = np.array([r[0]['race z1 d.02 (shipped)'][0] for r in rows])
    res = {}
    for n in names:
        reg = np.array([r[0][n][0] for r in rows]); cost = np.array([r[0][n][1] for r in rows])
        d = reg - ctrl; ds = reg - ship
        res[n] = dict(regret=float(reg.mean()), d_vs_full=float(d.mean()),
                      d_se=float(d.std(ddof=1) / np.sqrt(len(d))), cost_frac=float(cost.mean() / full_cost),
                      d_vs_shipped=float(ds.mean()), d_vs_shipped_se=float(ds.std(ddof=1) / np.sqrt(len(ds))),
                      pick_best=float((reg == 0).mean()))
        if len(rows[0][0][n]) > 2:
            sts = [r[0][n][2] for r in rows]; tot = [r[0][n][1] for r in rows]
            res[n].update(raced_out_frac=float(sum(x['raced_out'] for x in sts) / sum(x['challengers'] for x in sts)),
                          confirm_cost_frac=float(sum(x['confirm_cost'] for x in sts) / sum(tot)))
    return res


def show(title, res):
    print(f'\n=== {title}')
    print(f"{'strategy':32s} {'cost/full':>9s} {'regret':>7s} {'vs full once':>13s} {'vs shipped':>13s} {'stopped':>8s} {'confirm$':>8s}")
    for n, r in res.items():
        extra = f"{r['raced_out_frac']:8.2f} {r['confirm_cost_frac']:8.2f}" if 'raced_out_frac' in r else ''
        print(f"{n:32s} {r['cost_frac']:9.2f} {r['regret']:7.2f} {r['d_vs_full']:+7.2f} ±{r['d_se']:.2f} "
              f"{r['d_vs_shipped']:+7.2f} ±{r['d_vs_shipped_se']:.2f} {extra}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--trials', type=int, default=2000)
    ap.add_argument('--out', default=str(HERE / 'results.json'))
    a = ap.parse_args()
    t0 = time.time()
    A = load_A(); A1, a_A1 = load_A1(); B, a_B, n_multi = load_B()
    A1w, wa = load_A1w(); Bw, wb = load_Bw()
    meta = dict(trials=a.trials, shrink_a=dict(A1=a_A1, B=a_B), B_heldout_rollouts=n_multi,
                B_candidates=int(B.P.shape[0]), world_A1=wa.describe(), world_B=wb.describe())
    print(json.dumps(meta))
    results = {'meta': meta}
    for label, D, pool, warm in [('A pool21 warmup4 (as replay)', A, 21, 4),
                                 ('A pool21 warmup1 (as live)', A, 21, 1),
                                 ('A1 per-cell shrinkage (FAILED check) pool21 warmup1', A1, 21, 1),
                                 ('A1w matched worlds pool21 warmup1 (check vs A)', A1w, 21, 1),
                                 ('Bw live matched worlds pool21 warmup1', Bw, 21, 1),
                                 ('Bw live matched worlds pool53 warmup1', Bw, 53, 1)]:
        res = run(D, a.trials, pool, warm)
        show(label, res)
        results[label] = res
    Path(a.out).write_text(json.dumps(results, indent=1))
    print(f'\n{time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
