"""Paper parent-selection replay using the production evaluators and parent-carry baselines."""
from __future__ import annotations

import argparse, json, math, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from validation_sampling.parent_carry import AdaptiveRepairSampler  # noqa: E402


def carry_sampler(T, method, K, seed):
    """Partner's policy, verbatim: AdaptiveRepairSampler with parent carry."""
    S = np.asarray(T['scores']); n = S.shape[1]
    pol = AdaptiveRepairSampler(n, K, seed, method='volatility', exploration=1.0 if method == 'random' else 0.2)
    est, cost = [], 0
    for c, p in enumerate(T['parents']):
        if p is None:
            ids = list(range(n))
            est.append(pol.observe(c, None, ids, S[c, ids], None)); cost += n; continue
        ids = pol.select(c, p, est[p].copy())
        est.append(pol.observe(c, p, ids, S[c, ids], est[p])); cost += len(ids)
    return int(np.argmax([e.mean() for e in est])), cost, est




def hybrid_core(T, seed, z=1.0, topup=120, mode='hybrid'):
    """The production evaluator (validation_sampling/hybrid_validation.py) driven over the recorded matrix. Racing uses one
    shared item order for all candidates (production), where race() above draws a fresh order per challenger.
    Confirmation off: re-measuring a recorded cell returns the same value."""
    from validation_sampling.hybrid import HybridValidation
    S = np.asarray(T['scores']); n = S.shape[1]
    opts = dict(z=z, confirm=False) if mode == 'hybrid' else {}
    h = HybridValidation(n, topup=topup, mode=mode, seed=seed, **opts)
    run = lambda c: (lambda items: [float(S[c, i]) for i in items])
    cost, vecs = 0, []
    for c, p in enumerate(T['parents']):
        r = h.evaluate(c, p, run(c)); cost += r.cost; vecs.append(r.scores)
    pick = h.incumbent_key if h.incumbent_key is not None else int(np.argmax([v.mean() for v in vecs]))
    return pick, cost, vecs




def score(T, pick):
    tot = np.asarray(T['scores']).mean(1)
    return 100 * (tot.max() - tot[pick]), pick == int(np.argmax(tot))


def parent_probs(V):
    """GEPA's parent-selection distribution (gepa_utils.select_program_candidate_from_pareto_front):
    per item, the candidates with the top score; dominated candidates removed; sample by frequency."""
    from gepa.gepa_utils import remove_dominated_programs
    V = np.asarray(V)
    front = {i: set(np.flatnonzero(V[:, i] == V[:, i].max()).tolist()) for i in range(V.shape[1])}
    front = remove_dominated_programs(front, scores=list(V.mean(1)))
    p = np.zeros(len(V))
    for progs in front.values():
        for k in progs:
            p[k] += 1
    return p / p.sum()


def pareto_fidelity(T, vecs):
    """At every step of the search (pool = candidates so far), total-variation distance between the parent
    distribution GEPA would use from these estimates and the one from the full matrix, plus the share of
    true-probability mass on candidates the estimate gives zero chance (lost specialists)."""
    S = np.asarray(T['scores'], dtype=float); tv, lost = [], []
    for k in range(2, len(S) + 1):
        pt, pe = parent_probs(S[:k]), parent_probs(np.asarray(vecs[:k], dtype=float))
        tv.append(0.5 * np.abs(pt - pe).sum()); lost.append(pt[pe == 0].sum())
    return float(np.mean(tv)), float(np.mean(lost))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('data', nargs='+')
    ap.add_argument('--draws', type=int, default=50)
    ap.add_argument('--out', type=Path, default=ROOT / 'outputs' / 'parent_selection.json')
    a = ap.parse_args()
    trajs = [t for f in a.data for t in json.load(open(f))]
    methods = {
        'full': lambda T, s: (int(np.argmax(np.asarray(T['scores']).mean(1))), np.size(T['scores']), list(np.asarray(T['scores'], dtype=float))),
        'random K60': lambda T, s: carry_sampler(T, 'random', 60, s),
        'volatility K60': lambda T, s: carry_sampler(T, 'volatility', 60, s),
        'volatility K120': lambda T, s: carry_sampler(T, 'volatility', 120, s),
        'production core: hybrid z1 top-up 120': lambda T, s: hybrid_core(T, s, 1.0, 120),
        'production core: hybrid z1 top-up 0': lambda T, s: hybrid_core(T, s, 1.0, 0),
        'production core: volatility K120': lambda T, s: hybrid_core(T, s, topup=120, mode='volatility'),
    }
    print(f"{len(trajs)} trajectories, {a.draws} draws each; regret in pp of the recorded full score, mean over trajectories")
    print(f"{'method':32s} {'cost/full':>9s} {'regret':>7s} {'±se':>5s} {'P(winner)':>9s} {'parentTV':>8s} {'lost':>5s}   per-trajectory regret")
    out = {}
    for name, f in methods.items():
        per_t, costs, wins, tvs, losts = [], [], [], [], []
        for T in trajs:
            rs = []
            for s in range(a.draws if name != 'full' else 1):
                pick, cost, vecs = f(T, s)
                reg, win = score(T, pick)
                tv, lost = pareto_fidelity(T, vecs)
                rs.append(reg); wins.append(win); costs.append(cost / np.size(T['scores'])); tvs.append(tv); losts.append(lost)
            per_t.append(rs)
        mt = [np.mean(x) for x in per_t]
        # SE: draws are the random part; trajectories are fixed (conditional on these 4 searches)
        se = math.sqrt(sum(np.var(x, ddof=1) / len(x) for x in per_t if len(x) > 1)) / len(per_t)
        out[name] = dict(cost=float(np.mean(costs)), regret=float(np.mean(mt)), se=se,
                         p_winner=float(np.mean(wins)), parent_tv=float(np.mean(tvs)), lost_mass=float(np.mean(losts)),
                         per_trajectory=[float(x) for x in mt])
        print(f"{name:32s} {np.mean(costs):9.2f} {np.mean(mt):7.2f} {se:5.2f} {np.mean(wins):9.2f} {np.mean(tvs):8.3f} {np.mean(losts):5.3f}   "
              + ' '.join(f"{x:5.2f}" for x in mt))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=2) + '\n')


if __name__ == '__main__':
    main()
