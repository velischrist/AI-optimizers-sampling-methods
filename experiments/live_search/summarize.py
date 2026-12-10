"""Summarize the live four-arm runs (full / race / volatility / hybrid, seeds 0-3) for the paper.

Usage: python experiments/live_search/summarize.py runs [outputs/live_summary.json]
Reads each run's result.json and audit.json. No model calls.
"""
import json
import sys

import numpy as np

ARMS = ['full', 'race', 'volatility', 'hybrid']
START = 'Answer the question using the supplied passages. Return only the short answer, without explanation.'
T95 = 3.182  # t quantile, 3 degrees of freedom


def load(root, arm, s):
    r = json.load(open(f'{root}/{arm}_s{s}/result.json'))
    a = json.load(open(f'{root}/{arm}_s{s}/audit.json'))['results']
    c = json.load(open(f'{root}/{arm}_s{s}/config.json'))['config']
    return r, a, c


def per_challenger(r, arm):
    """Challenger count, raced-out count and validation rollouts after the starting prompt's full pass.

    Uses the sampler's own rollout counter, not the per-plan 'cost' field: before 2026-12-08 the hybrid logged its
    racing cost without the top-up calls.
    """
    plans = r.get('plans') or []
    n = (r['candidates'] - 1) if arm == 'full' else len(plans) - 1
    raced = sum(bool(p.get('raced_out')) for p in plans[1:]) if arm in ('race', 'hybrid') else 0
    return n, raced, float(r['sampler_stats']['val_rollouts'] - 300)


def main(root):
    out = {}
    test = {}
    for arm in ARMS:
        rows = []
        for s in range(4):
            r, a, c = load(root, arm, s)
            n_challengers, raced, rollouts = per_challenger(r, arm)
            rows.append(dict(seed=s, candidates=r['candidates'], search=r['search_executions'],
                             val_rollouts=r['sampler_stats']['val_rollouts'] if 'sampler_stats' in r else None,
                             challengers=n_challengers, raced_out=raced, challenger_rollouts=rollouts,
                             test_selected=a['selected']['mean'], test_start=a['seed']['mean'],
                             picked_start=r['best_candidate'].strip() == START, eval_workers=c.get('eval_workers')))
        test[arm] = np.array([x['test_selected'] for x in rows])
        gain = 100 * (test[arm] - np.array([x['test_start'] for x in rows]))
        n_ch = sum(x['challengers'] for x in rows)
        out[arm] = dict(runs=rows,
                        mean_candidates=float(np.mean([x['candidates'] for x in rows])),
                        rollouts_per_challenger=sum(x['challenger_rollouts'] for x in rows) / n_ch,
                        raced_out=f"{sum(x['raced_out'] for x in rows)}/{n_ch}",
                        mean_test_selected=float(test[arm].mean()),
                        gain_over_start_pp=gain.round(2).tolist(), mean_gain_pp=float(gain.mean()),
                        picked_start=sum(x['picked_start'] for x in rows))
    for arm in ARMS[1:]:
        d = 100 * (test[arm] - test['full'])
        se = d.std(ddof=1) / 2
        out[arm]['minus_full_pp'] = d.round(2).tolist()
        out[arm]['minus_full_mean_ci95'] = [float(d.mean()), float(d.mean() - T95 * se), float(d.mean() + T95 * se)]
    return out


if __name__ == '__main__':
    res = main(sys.argv[1])
    for arm, v in res.items():
        print(arm, {k: v[k] for k in v if k != 'runs'})
    if len(sys.argv) > 2:
        json.dump(res, open(sys.argv[2], 'w'), indent=1)
