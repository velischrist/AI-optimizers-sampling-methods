"""Hybrid evaluator (validation_sampling/hybrid_validation.py): racing + volatility top-up with parent carry. No LLM calls."""
from pathlib import Path
import os
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from validation_sampling.hybrid import HybridValidation  # noqa: E402
from validation_sampling.parent_carry import AdaptiveRepairSampler  # noqa: E402


def const(v, log=None):
    def run(items):
        if log is not None:
            log.extend(items)
        return [float(v[i]) for i in items]
    return run


def test_contender_is_measured_in_full_and_can_win():
    h = HybridValidation(100, topup=40, confirm=False)
    h.evaluate('seed', None, const(np.r_[np.ones(50), np.zeros(50)]))
    r = h.evaluate('better', 'seed', const(np.ones(100)))
    assert not r.raced_out and np.all(r.passes == 1) and h.incumbent_key == 'better'


def test_raced_out_child_carries_parent_and_tops_up_by_volatility():
    n = 100
    parent = np.r_[np.ones(50), np.zeros(50)]
    h = HybridValidation(n, topup=40, confirm=False, seed=3)
    h.evaluate('seed', None, const(parent))
    log = []
    child = np.zeros(n)
    r = h.evaluate('bad', 'seed', const(child, log))
    measured = r.passes > 0
    assert r.raced_out and measured.sum() == 40 and r.cost == 40 and len(log) == 40
    assert np.array_equal(r.scores[~measured], parent[~measured])      # carried, not imputed
    assert np.array_equal(r.scores[measured], child[measured])          # measured cells are real
    assert r.record['carry_source'] == 'parent' and r.record['topup_items'] == 40 - r.record['stopped_after']
    assert r.record['cost'] == r.cost == 40                              # logged cost includes the top-up
    assert h.incumbent_key == 'seed'


def test_topup_zero_is_racing_with_parent_carry():
    h = HybridValidation(100, topup=0, confirm=False)
    h.evaluate('seed', None, const(np.ones(100)))
    r = h.evaluate('bad', 'seed', const(np.zeros(100)))
    assert r.raced_out and r.cost == 20 and r.record['topup_items'] == 0


def test_topup_picks_highest_volatility_items():
    n = 60
    h = HybridValidation(n, topup=30, confirm=False, seed=0)
    a = np.ones(n); b = np.ones(n); b[:10] = 0      # items 0-9 disagree between seed and a better contender
    h.evaluate('seed', None, const(b))
    r1 = h.evaluate('c1', 'seed', const(a))         # better: not raced out, full pass
    assert not r1.raced_out
    pri = h.priority()
    assert pri[:10].min() > pri[10:].max()
    log = []
    r = h.evaluate('bad', 'seed', const(np.zeros(n), log))
    assert r.raced_out
    raced = log[:r.record['stopped_after']]; extra = log[r.record['stopped_after']:]
    unseen_hot = [i for i in range(10) if i not in raced]
    assert set(unseen_hot) <= set(extra)              # all still-unmeasured volatile items were bought first


def test_no_parent_keeps_racing_imputation():
    h = HybridValidation(80, topup=0, confirm=False)
    h.evaluate('seed', None, const(np.ones(80)))
    r = h.evaluate('bad', None, const(np.zeros(80)))
    assert r.raced_out and r.record['carry_source'] == 'race_imputation'
    assert r.scores.mean() < 1 and np.all(r.scores[r.passes == 0] == 0)   # incumbent 1 + paired diff -1 -> 0


def test_volatility_mode_is_partner_sampler_unchanged():
    rng = np.random.default_rng(0); n, K = 90, 30
    S = (rng.random((6, n)) < .5).astype(float); parents = [None, 0, 0, 1, 2, 2]
    h = HybridValidation(n, topup=K, mode='volatility', seed=5)
    ref = AdaptiveRepairSampler(n, K, 5, method='volatility', exploration=.2); est = []
    for c, p in enumerate(parents):
        r = h.evaluate(c, p, const(S[c]))
        if p is None:
            est.append(ref.observe(c, None, list(range(n)), S[c], None))
        else:
            ids = ref.select(c, p, est[p].copy()); est.append(ref.observe(c, p, ids, S[c, ids], est[p]))
            assert r.cost == K and set(np.flatnonzero(r.passes)) == set(ids)
        assert np.array_equal(r.scores, est[c])
    assert h.incumbent_key is None


def test_adapter_accepts_duplicate_prompt_text():
    """GEPA can admit a child whose text equals an earlier program's; the adapter must not crash on it."""
    from validation_sampling.adapters.hybrid_oa import HybridOA
    val = [dict(i=i) for i in range(40)]
    ev = lambda cand, ex: (1.0 if cand == 'good' else 0.0, {})
    oa = HybridOA(val, ev, max_metric_calls=None, topup=10, confirm=False)
    for idx, (cand, parent) in enumerate([('good', None), ('bad', 0), ('bad', 1), ('good', 2)]):
        if parent is not None:
            oa.set_parent(parent)
        oa._begin()
        out = [oa.evaluator(cand, ex) for ex in val]
        assert len(out) == 40
    assert [k.split('#')[1] for k in oa.race.order] == ['0', '1', '2', '3']
    assert oa.incumbent_candidate == 'good'


def test_budget_gate_skips_topup():
    h = HybridValidation(100, topup=60, confirm=False)
    h.evaluate('seed', None, const(np.ones(100)))
    r = h.evaluate('bad', 'seed', const(np.zeros(100)), can_spend=lambda k: False)
    assert r.raced_out and r.record.get('topup_skipped') == 'budget' and r.cost == r.record['stopped_after']


def test_replay_matches_production_core():
    """experiments/parent_selection/replay.py 'production hybrid' row runs this class; check it runs on real data."""
    data = ROOT / 'data' / 'parent_trajectories.json'
    if not data.exists():
        pytest.skip('replay data not present')
    sys.path.insert(0, str(ROOT / 'experiments' / 'parent_selection'))
    import json
    from replay import hybrid_core
    T = json.load(open(data))[0]
    pick, cost, vecs = hybrid_core(T, 0, topup=120)
    S = np.asarray(T['scores'])
    assert len(vecs) == len(S) and n_items_ok(vecs, S.shape[1]) and S.size > cost > S.shape[1]


def n_items_ok(vecs, n):
    return all(len(v) == n and np.all((np.asarray(v) >= 0) & (np.asarray(v) <= 1)) for v in vecs)
