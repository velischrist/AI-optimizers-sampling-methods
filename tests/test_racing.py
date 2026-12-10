"""Paired racing with close-call confirmation (validation_sampling/racing_validation.py). No LLM calls."""
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from validation_sampling.racing import RacingValidation  # noqa: E402


def runner(p, seed, log=None):
    rng = np.random.default_rng(seed)
    def run(items):
        if log is not None:
            log.extend(items)
        return [float(rng.random() < p[i]) for i in items]
    return run


def const(v):
    def run(items):
        return [float(v[i]) for i in items]
    return run


def test_first_candidate_full_pass_becomes_incumbent():
    race = RacingValidation(50)
    r = race.evaluate('seed', const(np.ones(50) * .5))
    assert r.cost == 50 and r.became_incumbent and not r.raced_out and not r.confirmed
    assert race.incumbent_key == 'seed' and np.all(r.passes == 1)


def test_clearly_worse_challenger_is_raced_out_and_cannot_win_by_imputation():
    race = RacingValidation(150, seed=1)
    race.evaluate('good', const(np.ones(150)))
    r = race.evaluate('bad', const(np.zeros(150)))
    assert r.raced_out and r.cost == 20 and (r.passes == 0).sum() == 130
    assert np.all((r.scores >= 0) & (r.scores <= 1))
    assert r.scores.mean() < race.incumbent_estimate and race.incumbent_key == 'good'


def test_imputation_guard_when_clipping_lifts_the_mean():
    race = RacingValidation(40, seed=0, min_items=20, block=10)
    order = race.order
    inc = np.zeros(40); inc[order[:20]] = 1.   # incumbent strong early, zero late
    race.evaluate('inc', const(inc))
    ch = np.zeros(40)                          # challenger loses every early item
    r = race.evaluate('ch', const(ch))
    assert r.raced_out
    assert r.scores.mean() < race.incumbent_estimate
    assert np.all(r.scores[order[20:]] == 0)


def test_clear_win_needs_no_confirmation():
    race = RacingValidation(100)
    race.evaluate('a', const(np.zeros(100)))
    r = race.evaluate('b', const(np.ones(100)))
    assert r.became_incumbent and not r.confirmed and r.cost == 100


def test_close_call_runs_second_pass_on_both_then_only_challenger():
    p = np.full(100, .5)
    race = RacingValidation(100, close_delta=1.0, z=0.)   # every finished race is a close call
    race.evaluate('a', const(p))
    r = race.evaluate('b', const(p))
    assert r.confirmed and r.cost == 300 and np.all(r.incumbent_rollouts == 1)
    assert race._inc_passes == 2
    r = race.evaluate('c', const(p))
    assert r.confirmed and r.cost == 200 and np.all(r.incumbent_rollouts == 0)


def test_confirmation_respects_budget_and_can_be_disabled():
    p = np.full(60, .5)
    race = RacingValidation(60, close_delta=1.0, z=0.)
    race.evaluate('a', const(p))
    r = race.evaluate('b', const(p), can_spend=lambda k: False)
    assert not r.confirmed and r.cost == 60 and r.record['confirm_skipped'] == 'budget'
    race = RacingValidation(60, close_delta=1.0, z=0., confirm=False)
    race.evaluate('a', const(p))
    assert not race.evaluate('b', const(p)).confirmed


def test_warmup_candidates_are_not_raced_and_best_warmup_leads():
    race = RacingValidation(80, warmup=3)
    race.evaluate('a', const(np.full(80, .2) > .5))
    r = race.evaluate('b', const(np.zeros(80)))
    assert r.cost == 80 and not r.raced_out
    race.evaluate('c', const(np.ones(80)))
    assert race.incumbent_key == 'c'
    assert race.evaluate('d', const(np.zeros(80))).raced_out


def test_priority_order_evaluates_high_priority_items_first():
    pr = np.arange(60)[::-1].astype(float)        # item 0 has the highest priority
    race = RacingValidation(60, priority=pr)
    log = []
    race.evaluate('a', runner(np.full(60, .5), 0, log))
    assert log[:20] == list(range(20))


def test_rejects_bad_scores_and_settings():
    with pytest.raises(ValueError):
        RacingValidation(10, z=-1)
    with pytest.raises(ValueError):
        RacingValidation(10, priority=[1., 2.])
    race = RacingValidation(10)
    with pytest.raises(ValueError):
        race.evaluate('a', lambda items: [2.] * len(items))


def test_oracle_replay_matches_full_evaluation_at_lower_cost():
    """Same protocol as experiments/racing_replay (online regime, W=4): over fixed
    seeds the module must stay close to full evaluation's held-out regret at well under
    its cost. Deterministic: fixed seeds, recorded rollouts."""
    sys.path.insert(0, str(ROOT / 'experiments' / 'racing_replay'))
    from discover import load
    S = load()
    C, V, R = S.shape
    P = S.mean(2)
    regret_race, regret_ctrl, cost = [], [], []
    for t in range(300):
        rng = np.random.default_rng(t)
        perm = rng.permutation(V); Sidx, Hidx = perm[:150], perm[150:]
        tH = P[:, Hidx].mean(1)
        reps = np.argsort(rng.random((C, 150, R)), axis=2)
        obs = np.take_along_axis(S[:, Sidx, :], reps, 2).astype(float)
        order = rng.permutation(C)
        race = RacingValidation(150, warmup=4, seed=t)
        spent = 0
        for c in order:
            pos = {}
            def run(items, c=c, pos=pos):
                out = []
                for i in items:
                    k = pos.get(i, 0); pos[i] = k + 1
                    out.append(obs[c, i, k])
                return out
            spent += race.evaluate(int(c), run).cost
        best = tH.max()
        regret_race.append(best - tH[race.incumbent_key])
        regret_ctrl.append(best - tH[order[obs[order, :, 0].mean(1).argmax()]])
        cost.append((spent - 4 * 150) / (C - 4))
    d = 100 * (np.mean(regret_race) - np.mean(regret_ctrl))
    print(f'race-ctrl regret {d:+.2f} pp, cost/cand {np.mean(cost):.1f} of 150')
    assert d < 0.3 and np.mean(cost) < 0.65 * 150
