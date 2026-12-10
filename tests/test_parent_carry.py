"""Protocol and acquired-only invariants for adaptive acquisition experiments."""
import numpy as np
import pytest

from validation_sampling.parent_carry import AdaptiveRepairSampler
from validation_sampling.research_sampler import ObservationStore, sample_candidate


def test_volatility_matches_repository_baseline():
    rng = np.random.default_rng(23)
    truth = rng.binomial(1, 0.4, (7, 30))
    items = [{"id": i} for i in range(30)]
    store = ObservationStore()
    sampler = AdaptiveRepairSampler(30, 10, 8, method="volatility")
    estimates = []
    for cid, scores in enumerate(truth):
        parent_id = None if cid == 0 else cid // 2
        parent = None if cid == 0 else estimates[parent_id]
        ids = list(range(30)) if cid == 0 else sampler.select(cid, parent_id, parent)
        acquired = []

        def evaluate(indices):
            acquired.extend(indices)
            return [{"score": scores[i]} for i in indices]

        sample_candidate("volatility", cid, str(cid), parent_id, items, store,
                         evaluate, k=10, seed=8)
        assert set(acquired) == set(ids)
        estimates.append(sampler.observe(cid, parent_id, ids, scores[ids], parent))
        np.testing.assert_array_equal(estimates[-1], store._candidates[str(cid)].scores)


@pytest.mark.parametrize("method", ["repair", "surprise", "age", "recent"])
def test_budget_carry_and_observation_isolation(method):
    sampler = AdaptiveRepairSampler(12, 5, 8, method=method)
    original = np.arange(12) % 2
    parent = sampler.observe("seed", None, list(range(12)), original, None)
    ids = sampler.select("child", "seed", parent)
    assert len(ids) == len(set(ids)) == 5
    before = parent.copy()
    observed = 1 - original[ids]
    result = sampler.observe("child", "seed", ids, observed, parent)
    np.testing.assert_array_equal(parent, before)
    skipped = sorted(set(range(12)) - set(ids))
    np.testing.assert_array_equal(result[skipped], parent[skipped])
    np.testing.assert_array_equal(result[ids], observed)
    np.testing.assert_array_equal(sampler.mass, 1 + np.isin(np.arange(12), ids))
    with pytest.raises(ValueError):
        sampler.observe("child", "seed", ids, observed, parent)


def test_invalid_observations_are_atomic():
    sampler = AdaptiveRepairSampler(3, 1)
    with pytest.raises(ValueError):
        sampler.observe(0, None, [0, 1, 2], [0, np.nan, 1], None)
    assert not sampler.completed
    assert sampler.mass.sum() == 0
    with pytest.raises(ValueError):
        sampler.observe(0, None, [0, 1], [0, 1], None)
    assert not sampler.completed
