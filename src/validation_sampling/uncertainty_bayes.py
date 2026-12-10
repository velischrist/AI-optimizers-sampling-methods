"""Binary validation sampling under an explicit Bayesian measurement loss.

An item either retains its carried bit or refreshes from a Bernoulli(q).
After d lineage edges since that bit was measured, the retention weight is
(1-rho)**d. q and rho have independent uniform priors before the seed. The
model is conditional on the visible carried bit and its age. It approximates
branching hidden-parent dependencies and omits common candidate effects.
"""

from __future__ import annotations

from random import Random

import numpy as np


class BayesianValueSampler:
    """Optimize a one-observation decision utility for each binary item.

    If theta is the probability of mismatch with the current carry, purchasing
    avoids E(theta) units of current Hamming loss. One binary observation also
    reduces expected posterior variance of theta by Var(theta)**2 / Var(Y).
    The second term values prediction under squared loss on future occasions
    with the same carry and age. `future_weight` is their effective weight;
    it is a utility preference, not a guarantee of actual future reuse.
    Buy the fewest observations whose remaining expected opportunity loss is
    at most risk_limit*N (unless the affordability cap binds). With
    risk_limit=None, buy all observations with value greater than price.
    """

    def __init__(
        self,
        n_items,
        budget,
        seed=0,
        *,
        price=0.13,
        future_weight=4.0,
        cap_multiplier=5.0,
        quadrature=6,
        risk_limit=0.135,
    ):
        if type(n_items) is not int or type(budget) is not int or not 1 <= budget <= n_items:
            raise ValueError("Expected integer budget within the pool")
        if (
            not np.all(np.isfinite([price, future_weight, cap_multiplier]))
            or min(price, future_weight) < 0
            or cap_multiplier <= 0
        ):
            raise ValueError("Invalid decision utility or cap")
        if type(quadrature) is not int or quadrature < 2:
            raise ValueError("Quadrature must use at least two nodes per dimension")
        self.n_items = n_items
        self.cap = min(n_items, int(np.ceil(cap_multiplier * budget)))
        if risk_limit is not None and (not np.isfinite(risk_limit) or risk_limit < 0):
            raise ValueError("Expected nonnegative finite residual risk tolerance")
        self.risk_limit = risk_limit
        self.price = price
        self.future_weight = future_weight
        self.seed = seed
        nodes, weights = np.polynomial.legendre.leggauss(quadrature)
        nodes = (1 + nodes) / 2
        self.q = np.repeat(nodes, quadrature)
        self.rho = np.tile(nodes, quadrature)
        self.mass = np.broadcast_to(
            np.outer(weights / 2, weights / 2).ravel(), (n_items, quadrature**2)
        ).copy()
        self.ages = {}
        self._refresh = {1: self.rho}

    def _refresh_probability(self, age):
        if age not in self._refresh:
            self._refresh[age] = -np.expm1(age * np.log1p(-self.rho))
        return self._refresh[age]

    def _mismatch(self, parent_id, parent, ids):
        ages = self.ages[parent_id][ids] + 1
        flip = np.where(parent[ids, None] == 0, self.q, 1 - self.q)
        for age in np.unique(ages):
            flip[ages == age] *= self._refresh_probability(int(age))
        return flip

    def select(self, candidate_id, parent_id, parent_estimate):
        if candidate_id in self.ages or parent_id not in self.ages:
            raise ValueError("Expected distinct child of a completed parent")
        parent = np.asarray(parent_estimate)
        if parent.shape != (self.n_items,) or not np.isin(parent, (0, 1)).all():
            raise ValueError("Expected binary parent estimates")
        theta = self._mismatch(parent_id, parent, np.arange(self.n_items))
        mean = (self.mass * theta).sum(axis=1)
        variance = (self.mass * (theta - mean[:, None]) ** 2).sum(axis=1)
        value = mean + self.future_weight * variance**2 / (mean * (1 - mean))
        # Ties have no decision-theoretic preference; randomize reproducibly.
        order = list(range(self.n_items))
        Random(f"{self.seed!r}:{candidate_id!r}").shuffle(order)
        priority = np.round(value, 12)
        if self.risk_limit is None:
            return sorted((i for i in order if value[i] > self.price), key=lambda i: -priority[i])[
                : self.cap
            ]
        ordered = sorted(order, key=lambda i: -priority[i])
        remaining = np.r_[value[ordered].sum(), value[ordered].sum() - np.cumsum(value[ordered])]
        count = int(np.count_nonzero(remaining > self.risk_limit * self.n_items))
        return ordered[: min(count, self.cap)]

    def observe(self, candidate_id, parent_id, ids, scores, parent_estimate):
        ids = list(ids)
        values = np.asarray(scores, dtype=float)
        if (
            candidate_id in self.ages
            or len(ids) != len(set(ids))
            or values.shape != (len(ids),)
            or not np.isin(values, (0, 1)).all()
            or any(type(i) is not int or not 0 <= i < self.n_items for i in ids)
        ):
            raise ValueError("Expected one binary observation per purchased item")
        if parent_id is None:
            if self.ages or len(ids) != self.n_items:
                raise ValueError("Initial candidate must be fully observed")
            estimate = np.zeros(self.n_items)
            ages = np.zeros(self.n_items, dtype=int)
            likelihood = np.where(values[:, None] == 1, self.q, 1 - self.q)
        else:
            if parent_id not in self.ages:
                raise ValueError("Unknown parent")
            estimate = np.asarray(parent_estimate, dtype=float).copy()
            if estimate.shape != (self.n_items,) or not np.isin(estimate, (0, 1)).all():
                raise ValueError("Expected binary parent estimates")
            ages = self.ages[parent_id] + 1
            theta = self._mismatch(parent_id, estimate, ids)
            likelihood = np.where(values[:, None] != estimate[ids, None], theta, 1 - theta)
        updated = self.mass[ids] * likelihood
        self.mass[ids] = updated / updated.sum(axis=1, keepdims=True)
        estimate[ids] = values
        ages[ids] = 0
        self.ages[candidate_id] = ages
        return estimate


# Frozen by calibrating mean development workload to about 60 purchases/child.
FROZEN_METHOD = (
    BayesianValueSampler,
    {"risk_limit": 0.135, "future_weight": 4.0, "cap_multiplier": 5.0},
)
