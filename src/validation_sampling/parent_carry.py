"""Measured-only task acquisition using inherited-score repair probabilities.

Experimental policies share the historical baseline's parent-carry estimator.
No candidate outcomes are visible until ``observe`` receives purchased cells.
"""
from __future__ import annotations

import random
import numpy as np


class AdaptiveRepairSampler:
    """Rank tasks by historical diversity, surprise, or inherited-score hazard.

    ``method='repair'`` learns a per-task chance of an inherited score being
    wrong, conditional on its carried binary label, with pooled shrinkage.
    ``method='surprise'`` scores discrepancy between carried scores and an
    exponentially discounted outcome posterior. These are acquisition
    heuristics, not calibrated confidence intervals.
    """

    def __init__(self, n_items, budget, seed=0, *, method="repair",
                 exploration=0.2, decay=1.0, prior_strength=4.0,
                 mixture=0.5, age_power=0.0):
        if (type(n_items) is not int or n_items < 1 or type(budget) is not int
                or not 1 <= budget <= n_items or not 0 <= exploration <= 1
                or not 0 < decay <= 1 or prior_strength <= 0
                or not 0 <= mixture <= 1 or not 0 <= age_power <= 1):
            raise ValueError("Invalid dimensions or adaptive sampler parameters")
        if method not in {"volatility", "repair", "surprise", "age", "recent"}:
            raise ValueError("Unknown adaptive acquisition method")
        self.n_items, self.budget, self.seed = n_items, budget, seed
        self.method, self.exploration, self.decay = method, exploration, decay
        self.prior_strength, self.mixture, self.age_power = prior_strength, mixture, age_power
        self.mass = np.zeros(n_items)
        self.total = np.zeros(n_items)
        self.errors = np.zeros((2, n_items))
        self.exposures = np.zeros((2, n_items))
        self.ages = {}
        self.completed = set()

    def _parent(self, parent_id, parent_estimate):
        parent = np.asarray(parent_estimate, dtype=float)
        if parent.shape != (self.n_items,) or not np.all(np.isfinite(parent)) or np.any((parent < 0) | (parent > 1)):
            raise ValueError("Expected a finite parent score vector in [0, 1]")
        if parent_id not in self.completed:
            raise ValueError("Parent must have completed in this sampler")
        return parent

    def select(self, candidate_id, parent_id, parent_estimate):
        if candidate_id in self.completed:
            raise ValueError("Candidate has already completed")
        parent = self._parent(parent_id, parent_estimate)
        order = list(range(self.n_items))
        random.Random(f"{self.seed!r}:{candidate_id!r}").shuffle(order)
        explore = round(self.exploration * self.budget)
        q = (1 + self.total) / (2 + self.mass)
        volatility = 2 * q * (1 - q)
        age = self.ages[parent_id] + 1
        if self.method in {"volatility", "recent"}:
            priority = volatility
        elif self.method == "surprise":
            surprise = q * (1 - parent) + (1 - q) * parent
            priority = self.mixture * surprise + (1 - self.mixture) * volatility
        elif self.method == "age":
            priority = volatility * age ** self.age_power
        else:
            labels = (parent >= 0.5).astype(int)
            pooled = (1 + self.errors.sum(axis=1)) / (10 + self.exposures.sum(axis=1))
            idx = np.arange(self.n_items)
            repair = (self.errors[labels, idx] + self.prior_strength * pooled[labels]) / (
                self.exposures[labels, idx] + self.prior_strength)
            priority = self.mixture * repair + (1 - self.mixture) * volatility
            priority *= age ** self.age_power
        # Preserve historical floating-point behavior only for the exact control.
        # New heuristics should not systematically break mathematical ties by label.
        if self.method != "volatility":
            priority = np.round(priority, 12)
        return order[:explore] + sorted(order[explore:], key=lambda i: -priority[i])[:self.budget - explore]

    def observe(self, candidate_id, parent_id, ids, scores, parent_estimate):
        ids = list(ids)
        scores = np.asarray(scores, dtype=float)
        if (candidate_id in self.completed or len(set(ids)) != len(ids)
                or any(type(i) is not int or not 0 <= i < self.n_items for i in ids)
                or scores.shape != (len(ids),) or not np.all(np.isfinite(scores))
                or np.any((scores < 0) | (scores > 1))):
            raise ValueError("Invalid purchased outcomes or duplicate candidate")
        if parent_id is None:
            if self.completed or set(ids) != set(range(self.n_items)):
                raise ValueError("The first candidate must be fully observed")
            result = np.zeros(self.n_items)
            ages = np.zeros(self.n_items)
        else:
            parent = self._parent(parent_id, parent_estimate)
            result = parent.copy()
            ages = self.ages[parent_id] + 1
            labels = (parent[ids] >= 0.5).astype(int)
            self.errors *= self.decay
            self.exposures *= self.decay
            self.errors[labels, ids] += abs(scores - parent[ids])
            self.exposures[labels, ids] += 1
        result[ids] = scores
        ages[ids] = 0
        self.mass *= self.decay
        self.total *= self.decay
        self.mass[ids] += 1
        self.total[ids] += scores
        self.ages[candidate_id] = ages
        self.completed.add(candidate_id)
        return result


# Frozen after development on trajectories 10/11; no confirmation scores used.
METHODS = {
    "adaptive_surprise": (AdaptiveRepairSampler, {"method": "surprise", "mixture": 0.5}),
    "adaptive_repair": (AdaptiveRepairSampler, {"method": "repair", "mixture": 0.25,
                                              "prior_strength": 8.0}),
}
