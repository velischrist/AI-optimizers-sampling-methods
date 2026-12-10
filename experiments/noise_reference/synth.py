"""Matched synthetic worlds for data with only 1-2 rollouts per cell.

A per-cell success rate cannot be recovered from one rollout. Instead, sample worlds whose
summary structure matches the data:

    logit p[c, i] = s * beta[i] + theta[c] + gamma[c, i],   gamma ~ N(0, tau^2)

beta[i] is the logit of item i's mean. theta[c] is solved so each candidate's *expected* mean
(Gauss-Hermite expectation over gamma, independent of the world's own draw) equals its observed
mean shrunk for sampling noise. Solving it on the world's own gamma would tie the two item halves
together (a candidate lucky on one half would be unlucky on the other). (s, tau) are fitted so simulated data reproduce
two statistics of the real data: how often two rollouts of the same cell agree, and the
per-item variance across candidates of single rollouts. Each trial draws a fresh world.
"""
from __future__ import annotations

import numpy as np


def _sig(x):
    return 1. / (1. + np.exp(-x))


def stats(first, second_mask, second):
    """first: C x N first rollouts; second: C x N second rollouts where second_mask."""
    disagree = float((first[second_mask] != second[second_mask]).mean())
    spread = float(first.var(0, ddof=1).mean())
    return np.array([disagree, spread])


def split_half(first, rng, splits=200):
    """Mean correlation across candidates between accuracy on two random item halves (not fitted)."""
    C, N = first.shape
    r = []
    for _ in range(splits):
        perm = rng.permutation(N)
        a, b = first[:, perm[:N // 2]].mean(1), first[:, perm[N // 2:]].mean(1)
        if a.std() > 0 and b.std() > 0:
            r.append(np.corrcoef(a, b)[0, 1])
    return float(np.mean(r))


class World:
    def __init__(self, cells, n_items, seed=0, s_grid=None, tau_grid=None, sims=4):
        C, N = len(cells), n_items
        first = np.array([[cells[c][i][0] for i in range(N)] for c in range(C)], float)
        mask = np.array([[len(cells[c][i]) >= 2 for i in range(N)] for c in range(C)])
        second = np.array([[cells[c][i][1] if len(cells[c][i]) >= 2 else 0 for i in range(N)] for c in range(C)], float)
        allm = np.array([np.mean([np.mean(cells[c][i]) for c in range(C)]) for i in range(N)])
        n_i = C
        self.beta = np.log(np.clip(allm, .5 / n_i, 1 - .5 / n_i) / (1 - np.clip(allm, .5 / n_i, 1 - .5 / n_i)))
        # candidate means shrunk for sampling noise; noise level from cells with two rollouts
        within = float(((first - second) ** 2)[mask].mean() / 2) if mask.any() else .25
        ybar = first.mean(1)
        v = within / N
        lam = max(0., 1 - v / ybar.var(ddof=1)) if C > 1 else 1.
        self.target = ybar.mean() + lam * (ybar - ybar.mean())
        self.lam, self.within = lam, within
        self.C, self.N = C, N
        self.obs = stats(first, mask, second)
        self.mask = mask
        s_grid = s_grid if s_grid is not None else np.linspace(.5, 6., 23)
        tau_grid = tau_grid if tau_grid is not None else np.linspace(0., 6., 25)
        rng = np.random.default_rng(seed)
        x, w = np.polynomial.hermite_e.hermegauss(24)                         # E over gamma ~ N(0, 1)
        self._ref, self._ref_w = x, w / w.sum()
        self.first = first
        best = None
        for s in s_grid:
            for tau in tau_grid:
                sim = np.mean([self._sim_stats(s, tau, rng) for _ in range(sims)], 0)
                err = float((((sim - self.obs) / self.obs) ** 2).sum())
                if best is None or err < best[0]:
                    best = (err, s, tau, sim)
        self.err, self.s, self.tau, self.fit = best
        self.split_half_obs = split_half(first, np.random.default_rng(1))
        sims = [self.sample(rng) for _ in range(20)]
        self.split_half_fit = float(np.mean([split_half((rng.random(P.shape) < P).astype(float), rng, 20) for P in sims]))

    def sample(self, rng, s=None, tau=None):
        s = self.s if s is None else s; tau = self.tau if tau is None else tau
        theta = self._theta(s, tau)
        gamma = tau * rng.standard_normal((self.C, self.N))
        return _sig(s * self.beta[None, :] + theta[:, None] + gamma)

    def _theta(self, s, tau):
        key = (round(float(s), 6), round(float(tau), 6))
        cache = self.__dict__.setdefault('_theta_cache', {})
        if key not in cache:
            base = s * self.beta   # expected mean over gamma via the fixed reference draw
            def mean(th):
                return (_sig(base[None, :, None] + th[:, None, None] + tau * self._ref[None, None, :]) @ self._ref_w).mean(1)
            lo, hi = np.full(self.C, -15.), np.full(self.C, 15.)
            for _ in range(40):
                mid = (lo + hi) / 2
                below = mean(mid) < self.target
                lo = np.where(below, mid, lo); hi = np.where(below, hi, mid)
            cache[key] = (lo + hi) / 2
        return cache[key]

    def _sim_stats(self, s, tau, rng):
        P = self.sample(rng, s, tau)
        a = (rng.random(P.shape) < P).astype(float); b = (rng.random(P.shape) < P).astype(float)
        return stats(a, self.mask, b)

    def describe(self):
        return dict(s=float(self.s), tau=float(self.tau), fit_err=float(self.err), shrink_lambda=float(self.lam),
                    within_var=float(self.within), fitted_stats='[disagreement of two rollouts, per-item spread]',
                    observed=self.obs.tolist(), fitted=self.fit.tolist(),
                    split_half_observed=self.split_half_obs, split_half_world=self.split_half_fit)
