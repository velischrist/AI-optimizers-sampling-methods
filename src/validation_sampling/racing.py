"""Paired racing with close-call confirmation: a host-agnostic validation sampler.

Each new candidate (the challenger) is scored item by item in one fixed order,
shared by every candidate so that comparisons are paired. After ``min_items``
items, and then every ``block`` items, the paired difference to the incumbent is
tested; the challenger is stopped ("raced out") once

    mean(challenger - incumbent) + z * SE < 0.

A challenger that finishes the full pass is compared with the incumbent. If the
two are within ``close_delta`` (a close call), both are given a second full pass
before deciding, so a single noisy pass neither crowns nor discards a candidate.
Clear wins and clear losses are not repeated.

Hosts still need a full score vector. Raced-out items are imputed as the
incumbent's item score plus the challenger's observed mean paired difference,
clipped to [0, 1]. The imputed mean is guaranteed below the incumbent's, so an
imputed candidate cannot become the best by imputation alone.

Origin: experiments/racing_replay (offline replay on the HotpotQA oracle):
z=1, delta=0.02 matched full evaluation at about 49% of the rollouts; z=2 matched
full evaluation twice at about 47% of its cost. Scores are normalized to [0, 1].

Usage (any optimizer):

    race = RacingValidation(n_items)
    result = race.evaluate(key, run_items)   # run_items(list[int]) -> list[float]
    result.scores                            # length-n vector to hand the host
    race.incumbent_key                       # the race's current selection
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Hashable, Sequence

import numpy as np

RunItems = Callable[[Sequence[int]], Sequence[float]]
CanSpend = Callable[[int], bool]


@dataclass
class RaceResult:
    key: Hashable
    scores: np.ndarray            # length n, in [0, 1]: measured means and imputed values
    passes: np.ndarray            # rollouts of THIS candidate per item (0 = imputed)
    raced_out: bool
    confirmed: bool               # a second pass was run for this candidate
    became_incumbent: bool
    cost: int                     # all rollouts spent, including any incumbent re-measure
    incumbent_rollouts: np.ndarray  # rollouts spent re-measuring the incumbent, per item
    record: dict = field(default_factory=dict)


class RacingValidation:
    def __init__(self, n_items: int, *, z: float = 1.0, close_delta: float = .02,
                 min_items: int = 20, block: int = 10, warmup: int = 1, confirm: bool = True,
                 seed: int = 0, priority: Sequence[float] | None = None):
        if n_items < 1 or block < 1 or min_items < 1 or warmup < 1:
            raise ValueError('Invalid racing design')
        if not np.isfinite(z) or z < 0 or not np.isfinite(close_delta) or close_delta < 0:
            raise ValueError('z and close_delta must be finite and non-negative')
        self.N = int(n_items)
        self.z, self.close_delta = float(z), float(close_delta)
        self.min_items, self.block = min(int(min_items), self.N), int(block)
        self.warmup, self.confirm = int(warmup), bool(confirm)
        rng = np.random.default_rng(seed)
        if priority is None:
            self.order = rng.permutation(self.N)
        else:
            pr = np.asarray(priority, float)
            if pr.shape != (self.N,) or not np.isfinite(pr).all():
                raise ValueError('priority must be one finite value per item')
            # highest priority first; random tie-break keeps equal items unordered
            self.order = np.lexsort((rng.random(self.N), -pr))
        self.round = 0
        self.incumbent_key = None
        self._inc_runner: RunItems | None = None
        self._inc_sum = np.zeros(self.N)     # incumbent per-item outcome sums
        self._inc_passes = 0
        self.history: list[dict] = []

    # ------------------------------------------------------------------ helpers
    @property
    def incumbent_scores(self) -> np.ndarray:
        return self._inc_sum / max(self._inc_passes, 1)

    @property
    def incumbent_estimate(self) -> float:
        return float(self.incumbent_scores.mean())

    @property
    def first_pass_cost(self) -> int:
        """Most rollouts the next candidate's first pass can use."""
        return self.N

    def _run(self, runner: RunItems, items) -> np.ndarray:
        items = [int(i) for i in items]
        y = np.asarray(runner(items), float)
        if y.shape != (len(items),) or not np.isfinite(y).all() or (y < 0).any() or (y > 1).any():
            raise ValueError('run_items must return one score in [0, 1] per item')
        return y

    def _stop(self, d: np.ndarray) -> bool:
        n = len(d)
        sd = d.std(ddof=1) if n > 1 else 0.
        se = sd / np.sqrt(n) if sd > 0 else 1. / n
        return bool(d.mean() + self.z * se < 0)

    # ---------------------------------------------------------------- evaluate
    def evaluate(self, key: Hashable, run_items: RunItems, can_spend: CanSpend | None = None) -> RaceResult:
        """Score one candidate. ``run_items(items)`` must run ONE fresh rollout per listed
        item and return its scores in [0, 1]. ``can_spend(k)`` gates optional rollouts
        (the confirmation pass); the first pass is assumed affordable."""
        can_spend = can_spend or (lambda k: True)
        self.round += 1
        y = np.full(self.N, np.nan)
        passes = np.zeros(self.N, int)
        inc_extra = np.zeros(self.N, int)
        record = dict(round=self.round, key=str(key), incumbent_before=str(self.incumbent_key))

        racing = self.incumbent_key is not None and self.round > self.warmup
        n_done = 0
        raced_out = False
        bounds = list(range(self.min_items, self.N, self.block)) + [self.N]
        if not racing:
            bounds = [self.N]
        inc = self.incumbent_scores
        for end in bounds:
            items = self.order[n_done:end]
            if len(items):
                y[items] = self._run(run_items, items)
                passes[items] = 1
            n_done = end
            if racing and end < self.N:
                seen = self.order[:end]
                if self._stop(y[seen] - inc[seen]):
                    raced_out = True
                    break
        cost = int(passes.sum())
        confirmed = became = False

        if raced_out:
            seen = self.order[:n_done]
            dbar = float((y[seen] - inc[seen]).mean())
            rest = self.order[n_done:]
            y[rest] = np.clip(inc[rest] + dbar, 0., 1.)
            if y.mean() >= self.incumbent_estimate:
                y[rest] = 0.   # clipping can lift the mean; never let imputation tie or win
            record.update(stopped_after=n_done, paired_mean_diff=dbar)
        else:
            est = float(y.mean())
            close = (racing and self.confirm
                     and abs(est - self.incumbent_estimate) <= self.close_delta)
            if close:
                need = self.N + (self.N if self._inc_passes < 2 else 0)
                if can_spend(need):
                    y2 = self._run(run_items, range(self.N))
                    y = (y + y2) / 2
                    passes += 1
                    cost += self.N
                    if self._inc_passes < 2:
                        self._inc_sum += self._run(self._inc_runner, range(self.N))
                        self._inc_passes += 1
                        inc_extra += 1
                        cost += self.N
                    confirmed = True
                else:
                    record['confirm_skipped'] = 'budget'
            if self.incumbent_key is None or y.mean() > self.incumbent_estimate:
                became = True
                self.incumbent_key = key
                self._inc_runner = run_items
                self._inc_sum = y * passes
                self._inc_passes = int(passes.max())
            record.update(first_pass_estimate=est, close_call=bool(close))
        record.update(raced_out=raced_out, confirmed=confirmed, became_incumbent=became,
                      estimate=float(y.mean()), incumbent_estimate=self.incumbent_estimate,
                      incumbent_after=str(self.incumbent_key), cost=cost,
                      measured_items=int((passes > 0).sum()))
        self.history.append(record)
        return RaceResult(key, y, passes, raced_out, confirmed, became, cost, inc_extra, record)
