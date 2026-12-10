"""Racing with parent-carry estimates and a volatility top-up for GEPA.

Racing selects the incumbent using measured scores. Stopped challengers retain
measured cells and copy unmeasured cells from their parent, then receive volatility-
selected measurements up to ``topup`` distinct items, budget permitting. Without
parent links the evaluator retains racing's own imputation instead of parent carry.
The top-up changes item estimates but never racing's winner.

``mode='volatility'`` disables racing: every child receives ``topup`` measurements,
20% uniform and the rest selected by volatility. The host selects the highest mean.

Usage:
    evaluator = HybridValidation(n_items, topup=120)
    result = evaluator.evaluate(key, parent_key, run_items)
    scores = result.scores
"""
from __future__ import annotations

from typing import Hashable

import numpy as np

from validation_sampling.racing import CanSpend, RaceResult, RacingValidation, RunItems
from validation_sampling.parent_carry import AdaptiveRepairSampler


class HybridValidation:
    MODES = ('hybrid', 'volatility')

    def __init__(self, n_items: int, *, topup: int = 120, mode: str = 'hybrid', seed: int = 0,
                 exploration: float = .2, **race_options):
        if mode not in self.MODES:
            raise ValueError(f'mode must be one of {self.MODES}')
        if type(topup) is not int or not 0 <= topup <= n_items or (mode == 'volatility' and topup < 1):
            raise ValueError('topup must be an int in [0, n_items] (>= 1 for volatility)')
        self.N, self.topup, self.mode = int(n_items), topup, mode
        self.race = RacingValidation(self.N, seed=seed, **race_options) if mode == 'hybrid' else None
        self.vol = (AdaptiveRepairSampler(self.N, topup, seed, method='volatility', exploration=exploration)
                    if mode == 'volatility' else None)
        self.mass = np.zeros(self.N)      # measured cells per item, all candidates (hybrid priority)
        self.total = np.zeros(self.N)     # sum of measured scores per item
        self.vectors: dict = {}           # key -> the vector handed to the host
        self.order: list = []             # keys in evaluation order (host program index)
        self.history: list[dict] = []
        self.round = 0

    # interface shared with RacingValidation (used by the GEPA plugin)
    @property
    def incumbent_key(self):
        return self.race.incumbent_key if self.race else None

    @property
    def first_pass_cost(self) -> int:
        return self.N if (self.race or not self.order) else self.topup

    def priority(self) -> np.ndarray:
        q = (1 + self.total) / (2 + self.mass)
        return 2 * q * (1 - q)

    def _run(self, runner, items):
        items = [int(i) for i in items]
        y = np.asarray(runner(items), float)
        if y.shape != (len(items),) or not np.isfinite(y).all() or (y < 0).any() or (y > 1).any():
            raise ValueError('run_items must return one score in [0, 1] per item')
        return y

    def evaluate(self, key: Hashable, parent_key: Hashable | None, run_items: RunItems,
                 can_spend: CanSpend | None = None) -> RaceResult:
        can_spend = can_spend or (lambda k: True)
        if key in self.vectors:
            raise ValueError('Candidate already evaluated')
        if parent_key is not None and parent_key not in self.vectors:
            raise ValueError('Parent must have been evaluated first')
        self.round += 1
        r = self._volatility(key, parent_key, run_items) if self.mode == 'volatility' else \
            self._hybrid(key, parent_key, run_items, can_spend)
        measured = r.passes > 0
        self.mass[measured] += 1
        self.total[measured] += r.scores[measured]
        self.vectors[key] = r.scores.copy()
        self.order.append(key)
        r.record.update(mode=self.mode, parent=str(parent_key), measured_items=int(measured.sum()),
                        carried_items=int((~measured).sum()), estimate=float(r.scores.mean()))
        self.history.append(r.record)
        return r

    def _hybrid(self, key, parent_key, run_items, can_spend):
        r = self.race.evaluate(key, run_items, can_spend)
        r.record['race_round'] = r.record.pop('round', None)
        if not r.raced_out:
            return r
        measured = r.passes > 0
        source = 'parent' if parent_key is not None else 'race_imputation'
        # no parent: r.scores already holds racing's imputation (incumbent + paired difference) for unmeasured items
        base = self.vectors[parent_key] if parent_key is not None else r.scores
        y = np.asarray(base, float).copy()
        y[measured] = r.scores[measured]
        extra = []
        need = self.topup - int(measured.sum())
        if need > 0:
            pri = self.priority()
            pri[measured] = -np.inf
            cand = np.lexsort((np.arange(self.N), -pri))[:need]   # highest volatility, stable tie-break
            extra = [int(i) for i in cand]
            if can_spend(len(extra)):
                y[extra] = self._run(run_items, extra)
                r.passes[extra] = 1
                r.cost += len(extra)
            else:
                r.record['topup_skipped'] = 'budget'
                extra = []
        r.scores = y
        # record['cost'] was written by the race before the top-up; keep it equal to the rollouts actually spent
        r.record.update(carry_source=source, topup_items=len(extra), cost=r.cost)
        return r

    def _volatility(self, key, parent_key, run_items):
        idx = len(self.order)
        if not self.order:
            ids = list(range(self.N)); parent = None; pidx = None
        else:
            if parent_key is None:
                raise ValueError('volatility mode needs the parent of every child')
            pidx = self.order.index(parent_key)
            parent = self.vectors[parent_key]
            ids = self.vol.select(idx, pidx, parent.copy())
        y = self._run(run_items, ids)
        est = self.vol.observe(idx, pidx, ids, y, parent)
        passes = np.zeros(self.N, int); passes[ids] = 1
        rec = dict(round=self.round, key=str(key))
        return RaceResult(key, np.asarray(est, float), passes, False, False, False, len(ids),
                          np.zeros(self.N, int), rec)
