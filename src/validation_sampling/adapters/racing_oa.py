"""GEPA / optimize_anything attachment for paired racing (validation_sampling.racing).

The policy returns the full validation id list, so the host still receives a
full-length score vector. On the first validation call of a round the adapter
runs the whole race for that candidate (blocks of items run in parallel with
``workers`` threads), then serves every item from that result.

Budget: the engine bills one call per validation id. Each item is charged its
actual rollouts minus one (refunds for raced-out items, extra for confirmation
passes and incumbent re-measures), through the same pending-charge and tracker
paths as the other adapters, so engine and tracker counters equal real rollouts.

Selection: GEPA's own final pick is the highest stored mean. A confirmed close
call can leave the stored incumbent vector at one pass while the race compared
two-pass estimates, so the two picks can differ. ``incumbent_candidate`` is the
race's pick; the policy also reports it from ``get_best_program``. The experiment
runner returns and audits the race's pick and records the host's pick beside it.
Use cache_evaluation=False, parallel=False, no merge.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context

import numpy as np

from validation_sampling.adapters.optimize_anything import OAOnlinePlane, candidate_key
from validation_sampling.racing import RacingValidation


class RacingOA(OAOnlinePlane):
    def __init__(self, valset, evaluate_fn, *, max_metric_calls, score_bounds=(0., 1.),
                 workers=1, seed=0, **race_options):
        super().__init__(None, valset, evaluate_fn, max_metric_calls)
        self.valset = list(valset)
        self.score_low, self.score_high = map(float, score_bounds)
        self.score_scale = self.score_high - self.score_low
        if not np.isfinite([self.score_low, self.score_high]).all() or self.score_scale <= 0:
            raise ValueError('Invalid score bounds')
        if workers < 1:
            raise ValueError('workers must be positive')
        self.workers = int(workers)
        self.race = RacingValidation(len(self.valset), seed=seed, **race_options)
        self.N = self.race.N
        self.remaining = set()
        self.result = None
        self.round_key = None
        self.candidates = {}          # key -> candidate, for the race's pick
        self.infos = {}
        self.attributed = None
        self.history = self.race.history
        self.rollouts = []
        self.state = None
        self.stats['val_imputed'] = 0
        self.stats['confirmations'] = 0

    # ------------------------------------------------------------- properties
    @property
    def next_cost(self):
        return self.race.first_pass_cost

    @property
    def incumbent_candidate(self):
        return self.candidates.get(self.race.incumbent_key)

    def _spent(self):
        with self._lock:
            return self.stats['val_rollouts'] + self.stats['passthrough_calls']

    def can_spend(self, k):
        return self.max_metric_calls is None or self._spent() + k <= self.max_metric_calls

    def _score_round(self, key, runner):
        """Score one candidate with the sampler core. Subclasses add context (e.g. the parent)."""
        return self.race.evaluate(key, runner, self.can_spend)

    imputed_note = 'raced out: imputed from incumbent plus paired difference, no rollout'

    # ------------------------------------------------------------- execution
    def _map(self, jobs):
        if self.workers == 1 or len(jobs) == 1:
            return [self.evaluate_fn(c, ex) for c, ex in jobs]
        with ThreadPoolExecutor(max_workers=min(self.workers, len(jobs))) as pool:
            futures = [pool.submit(copy_context().run, self.evaluate_fn, c, ex) for c, ex in jobs]
            try:
                return [f.result() for f in futures]
            except BaseException:
                for f in futures:
                    f.cancel()
                raise

    def _runner(self, candidate, key):
        def run_items(items):
            if not self.can_spend(len(items)):
                raise RuntimeError('Racing block would exceed the validation budget')
            out = self._map([(candidate, self.valset[i]) for i in items])
            scores = []
            for i, (s, info) in zip(items, out):
                s = float(s)
                if not np.isfinite(s) or not self.score_low <= s <= self.score_high:
                    raise ValueError('Expected bounded raw reward')
                s = (s - self.score_low) / self.score_scale
                scores.append(s)
                self.rollouts.append((key, i, s))
                self.attributed[i] += 1
                if key == self.round_key and i not in self.infos:
                    self.infos[i] = info
            with self._lock:
                self.stats['val_rollouts'] += len(items)
            return scores
        return run_items

    def _begin(self):
        if self.remaining:
            raise RuntimeError('Overlapping or cached validation is unsupported')
        self.remaining = set(range(self.N))
        self.result = None
        self.round_key = None
        self.infos = {}
        self.attributed = np.zeros(self.N, int)

    def evaluator(self, candidate, example):
        i = self._val_index.get(id(example))
        if i is None:
            with self._lock:
                self.stats['passthrough_calls'] += 1
            return self.evaluate_fn(candidate, example)
        if i not in self.remaining:
            raise RuntimeError('Missing round or duplicate validation item')
        key = candidate_key(candidate)
        if self.result is None:
            self.round_key = key
            self.candidates[key] = candidate
            # the incumbent's runner re-measures the incumbent's own items later
            self.result = self._score_round(key, self._runner(candidate, key))
            self.stats['confirmations'] += int(self.result.confirmed)
            self.stats['val_imputed'] += int((self.result.passes == 0).sum())
        elif key != self.round_key:
            raise RuntimeError('Overlapping candidate validation is unsupported')
        self.remaining.remove(i)
        r = int(self.attributed[i])
        with self._lock:
            self.stats['val_calls'] += 1
            self.stats['val_skipped'] += int(self.result.passes[i] == 0)
            self._pending_charge += r - 1
        self._charge_trackers(r - 1)
        value = self.score_low + self.score_scale * float(self.result.scores[i])
        info = dict(self.infos.get(i) or {}) if isinstance(self.infos.get(i), dict) else {}
        info.update(score=value, validation_rollouts=int(self.result.passes[i]),
                    raced_out=bool(self.result.raced_out))
        if self.result.passes[i] == 0:
            info['_validation_sampling'] = self.imputed_note
        return value, info

    # ----------------------------------------------------------------- policy
    def policy(self):
        from gepa.strategies.eval_policy import FullEvaluationPolicy
        outer = self

        class RacingPolicy(FullEvaluationPolicy):
            def get_seed_eval_batch(self, loader):
                outer._begin()
                return list(loader.all_ids())

            def get_eval_batch(self, loader, state, target_program_idx=None):
                outer._flush(state)
                left = outer.budget_left(state)
                if left is not None and left < outer.next_cost:
                    raise RuntimeError('Insufficient budget for a racing first pass')
                outer._begin()
                return list(loader.all_ids())

            def get_valset_score(self, program_idx, state):
                outer._flush(state)
                return super().get_valset_score(program_idx, state)

            def get_best_program(self, state):
                inc = outer.incumbent_candidate
                if inc is not None:
                    for idx, cand in enumerate(state.program_candidates):
                        if cand == inc:
                            return idx
                return super().get_best_program(state)

        return RacingPolicy()
