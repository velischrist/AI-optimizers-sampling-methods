"""Attach OnlinePlane (validation skip / repeat) to optimize_anything / gepa.

Two attachment points, both public:

  evaluator       wraps the user's evaluate(candidate, example). This is where the
                  plan is executed: a skipped validation item returns its substitute
                  with NO rollout, a repeated one runs r times and returns the mean.
                  Every real validation rollout is written to the plane's ledger.
                  Any other example (the host's training minibatches) passes
                  straight through, untouched and unrecorded.
  val policy      EngineConfig(val_evaluation_policy=...). Returns the FULL val id
                  list, so the host receives a full-length vector exactly as on the
                  GEPA-artifact path and its own argmax and Pareto front are used
                  unmodified. It fixes one plan per round and corrects the budget.

Why the full id list rather than a subset. A subset policy makes the engine
score each candidate by its mean over MEASURED items (FullEvaluationPolicy.
get_best_program), which is not comparable across candidates once the skip set
varies. The earlier make_online_policy inherited exactly that. Handing back the
full list keeps comparison on one scale without overriding any host rule.

Budget. The host keeps TWO counters and both must equal rollouts executed:

  engine counter  state.total_num_evals; bills one per cache-miss val id. The
                  wrapper accrues r_i - 1 per call and flushes it on the main
                  thread at the next policy call.
  eval-server     gepa.oa.budget.BudgetTracker (current gepa only); counts calls
  tracker         to the evaluator and raises BudgetExhausted at the cap. It checks
                  before calling the wrapper and records one after, so the wrapper
                  adjusts it by r_i - 1 IMMEDIATELY (a skipped item is refunded
                  before it is recorded). A deferred refund would come too late:
                  heavy skipping would otherwise exhaust the tracker mid-evaluation
                  while the engine believes budget remains.

Each plan is capped at the smaller remaining budget of the two (repeats are
trimmed first), so a repeat-heavy plan cannot overrun the cap mid-evaluation.
"""
from __future__ import annotations

import hashlib
import json
import threading
import weakref

from typing import Any
OnlinePlane = Any

# Every gepa eval-server BudgetTracker created in this process, in creation order.
_TRACKERS: list = []


def _hook_budget_trackers() -> bool:
    """Record each BudgetTracker as it is created. False on gepa versions without one."""
    try:
        from gepa.oa import budget as _budget
    except Exception:
        return False
    cls = _budget.BudgetTracker
    if not getattr(cls, "_validation_sampling_hooked", False):
        orig_init = cls.__init__

        def _init(self, *a, **kw):
            orig_init(self, *a, **kw)
            _TRACKERS.append(weakref.ref(self))

        cls.__init__ = _init
        cls._validation_sampling_hooked = True
    return True


def candidate_key(candidate) -> str:
    blob = json.dumps(candidate, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:12]


class OAOnlinePlane:
    def __init__(self, plane: OnlinePlane, valset, evaluate_fn,
                 max_metric_calls: int | None = None):
        self.plane = plane
        self.max_metric_calls = max_metric_calls
        self._has_tracker = _hook_budget_trackers()
        self._tracker_from = len(_TRACKERS)     # trackers created from here on are this run's
        self.evaluate_fn = evaluate_fn
        # the host passes the SAME example objects it was given, so identity tells
        # a validation item from anything else (a training minibatch item)
        self._val_index = {id(ex): i for i, ex in enumerate(valset)}
        self._lock = threading.Lock()
        self._pending_charge = 0
        self.stats = {"val_calls": 0, "val_rollouts": 0, "val_skipped": 0,
                      "passthrough_calls": 0, "charge_flushed": 0}
        self.skipped_log: list[tuple] = []        # (candidate, item, value, P(skip) at plan time)

    # ----------------------------------------------------------- evaluator
    def evaluator(self, candidate, example):
        i = self._val_index.get(id(example))
        if i is None:                              # not validation: hands off
            with self._lock:
                self.stats["passthrough_calls"] += 1
            return self.evaluate_fn(candidate, example)
        ck = candidate_key(candidate)

        plan = self.plane.plan
        r = 1 if plan is None else plan.get(i, 1)
        with self._lock:
            self.stats["val_calls"] += 1
            self._pending_charge += r - 1          # the engine billed exactly 1
        self._charge_trackers(r - 1)               # before the server records its 1
        if r == 0:
            v = self.plane.substitute(i)
            with self._lock:
                self.stats["val_skipped"] += 1
                pr = self.plane.prob[i] if i < len(self.plane.prob) else (None, None, None)
                self.skipped_log.append((candidate, i, v,
                                         "twin" if self.plane.cfg.twin else f"p_skip={pr[0]:.3f}"
                                         if pr[0] is not None else "rule"))
            return v, {"score": v, "_validation_sampling": "skipped: running mean substituted, "
                                                  "no rollout executed"}
        scores, first_info = [], None
        for _ in range(r):
            s, info = self.evaluate_fn(candidate, example)
            s = float(s)
            self.plane.record(i, ck, s)
            scores.append(s)
            if first_info is None:
                first_info = info
        with self._lock:
            self.stats["val_rollouts"] += r
        mean = sum(scores) / r
        info = dict(first_info) if isinstance(first_info, dict) else {"info": first_info}
        info["score"] = mean
        if r > 1:
            info["_validation_sampling"] = f"mean of {r} runs: {scores}"
        return mean, info

    def _trackers(self):
        return [t for t in (r() for r in _TRACKERS[self._tracker_from:]) if t is not None]

    def _charge_trackers(self, delta: int):
        """Make the eval-server tracker count rollouts, not calls (see module doc)."""
        if not delta:
            return
        for t in self._trackers():
            with t._lock:
                t._used = max(0, t._used + delta)

    def budget_left(self, state) -> int | None:
        """Rollouts the next validation evaluation may spend, by the stricter counter."""
        left = []
        for t in self._trackers():
            if t.max_evals is not None:
                left.append(t.max_evals - t._used)
        if self.max_metric_calls is not None:
            with self._lock:
                pending = self._pending_charge
            left.append(self.max_metric_calls - state.total_num_evals - pending)
        return max(0, min(left)) if left else None

    def _flush(self, state):
        with self._lock:
            c, self._pending_charge = self._pending_charge, 0
        if c:
            state.increment_evals(c)
            with self._lock:
                self.stats["charge_flushed"] += c

    # ----------------------------------------------------------- val policy
    def policy(self):
        from gepa.strategies.eval_policy import FullEvaluationPolicy
        outer = self

        class OnlinePlanePolicy(FullEvaluationPolicy):
            def get_eval_batch(self, loader, state, target_program_idx=None):
                outer._flush(state)
                outer.plane.plan_val(budget_left=outer.budget_left(state))
                outer.plane.commit_eval()
                return list(loader.all_ids())

            def get_valset_score(self, program_idx, state):
                outer._flush(state)
                return super().get_valset_score(program_idx, state)

        return OnlinePlanePolicy()

    def summary(self) -> dict:
        return {"config": self.plane.config_dict(), "adapter": dict(self.stats),
                "history": self.plane.history}
