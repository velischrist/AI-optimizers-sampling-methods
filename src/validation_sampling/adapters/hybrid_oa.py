"""GEPA / optimize_anything attachment for validation_sampling.hybrid (racing + volatility top-up).

Same transport, budget accounting and selection override as RacingOA. Adds the parent link GEPA chooses
(on_candidate_selected), which the top-up carries from. Attach ``parent_callback()`` to GEPA's callbacks.
In mode='volatility' (the partner's sampler as control) there is no racing incumbent, so GEPA's own pick
(highest stored mean) is used. Use cache_evaluation=False, parallel=False, no merge.
"""
from __future__ import annotations

from validation_sampling.adapters.racing_oa import RacingOA
from validation_sampling.hybrid import HybridValidation


class HybridOA(RacingOA):
    imputed_note = 'not measured: carried from the parent (racing imputation if no parent), no rollout'

    def __init__(self, valset, evaluate_fn, *, max_metric_calls, score_bounds=(0., 1.), workers=1, seed=0,
                 topup=120, mode='hybrid', **race_options):
        super().__init__(valset, evaluate_fn, max_metric_calls=max_metric_calls, score_bounds=score_bounds,
                         workers=workers, seed=seed, **(race_options if mode == 'hybrid' else {}))
        self.race = HybridValidation(self.N, topup=topup, mode=mode, seed=seed,
                                     **(race_options if mode == 'hybrid' else {}))
        self.history = self.race.history
        self.parent_index = None

    def set_parent(self, idx):
        if type(idx) is not int or not 0 <= idx < len(self.race.order):
            raise ValueError('Parent must be an evaluated program index')
        self.parent_index = idx

    def parent_callback(self):
        outer = self

        class ParentCallback:
            def on_candidate_selected(self, event):
                outer.set_parent(event['candidate_idx'])
        return ParentCallback()

    def _score_round(self, key, runner):
        parent = None
        if self.race.order:
            if self.parent_index is None:
                raise RuntimeError('Missing parent for a child validation; attach parent_callback()')
            parent = self.race.order[self.parent_index]
        self.parent_index = None
        # GEPA can admit a proposal whose text equals an earlier program's, as a new program index. Key each
        # evaluation as '<text key>#<program index>' so duplicates stay distinct and order[i] is GEPA program i.
        rkey = f'{key}#{len(self.race.order)}'
        self.candidates[rkey] = self.candidates[key]
        return self.race.evaluate(rkey, parent, runner, self.can_spend)
