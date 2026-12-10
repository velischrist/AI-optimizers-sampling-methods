"""Serial GEPA attachment for frozen, calibrated validation allocation.

Use cache_evaluation=False, parallel=False, default single-proposal sampling,
no merge/refiner, fresh run directory. Unsupported overlapping evaluations fail
explicitly. The full-vector host mean/Pareto rules are inherited unchanged.
"""
import numpy as np
from validation_sampling.adapters.optimize_anything import OAOnlinePlane,candidate_key

class StratifiedOA(OAOnlinePlane):
    def __init__(self,model,valset,evaluate_fn,*,budget_per_candidate,mode='repeat_only',seed=0,max_metric_calls,score_bounds=(0.,1.)):
        super().__init__(None,valset,evaluate_fn,max_metric_calls)
        self.score_low,self.score_high=map(float,score_bounds)
        self.score_scale=self.score_high-self.score_low
        if not np.isfinite([self.score_low,self.score_high]).all() or self.score_scale<=0:
            raise ValueError('Invalid score bounds')
        if mode not in ('uniform','repeat_only','skip_guarded','twin'):raise ValueError(mode)
        self.model=model;self.budget=int(budget_per_candidate);self.mode=mode
        if len(valset)!=model.N or self.budget>max_metric_calls:raise ValueError('Invalid budget or validation size')
        self.rng=np.random.default_rng(seed);self.active=None;self.remaining=set()
        self.history=[];self.rollouts=[];self.state=None

    def _begin(self):
        if self.remaining:raise RuntimeError('Overlapping or cached validation is unsupported')
        if self.mode=='uniform':p=self.model.uniform(self.budget,self.rng)
        else:p=self.model.plan(self.budget,self.rng,repeat_only=self.mode=='repeat_only',min_inclusion=.25 if self.mode=='skip_guarded' else 0.,twin=self.mode=='twin')
        self.active=p;self.remaining=set(range(self.model.N))
        self.history.append(dict(counts=p.counts.tolist(),cost=p.cost,inclusion=p.inclusion.tolist()))

    def evaluator(self,candidate,example):
        i=self._val_index.get(id(example))
        if i is None:
            self.stats['passthrough_calls']+=1
            return self.evaluate_fn(candidate,example)
        if i not in self.remaining:raise RuntimeError('Missing plan or duplicate validation item')
        self.remaining.remove(i);p=self.active;r=int(p.counts[i]);scores=[];info={}
        for _ in range(r):
            s,info=self.evaluate_fn(candidate,example);s=float(s)
            if not np.isfinite(s) or not self.score_low<=s<=self.score_high:raise ValueError('Expected bounded raw reward')
            s=(s-self.score_low)/self.score_scale
            scores.append(s);self.rollouts.append((candidate_key(candidate),i,s))
        self.stats['val_calls']+=1;self.stats['val_rollouts']+=r
        self.stats['val_skipped']+=int(r==0);self._pending_charge+=r-1
        self._charge_trackers(r-1)
        value=float(p.baseline[i]+(np.mean(scores)-p.baseline[i])/p.inclusion[i]) if r else float(p.baseline[i])
        value=self.score_low+self.score_scale*value
        info=dict(info);info.update(score=value,validation_rollouts=r,inclusion=float(p.inclusion[i]))
        return value,info

    def stop(self,state,reserve_nonval=6):
        self._flush(state);self.state=state
        self.final_tracker_usage=[t._used for t in self._trackers()]
        return self.budget_left(state)<self.budget+reserve_nonval

    def policy(self):
        from gepa.strategies.eval_policy import FullEvaluationPolicy
        outer=self
        class Policy(FullEvaluationPolicy):
            def get_seed_eval_batch(self,loader):
                outer._begin();return list(loader.all_ids())
            def get_eval_batch(self,loader,state,target_program_idx=None):
                outer._flush(state)
                if outer.budget_left(state)<outer.budget:raise RuntimeError('Insufficient budget for complete validation')
                outer._begin();return list(loader.all_ids())
            def get_valset_score(self,program_idx,state):
                outer._flush(state);return super().get_valset_score(program_idx,state)
        return Policy()
