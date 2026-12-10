"""Fresh OA evaluations: parallel task executions, serial optimizer/sampler updates."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextvars import copy_context
from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
import time
import threading

import numpy as np

from validation_sampling.adapters.stratified_oa import StratifiedOA
from validation_sampling.adapters.racing_oa import RacingOA
from validation_sampling.adapters.hybrid_oa import HybridOA
from validation_sampling.stratified_validation import StratifiedValidation


class ExperimentFailure(BaseException):
    """Infrastructure failures must escape host/agent handlers that score Exception as zero."""


@dataclass
class RaceConfig:
    z: float = 1.0
    close_delta: float = .02
    min_items: int = 20
    block: int = 10
    warmup: int = 1
    confirm: bool = True


@dataclass
class ExperimentConfig:
    budget: int
    sampler: str = 'full'
    seed: int = 0
    max_proposals: int = 100
    reflection_minibatch_size: int = 3
    audit_reps: int = 2
    eval_workers: int = 1
    race: RaceConfig = field(default_factory=RaceConfig)
    topup: int = 120   # hybrid: measured items for a raced-out child; volatility: items per child


def evaluate_jobs(evaluate, jobs, workers):
    """Finish a fixed batch in parallel; return in submission order, never completion order."""
    if workers == 1:
        return [evaluate(*job) for job in jobs]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(copy_context().run, evaluate, *job) for job in jobs]
        try:
            # Notice failures immediately, cancel queued work, then drain running work
            # before the caller records final started-execution counts.
            for future in as_completed(futures):
                future.result()
            return [future.result() for future in futures]
        except BaseException:
            for future in futures:
                future.cancel()
            raise


class PlannedBatch:
    """Expand an already fixed plan, then feed its fresh results to the serial adapter."""
    def __init__(self, adapter, evaluate, workers, reserve):
        self.adapter, self.evaluate, self.workers, self.reserve = adapter, evaluate, workers, reserve

    def __call__(self, pairs):
        adapter = self.adapter
        jobs = []
        seen = set()
        val_candidate = None
        for candidate, example in pairs:
            i = adapter._val_index.get(id(example))
            if i is None:
                count = 1
            else:
                if i not in adapter.remaining or i in seen:
                    raise ExperimentFailure('Missing plan or duplicate validation item in batch')
                if val_candidate is not None and candidate != val_candidate:
                    raise ExperimentFailure('Overlapping candidate validation is unsupported')
                val_candidate = candidate
                seen.add(i)
                count = int(adapter.active.counts[i])
            jobs.extend([(candidate, example)] * count)
        self.reserve(len(jobs))
        results = iter(zip(jobs, evaluate_jobs(self.evaluate, jobs, self.workers)))
        def consume(candidate, example):
            (expected_candidate, expected_example), result = next(results)
            if candidate != expected_candidate or example is not expected_example:
                raise ExperimentFailure('Parallel results consumed out of plan order')
            return result
        original = adapter.evaluate_fn
        adapter.evaluate_fn = consume
        try:
            values = [adapter.evaluator(candidate, example) for candidate, example in pairs]
            if next(results, None) is not None:
                raise ExperimentFailure('Unconsumed parallel evaluations')
            return values
        finally:
            adapter.evaluate_fn = original


def write_json(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, default=str) + '\n')
    tmp.replace(path)


class ModelLedger:
    def __init__(self, out, max_calls=None):
        self.path = Path(out) / 'model_calls.jsonl'
        self.max_calls = max_calls
        self.started = 0
        self.phase = 'search'
        self.lock = threading.RLock()

    def begin(self, role, model):
        with self.lock:
            if self.max_calls is not None and self.started >= self.max_calls:
                raise ExperimentFailure('Model request cap reached')
            self.started += 1
            row = dict(request=self.started, role=role, phase=self.phase, model=model)
            self.add(dict(row, event='start'))
            return row

    def add(self, record):
        with self.lock:
            with self.path.open('a') as f:
                f.write(json.dumps(record, default=str) + '\n')


def make_lm(model, ledger, *, role, temperature, max_tokens, extra=None):
    """Record every provider attempt; no hidden retries or response caching."""
    import dspy
    import litellm
    import os
    class MeteredLM(dspy.LM):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._request_local = threading.local()

        @property
        def last_cost(self):
            return getattr(self._request_local, 'cost', 0.)

        def forward(self, prompt=None, messages=None, **kwargs):
            row = ledger.begin(role, self.model)
            start = time.monotonic()
            try:
                kwargs.pop('cache', None)
                response = super().forward(prompt=prompt, messages=messages, cache=False, **kwargs)
            except Exception as exc:
                ledger.add(dict(row, event='failure', error=type(exc).__name__))
                raise ExperimentFailure('Model transport failed: ' + type(exc).__name__) from None
            try:
                cost = litellm.completion_cost(completion_response=response)
            except Exception:
                cost = None
            self._request_local.cost = float(cost or 0.)
            usage = getattr(response, 'usage', None)
            ledger.add(dict(row, event='end', seconds=time.monotonic()-start, cost=cost,
                            usage=usage.model_dump() if hasattr(usage, 'model_dump') else {},
                            finish_reasons=[x.finish_reason for x in response.choices]))
            return response
    return MeteredLM(model, temperature=temperature, max_tokens=max_tokens,
                     cache=False, num_retries=0, api_key=os.environ.get('OPENAI_API_KEY'),
                     api_base=os.environ.get('OPENAI_BASE_URL'), **(extra or {}))


RACE_SAMPLERS = ('race', 'hybrid', 'volatility')
SAMPLERS = ('full',)

def run_experiment(benchmark, evaluate, config, out, *, reflection_lm=None,
                   custom_proposer=None, model_ledger=None, metadata=None, sampler_lm=None):
    """Run a paper evaluator with explicit rollout accounting."""
    from gepa.gepa_launcher import EngineConfig, GEPAConfig, ReflectionConfig, optimize_anything
    if config.sampler not in SAMPLERS + RACE_SAMPLERS:
        raise ValueError('Unknown sampler')
    if min(config.budget, config.max_proposals, config.reflection_minibatch_size, config.eval_workers)<1 or config.audit_reps<0:
        raise ValueError('Invalid experiment budget or audit settings')
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError('Use a fresh output directory; existing runs cannot be overwritten')
    data = benchmark.fixture
    val = data['validation']; n = len(val)
    phase = 'search'
    started = {'search': 0, 'audit': 0}
    execution_lock = threading.RLock()
    def append(record):
        with execution_lock:
            with (out/'evaluations.jsonl').open('a') as f:
                f.write(json.dumps(record, default=str)+'\n')
    def reserve(count):
        if phase == 'search' and started['search'] + count > config.budget:
            raise ExperimentFailure('Insufficient execution budget for complete batch')
    def measured(candidate, example):
        with execution_lock:
            reserve(1)
            started[phase] += 1
            row = dict(phase=phase, execution=started[phase], item=example['id'],
                       candidate_sha256=hashlib.sha256(str(candidate).encode()).hexdigest())
            append(dict(row, event='start', monotonic=time.monotonic()))
        try:
            score, info = evaluate(candidate, example)
            score = float(score)
            if not np.isfinite(score) or not benchmark.score_bounds[0] <= score <= benchmark.score_bounds[1]:
                raise ValueError('Task returned a score outside its declared bounds')
        except BaseException as exc:
            append(dict(row, event='failure', error=type(exc).__name__))
            if isinstance(exc, Exception):
                raise ExperimentFailure('Task evaluation failed: '+type(exc).__name__) from None
            raise
        append(dict(row, event='end', score=score, info=info, monotonic=time.monotonic()))
        return score, info
    if config.sampler == 'full':
        model = StratifiedValidation(np.zeros(n), [np.arange(n)], [.25], [.25])
        adapter = StratifiedOA(model, val, measured, budget_per_candidate=n, mode='uniform',
                               seed=config.seed, max_metric_calls=config.budget, score_bounds=benchmark.score_bounds)
    elif config.sampler == 'race':
        adapter = RacingOA(val, measured, seed=config.seed, max_metric_calls=config.budget,
                           score_bounds=benchmark.score_bounds, workers=config.eval_workers,
                           **asdict(config.race))
    elif config.sampler in ('hybrid', 'volatility'):
        adapter = HybridOA(val, measured, seed=config.seed, max_metric_calls=config.budget,
                           score_bounds=benchmark.score_bounds, workers=config.eval_workers,
                           topup=config.topup, mode=config.sampler, **asdict(config.race))
    def next_cost():
        return n if config.sampler == 'full' else adapter.next_cost
    if config.budget < next_cost():
        raise ValueError('Budget cannot cover the initial evaluation including warm-up repeats')
    write_json(out/'fixture.json', data)
    write_json(out/'config.json', dict(config=asdict(config), benchmark=benchmark.name,
               fixture_sha256=benchmark.fingerprint, score_bounds=benchmark.score_bounds,
               metadata=metadata or {}, execution=dict(optimizer_parallel=False,
               eval_workers=config.eval_workers, cache_evaluation=False),
               budget_unit='Started candidate-instance executions during search, including proposal feedback; reflection model calls and final audits are recorded separately.'))
    policy = adapter.policy()
    def stop(state):
        adapter._flush(state); adapter.state = state
        # A proposal can evaluate parent and child on one minibatch before validation.
        reserve = 2 * min(config.reflection_minibatch_size, len(data['proposal']))
        write_json(out/'progress.json', dict(search_executions=started['search'],
                   candidates=len(state.program_candidates), next_validation_cap=next_cost()))
        return adapter.budget_left(state) < next_cost() + reserve
    class ParentCallback:
        def on_candidate_selected(self, event):
            if isinstance(adapter, HybridOA):
                adapter.set_parent(event['candidate_idx'])
    cfg = GEPAConfig(engine=EngineConfig(run_dir=str(out/'engine'), max_metric_calls=config.budget,
                     max_candidate_proposals=config.max_proposals, seed=config.seed, parallel=False,
                     cache_evaluation=False, val_evaluation_policy=policy),
                     reflection=ReflectionConfig(reflection_lm=reflection_lm,
                     custom_candidate_proposer=custom_proposer,
                     reflection_minibatch_size=config.reflection_minibatch_size),
                     stop_callbacks=[stop], callbacks=[ParentCallback()])
    try:
        # Racing parallelizes inside each block itself, so the host sees a serial evaluator.
        transport = dict(evaluator=adapter.evaluator) if config.eval_workers == 1 or config.sampler in RACE_SAMPLERS else dict(
            batch_evaluator=PlannedBatch(adapter, measured, config.eval_workers, reserve))
        result = optimize_anything(seed_candidate=benchmark.seed_candidate, **transport,
                                  dataset=data['proposal'], valset=val, config=cfg,
                                  objective=benchmark.objective, background=benchmark.background)
        state = adapter.state
        if state is None:
            raise RuntimeError('Host did not provide its state to the budget callback')
        adapter._flush(state)
        actual = adapter.stats['val_rollouts'] + adapter.stats['passthrough_calls']
        if actual != started['search'] or actual != state.total_num_evals or adapter.remaining:
            raise RuntimeError('Incomplete validation or inconsistent execution accounting')
        if any(t._used != actual for t in adapter._trackers()):
            raise RuntimeError('Host evaluation tracker differs from actual executions')
        if any(len(x) != n for x in state.prog_candidate_val_subscores):
            raise RuntimeError('Host received an incomplete dev score vector')
        best = result.best_candidate
        host_best = best
        if config.sampler in RACE_SAMPLERS and adapter.incumbent_candidate is not None:
            best = adapter.incumbent_candidate
        summary = dict(status='search_complete', benchmark=benchmark.name, sampler=config.sampler,
                       search_executions=actual, engine_charged=state.total_num_evals,
                       unused_budget=config.budget-actual, candidates=len(state.program_candidates),
                       best_candidate=best, host_scores=state.prog_candidate_val_subscores,
                       sampler_stats=adapter.stats, plans=adapter.history)
        if config.sampler in RACE_SAMPLERS:
            summary.update(host_best_candidate=host_best, host_and_race_agree=host_best == best)
        write_json(out/'best_candidate.json', best)
        if benchmark.name == 'arc_agent':
            (out/'best_agent.py').write_text(best)
        write_json(out/'result.json', summary)
        # Freeze selection first. Audit outcomes cannot enter sampling or proposals.
        phase = 'audit'
        if model_ledger is not None:
            model_ledger.phase = phase
        audits = {}
        if config.audit_reps:
            for name, candidate in [('seed', benchmark.seed_candidate), ('selected', best)]:
                jobs = [(candidate, ex) for _ in range(config.audit_reps) for ex in data['test']]
                flat = [result[0] for result in evaluate_jobs(measured, jobs, config.eval_workers)]
                scores = np.asarray(flat).reshape(config.audit_reps, len(data['test'])).tolist()
                audits[name] = dict(mean=float(np.mean(scores)), scores=scores)
        write_json(out/'audit.json', dict(repetitions=config.audit_reps, executions=started['audit'], results=audits))
        summary.update(status='complete', audit_executions=started['audit'])
        write_json(out/'result.json', summary)
        return summary
    except BaseException as exc:
        write_json(out/'failure.json', dict(status='failed', phase=phase, error=type(exc).__name__,
                                          started_executions=started))
        raise
