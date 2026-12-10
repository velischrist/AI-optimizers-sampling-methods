"""LLM-as-sampler: an LLM chooses which dev items a new candidate runs on.

Warm-up and periodic refresh rounds run every item once. On ordinary rounds a
selector picks exactly K = round(coverage_fraction * N) items; each runs once.
Skipped items inherit the parent's (host-scale, possibly inherited) score.

Selection is deterministic given the LLM's answer, so no inverse-inclusion
correction is possible: the reconstructed mean is NOT unbiased. The random
selector (`random_skip`) uses the same K and the same parent imputation, so it is
the twin that isolates whether the LLM's choice matters.
"""
import json
import re

import numpy as np

from validation_sampling.stratified_validation import Plan

MAX_ITEM_CHARS = 200
MAX_CANDIDATE_CHARS = 6000


def describe_item(row):
    """One-line description of a dev item, never including the gold answer."""
    for key in ('question', 'input', 'problem_id'):
        if row.get(key):
            text = str(row[key])
            break
    else:
        text = str(row.get('id', ''))
    text = ' '.join(text.split())
    return text if len(text) <= MAX_ITEM_CHARS else text[:MAX_ITEM_CHARS-3]+'...'


def candidate_text(candidate):
    if candidate is None:
        return '(unavailable)'
    if isinstance(candidate, dict):
        text = candidate[next(iter(candidate))] if len(candidate) == 1 else \
            '\n\n'.join(f'[{k}]\n{v}' for k, v in candidate.items())
    else:
        text = str(candidate)
    return text if len(text) <= MAX_CANDIDATE_CHARS else text[:MAX_CANDIDATE_CHARS]+'\n...[truncated]'


def fmt(x):
    return '-' if x is None or not np.isfinite(x) else f'{x:.2f}'


def build_prompt(context, k):
    """Context keys: objective, parent, child, items, parent_scores, item_means, item_counts."""
    lines = [
        'You are choosing which validation items to run for a new candidate in a prompt-optimization loop.',
        'The new candidate (child) was produced by editing the parent. Only the items you select will be run;',
        "every unselected item is assumed to keep the parent's score. Choose the items whose score is most",
        'likely to DIFFER between parent and child, so the child\'s average score is estimated accurately.',
        '',
    ]
    if context.get('objective'):
        lines += ['## Task objective', str(context['objective']), '']
    lines += ['## Parent candidate', candidate_text(context.get('parent')), '',
              '## Child candidate', candidate_text(context.get('child')), '',
              '## Validation items',
              'Columns: index | parent score | mean score over past measured candidates | times measured | item']
    for i, desc in enumerate(context['items']):
        lines.append(f"{i} | {fmt(context['parent_scores'][i])} | {fmt(context['item_means'][i])} | "
                     f"{int(context['item_counts'][i])} | {desc}")
    lines += ['', f'Select exactly {k} distinct item indices between 0 and {len(context["items"])-1}.',
              'Reply with only a JSON object: {"selected": [indices...], "rationale": "<one or two sentences>"}']
    return '\n'.join(lines)


def parse_selection(text, n, k, rng):
    """Valid unique indices in the LLM's order, truncated to k, random-filled up to k."""
    chosen, rationale, error = [], None, None
    try:
        match = re.search(r'\{.*\}', text or '', re.S)
        if match is None:
            raise ValueError('no JSON object')
        data = json.loads(match.group(0))
        raw = data.get('selected')
        if not isinstance(raw, list):
            raise ValueError('"selected" is not a list')
        rationale = data.get('rationale')
        seen = set()
        for x in raw:
            if isinstance(x, bool):
                continue
            try:
                i = int(x)
            except (TypeError, ValueError):
                continue
            if i == x and 0 <= i < n and i not in seen:
                seen.add(i); chosen.append(i)
    except (ValueError, TypeError, AttributeError) as exc:
        error = f'{type(exc).__name__}: {exc}'
    n_valid = len(chosen)
    chosen = chosen[:k]
    rest = np.setdiff1d(np.arange(n), chosen)
    fill = rng.choice(rest, k-len(chosen), replace=False).tolist() if len(chosen) < k else []
    return chosen+[int(i) for i in fill], dict(n_llm_valid=n_valid, n_random_fill=len(fill),
                                               parse_error=error, rationale=rationale)


def make_llm_selector(complete):
    """complete(messages) -> str; transport failures propagate and abort the run."""
    def select(context, k, rng):
        prompt = build_prompt(context, k)
        response = complete([{'role': 'user', 'content': prompt}])
        response = response if isinstance(response, str) else str(response)
        selected, info = parse_selection(response, len(context['items']), k, rng)
        info.update(raw_response=response, prompt_chars=len(prompt))
        return selected, info
    return select


def random_selector(context, k, rng):
    return rng.choice(len(context['items']), k, replace=False).tolist(), {}


class LLMValidation:
    def __init__(self, n_items, *, select_fn, seed=0, warm_candidates=3, refresh_every=4,
                 coverage_fraction=.5):
        if n_items < 2 or warm_candidates < 1 or refresh_every < 1 or not 0 < coverage_fraction <= 1:
            raise ValueError('Invalid LLM sampler design')
        self.N = n_items; self.select_fn = select_fn; self.rng = np.random.default_rng(seed)
        self.warm_candidates = warm_candidates; self.refresh_every = refresh_every
        self.k = min(n_items, max(1, round(n_items*coverage_fraction)))
        self.round = 0; self.mass = np.zeros(n_items); self.total = np.zeros(n_items)
        self.pending = None; self.history = []

    def _full_round(self):
        warm = self.round < self.warm_candidates
        return warm, not warm and (self.round+1) % self.refresh_every == 0

    @property
    def maximum_next_cost(self):
        warm, refresh = self._full_round()
        return self.N if warm or refresh else self.k

    def pooled(self):
        return (1+self.total)/(2+self.mass)

    def plan(self, *, parent_scores=None, context=None):
        """parent_scores: normalized [0,1] vector of the parent, or None (pooled fallback)."""
        if self.pending is not None:
            raise RuntimeError('Finish the outstanding candidate first')
        warm, refresh = self._full_round()
        record = dict(round=self.round+1, warm=warm, refresh=refresh)
        if parent_scores is None:
            baseline, source = self.pooled(), 'pooled'
        else:
            baseline = np.clip(np.asarray(parent_scores, dtype=float), 0, 1)
            if baseline.shape != (self.N,) or not np.all(np.isfinite(baseline)):
                raise ValueError('Parent scores must be a finite length-N vector')
            source = 'parent'
        if warm or refresh:
            counts = np.ones(self.N, dtype=int)
        else:
            measured = self.mass > 0
            ctx = dict(context or {}, parent_scores=baseline if source == 'parent' else [None]*self.N,
                       item_means=np.where(measured, self.total/np.maximum(self.mass, 1), np.nan),
                       item_counts=self.mass)
            selected, info = self.select_fn(ctx, self.k, self.rng)
            if len(set(selected)) != self.k or not all(0 <= i < self.N for i in selected):
                raise RuntimeError('Selector must return exactly k distinct valid indices')
            counts = np.zeros(self.N, dtype=int); counts[list(selected)] = 1
            record.update(selected=[int(i) for i in selected], **info)
        plan = Plan(counts, np.ones(self.N), baseline, (), 0.)
        record.update(counts=counts.tolist(), baseline_source=source, cost=plan.cost)
        self.pending = plan; self.history.append(record)
        return plan

    def observe(self, outcomes):
        if self.pending is None:
            raise RuntimeError('No outstanding candidate')
        plan = self.pending; y = np.asarray(outcomes, dtype=float)
        estimate = plan.estimate(y)
        measured = np.flatnonzero(plan.counts)
        self.mass[measured] += 1; self.total[measured] += y
        self.history[-1].update(outcomes=y.tolist(), estimated_score=float(estimate.mean()))
        self.round += 1; self.pending = None
        return estimate


# ---------------------------------------------------------------------------
# v1.1 / v1.2: answer-aware change probabilities and unbiased difference sampling
# ---------------------------------------------------------------------------

def short(text, limit):
    text = ' '.join(str(text).split())
    return text if len(text) <= limit else text[:limit-3]+'...'


def edit_diff(parent, child):
    import difflib
    a, b = candidate_text(parent).split(), candidate_text(child).split()
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b).get_opcodes():
        if op == 'delete': out.append('[-'+' '.join(a[i1:i2])+'-]')
        elif op == 'insert': out.append('[+'+' '.join(b[j1:j2])+'+]')
        elif op == 'replace': out.append('[-'+' '.join(a[i1:i2])+'-][+'+' '.join(b[j1:j2])+'+]')
        else: out.append(' '.join(a[i1:i2]))
    return ' '.join(out)


def build_prompt_v2(context):
    """Context adds per-item `gold` and `parent_answers` to the v1 keys."""
    lines = [
        'A prompt-optimization loop edited a parent instruction into a child instruction. We must estimate how the',
        "child's per-item score differs from the parent's. Scoring is exact match after lowercasing and removing",
        'punctuation and the articles a/an/the, so formatting changes (extra words, prepositions, full sentences,',
        'units, abbreviations) flip scores just like reasoning changes do.',
        '',
        'For each item, estimate the probability that the CHILD gets a DIFFERENT score than the parent got',
        "(fixing a wrong answer or breaking a right one). Use the parent's actual answer versus the gold answer",
        'and what the edit changes. Answers are sampled at temperature 0.6, so even an unchanged prompt flips some',
        'items, mostly ones with intermediate past means.',
        '']
    if context.get('objective'):
        lines += ['## Task', str(context['objective']), '']
    lines += ['## Parent instruction', candidate_text(context.get('parent')), '',
              '## Child instruction', candidate_text(context.get('child')), '',
              '## Edit (word diff, [-removed-] [+added+])', edit_diff(context.get('parent'), context.get('child')), '',
              '## Items',
              'Columns: index | parent score | past mean (times measured) | gold answer | parent answer | question']
    for i, desc in enumerate(context['items']):
        lines.append(f"{i} | {fmt(context['parent_scores'][i])} | {fmt(context['item_means'][i])} "
                     f"({int(context['item_counts'][i])}) | {short(context['gold'][i], 60)} | "
                     f"{short(context['parent_answers'][i], 80)} | {short(desc, 150)}")
    lines += ['', 'Reply with only a JSON object mapping item index (string) to change probability (0 to 1), e.g.',
              '{"probs": {"12": 0.6, "40": 0.3}, "rationale": "<one or two sentences>"}.',
              'List every item whose probability is at least 0.05; unlisted items are treated as below 0.05.']
    return '\n'.join(lines)


def parse_probs(text, n, default=.02):
    """Per-item probabilities (unlisted -> default); also returns info for logging."""
    p = np.full(n, float(default)); info = dict(parse_error=None, n_listed=0, rationale=None)
    try:
        match = re.search(r'\{.*\}', text or '', re.S)
        if match is None:
            raise ValueError('no JSON object')
        data = json.loads(match.group(0))
        probs = data.get('probs', {})
        info['rationale'] = data.get('rationale')
        if not isinstance(probs, dict):
            raise ValueError('"probs" is not an object')
        for k, v in probs.items():
            try:
                i, v = int(k), float(v)
            except (TypeError, ValueError):
                continue
            if 0 <= i < n and np.isfinite(v):
                p[i] = min(1., max(default, v)); info['n_listed'] += 1
    except (ValueError, TypeError, AttributeError) as exc:
        info['parse_error'] = f'{type(exc).__name__}: {exc}'
    return p, info


def inclusion_from_probs(p, k, floor=.1):
    """pi_i proportional to sqrt(p_i) (optimal for a 0/+-1 difference), floored, capped at 1, sum = k."""
    w = np.sqrt(np.clip(p, 1e-6, 1)); n = len(p)
    lo, hi = 0., 1e6
    for _ in range(100):  # bisection on the scale so that sum(pi) = k
        c = (lo+hi)/2
        pi = np.clip(np.maximum(floor, c*w), 0, 1)
        lo, hi = (c, hi) if pi.sum() < k else (lo, c)
    pi = np.clip(np.maximum(floor, hi*w), 0, 1)
    return pi if pi.sum() >= min(k, n)-1e-9 else np.ones(n)


def difference_estimate(parent_scores, child_scores, sampled, pi):
    """Unbiased HT estimate of the child's mean: parent mean + sum over sampled (y_c - y_p)/pi / N."""
    parent_scores = np.asarray(parent_scores, float); s = np.asarray(sampled, bool)
    d = np.asarray(child_scores, float)[s]-parent_scores[s]
    return float(parent_scores.mean()+np.sum(d/np.asarray(pi)[s])/len(parent_scores))
