from dataclasses import dataclass

import gzip

import hashlib

import json

from pathlib import Path

import re

import string

@dataclass
class Benchmark:
    name: str
    fixture: dict
    seed_candidate: str
    score_bounds: tuple
    objective: str | None = None
    background: str | None = None

    @property
    def fingerprint(self):
        return hashlib.sha256(json.dumps(self.fixture, sort_keys=True).encode()).hexdigest()

def normalize_answer(text):
    text = ''.join(c for c in str(text).lower() if c not in string.punctuation)
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', text).split())

HOTPOT_SEED = 'Answer the question using the supplied passages. Return only the short answer, without explanation.'

def load_benchmark(fixture, limit=None):
    path = Path(fixture)
    raw = path.read_bytes()
    data = json.loads(gzip.decompress(raw) if path.suffix == '.gz' else raw)
    seen = set()
    for name in ('proposal', 'validation', 'test'):
        rows = data.get(name)
        if not isinstance(rows, list) or not rows:
            raise ValueError(f'Missing or empty {name} split')
        for row in rows:
            if any(k not in row for k in ('id', 'question', 'answer', 'passages')):
                raise ValueError(f'Invalid HotpotQA example in {name}')
            if row['id'] in seen:
                raise ValueError('Duplicate instance ID across benchmark splits')
            seen.add(row['id'])
        if limit is not None:
            if limit < 1: raise ValueError('limit must be positive')
            data[name] = rows[:limit]
    return Benchmark('hotpot_supplied_context', data, HOTPOT_SEED, (0., 1.))

def make_evaluator(lm):
    def evaluate(candidate, example):
        answer = lm(messages=[{'role':'system', 'content':candidate},
            {'role':'user', 'content':'Passages:\n'+example['passages']+'\nQuestion: '+example['question']}])[0]
        score = float(normalize_answer(answer) == normalize_answer(example['answer']))
        return score, dict(score=score, question=example['question'], answer=answer, expected=example['answer'])
    return evaluate
