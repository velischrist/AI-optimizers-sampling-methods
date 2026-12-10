"""Shared process-safe monetary reservations for bounded research API calls.

Every request reserves a conservative text-token bound before dispatch. Successful
calls reconcile against reported billing; unknown outcomes retain the reservation
as a conservative charge. Candidate blocks prevent concurrency from stealing a
batch's allowance midway through evaluation. No credentials enter logs.
"""
from contextlib import contextmanager
from functools import lru_cache
import fcntl
import hashlib
import json
import os
from pathlib import Path
import threading
import time
import uuid
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class BudgetExceeded(RuntimeError):
    pass


QWEN_TOKENIZER_SHA256 = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
RESERVATION_PRICES = Path(__file__).resolve().parents[2] / "data/hosted/reservation_prices.json"


@lru_cache(maxsize=1)
def _qwen_tokenizer():
    path = os.environ.get("FLIPSCOUT_QWEN_TOKENIZER")
    if not path:
        return None
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != QWEN_TOKENIZER_SHA256:
        raise ValueError("The supplied Qwen tokenizer differs from the frozen study.")
    from tokenizers import Tokenizer
    return Tokenizer.from_buffer(data)


def reservation_mode():
    return QWEN_TOKENIZER_SHA256 if _qwen_tokenizer() is not None else "utf8_bytes"


def load_prices(path=None):
    bounds = json.loads(RESERVATION_PRICES.read_bytes())
    if path is None:
        return bounds
    raw = json.loads(Path(path).read_bytes())
    prices = {x['id']: x['pricing'] for x in raw['data']} if 'data' in raw else raw
    for model, costs in bounds.items():
        model_prices = prices.setdefault(model, {})
        for key, bound in costs.items():
            model_prices[key] = str(max(float(model_prices.get(key) or 0), float(bound)))
    return prices


class BudgetLedger:
    def __init__(self, path, limit_usd=50., bucket='research', bucket_limit=None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.limit = float(limit_usd)
        self.bucket = bucket
        self.bucket_limit = float(bucket_limit) if bucket_limit is not None else self.limit
        if not 0 < self.limit <= 50 or not 0 < self.bucket_limit <= self.limit:
            raise ValueError('Research ceiling must be positive and at most $50')

    @contextmanager
    def _state(self):
        # Lock the stable state inode; all updates stay in-place under this lock.
        with self.path.open('a+') as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            f.seek(0)
            raw = f.read()
            state = json.loads(raw) if raw else dict(limit_usd=self.limit, charged_usd=0.,
                                                    pending={}, buckets={}, event_count=0)
            if 'events' in state:
                events = state.pop('events')
                with self.path.with_suffix('.events.jsonl').open('a') as journal:
                    for event in events:
                        journal.write(json.dumps(event)+'\n')
                state['event_count'] = state.get('event_count', 0)+len(events)
            state['limit_usd'] = min(state['limit_usd'], self.limit)
            b = state['buckets'].setdefault(self.bucket, dict(charged_usd=0., limit_usd=self.bucket_limit))
            b['limit_usd'] = min(b['limit_usd'], self.bucket_limit)
            try:
                yield state
            finally:
                f.seek(0); f.truncate()
                json.dump(state, f, separators=(',', ':'))
                f.flush()
                fcntl.flock(f, fcntl.LOCK_UN)

    def snapshot(self):
        with self._state() as s:
            result = json.loads(json.dumps(s))
        reserved = sum(x['amount'] for x in result['pending'].values())
        b = result['buckets'][self.bucket]
        br = sum(x['amount'] for x in result['pending'].values() if x['bucket'] == self.bucket)
        result.update(reserved_usd=reserved,
                      remaining_usd=max(0., result['limit_usd']-result['charged_usd']-reserved),
                      bucket_remaining_usd=max(0., b['limit_usd']-b['charged_usd']-br))
        return result

    def reserve(self, amount, parent=None):
        amount = float(amount)
        if amount < 0:
            raise ValueError('Negative reservation')
        with self._state() as s:
            if parent:
                p = s['pending'].get(parent)
                if not p or p['bucket'] != self.bucket or p['amount']+1e-12 < amount:
                    raise BudgetExceeded('Candidate reservation exhausted')
                p['amount'] -= amount
            else:
                b = s['buckets'][self.bucket]
                total_pending = sum(x['amount'] for x in s['pending'].values())
                bucket_pending = sum(x['amount'] for x in s['pending'].values() if x['bucket'] == self.bucket)
                if s['charged_usd']+total_pending+amount > s['limit_usd']+1e-12:
                    raise BudgetExceeded('Global research dollar ceiling')
                if b['charged_usd']+bucket_pending+amount > b['limit_usd']+1e-12:
                    raise BudgetExceeded('Run dollar ceiling')
            key = uuid.uuid4().hex
            s['pending'][key] = dict(amount=amount, bucket=self.bucket, timestamp=time.time(), parent=parent)
            return key

    def settle(self, key, amount=None, status='ok'):
        with self._state() as s:
            p = s['pending'].pop(key)
            charged = p['amount'] if amount is None else float(amount)
            if charged < 0:
                raise ValueError('Negative charge')
            s['charged_usd'] += charged
            s['buckets'][p['bucket']]['charged_usd'] += charged
            parent = s['pending'].get(p.get('parent'))
            if parent is not None:
                # The block bounds total actual spending plus current in-flight
                # bounds, not the sum of historical worst-case request estimates.
                parent['amount'] += max(0., p['amount']-charged)
            event = dict(id=key, bucket=p['bucket'], reserved=p['amount'],
                         charged=charged, status=status, timestamp=time.time())
            with self.path.with_suffix('.events.jsonl').open('a') as journal:
                journal.write(json.dumps(event)+'\n')
            s['event_count'] = s.get('event_count', 0)+1
            if charged > p['amount']+1e-9:
                # Stop all subsequent calls; retain truthful actual charge.
                s['limit_usd'] = min(s['limit_usd'], s['charged_usd'])
                raise RuntimeError('Provider billing exceeded conservative reservation; stop and inspect')
            return charged

    def release(self, key):
        with self._state() as s:
            s['pending'].pop(key, None)


class BudgetedClient:
    def __init__(self, key, base, budget_path, limit_usd=50., prices=None, log_path=None,
                 bucket='research', bucket_limit=None, timeout=120, attempts=2):
        self.key, self.url = key, base.rstrip('/')+'/chat/completions'
        self.budget = BudgetLedger(budget_path, limit_usd, bucket, bucket_limit)
        if prices is None:
            prices = load_prices()
        self.prices = prices
        self.log_path = Path(log_path) if log_path else None
        self.timeout, self.attempts = timeout, attempts
        self._log_lock = threading.Lock()
        self._block_id = None

    def estimate(self, payload):
        p = self.prices[payload['model']]
        # UTF-8 bytes bound text tokens conservatively; include framing/schema.
        encoded = json.dumps({k:v for k,v in payload.items() if k not in ('model','max_tokens')},
                             ensure_ascii=False).encode('utf-8')
        input_bound = len(encoded)+512
        if payload['model'].startswith('qwen/qwen3-'):
            tokenizer = _qwen_tokenizer()
            if tokenizer is not None:
                # Official tokenizer over the complete serialized request includes
                # JSON syntax beyond actual message text. Add 256 framing tokens
                # and retain the price margin; this is checked against each bill.
                input_bound = len(tokenizer.encode(encoded.decode('utf-8')).ids)+256
        output_bound = int(payload.get('max_tokens', 0))
        if output_bound <= 0:
            raise ValueError('Explicit positive max_tokens required for cost reservation')
        return 1.25*(input_bound*float(p['prompt'])+output_bound*float(p['completion'])+
                     float(p.get('request') or 0))

    def can_reserve(self, amount):
        s = self.budget.snapshot()
        return amount <= min(s['remaining_usd'], s['bucket_remaining_usd'])+1e-12

    @contextmanager
    def reserve_block(self, amount):
        if self._block_id is not None:
            raise RuntimeError('Nested/concurrent candidate blocks are unsupported')
        block = self.budget.reserve(amount)
        self._block_id = block
        try:
            yield block
        finally:
            self._block_id = None
            self.budget.release(block)

    def _log(self, row, callback):
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self._log_lock, self.log_path.open('a') as f:
                f.write(json.dumps(row, default=str)+'\n')
        if callback:
            callback(row)

    def post(self, payload, log=None):
        bound = self.estimate(payload)
        for attempt in range(self.attempts):
            reservation = self.budget.reserve(bound, parent=self._block_id)
            start = time.monotonic()
            meta = dict(reservation=reservation, attempt=attempt, model=payload['model'],
                        reserved_usd=bound, timestamp=time.time())
            try:
                request = Request(self.url, data=json.dumps(payload).encode(),
                                  headers={'Authorization':'Bearer '+self.key,'Content-Type':'application/json'})
                with urlopen(request, timeout=self.timeout) as response:
                    result = json.load(response)
            except (HTTPError, URLError, TimeoutError, OSError, ValueError) as error:
                code = getattr(error, 'code', None)
                detail = None
                if isinstance(error, HTTPError):
                    try:
                        detail = error.read(4096).decode('utf-8', errors='replace').replace(self.key, '[REDACTED]')
                    except OSError:
                        detail = '(unreadable provider error)'
                # Reject responses are not generated completions. Unknown network
                # outcomes may have been billed and keep their conservative charge.
                rejected = isinstance(error, HTTPError) and code in (400,401,402,403,404,422,429)
                charge = self.budget.settle(reservation, 0. if rejected else None, 'rejected' if rejected else 'uncertain')
                self._log(dict(meta,event='transport_failure',error=type(error).__name__,status=code,
                               error_detail=detail,cost=charge,seconds=time.monotonic()-start),log)
                if code in (400,401,402,403,404,422) or attempt+1 == self.attempts:
                    raise RuntimeError(f'API transport failed: {type(error).__name__}, status={code}') from None
                time.sleep(min(4, 2**attempt))
                continue
            usage = result.get('usage') or {}
            billed = usage.get('cost')
            charge = self.budget.settle(reservation, billed, 'ok' if billed is not None else 'missing_billing')
            result['_research_cost'] = charge
            result['_research_reserved'] = bound
            elapsed = time.monotonic()-start
            self._log(dict(meta,event='billed',cost=charge,cost_reported=billed is not None,
                           seconds=elapsed,input_tokens=usage.get('prompt_tokens'),
                           output_tokens=usage.get('completion_tokens')),log)
            if not result.get('choices'):
                raise RuntimeError('Provider returned no choices; billing retained')
            return result, elapsed
        raise RuntimeError('Unreachable transport state')
