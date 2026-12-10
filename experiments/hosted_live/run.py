"""Frozen five-arm live HotpotQA comparison. Transport retries are logged and billed.

Use dry-run to validate the frozen inputs offline. Fresh searches and audits
use this study's own output directory, provider credentials and dollar ledger.
"""

from __future__ import annotations

import argparse
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
import fcntl
import gzip
import os
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
import uuid
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
from validation_sampling import maintained_agent_v2, reconstruction_sampler_v3
from validation_sampling.change_sampler import purchased_history
from validation_sampling.research_sampler import ObservationStore, sample_candidate
from validation_sampling.research_transport import BudgetedClient, BudgetExceeded, BudgetLedger, reservation_mode
from validation_sampling.uncertainty_bayes import BayesianValueSampler

if __package__:
    from . import engine as base
else:
    import engine as base

OUT = ROOT / "runs/hosted_live"
FIXTURE = ROOT / "data/hosted/hotpot_fixture.json.gz"
PRICES = ROOT / "data/hosted/reservation_prices.json"
FIXTURE_SHA256 = "2c64b0053ae5f2507432be818fc0915faa9db9d1f60529aef15d7160d7155ee7"
PRICES_SHA256 = "8f782e1b85909df3bbb1aeaaf02e37078a7bff6693b96bfc10ae03d72a67a975"
GEPA_COMMIT = "0632cdb5dcc052e690eab439e1b4a7e3e9cfe407"

ARMS = ("full", "random", "volatility", "bayes", "agent")
SEEDS = (51, 52, 53, 54)
TASK = "qwen/qwen3-14b"
AGENT = "anthropic/claude-opus-5.5"
TASK_BUDGET = 3000
K = 120
AUDIT_CAP = 3.0
MAX_SUITE_DOLLARS = 19.9
AUDIT_REPS = 1


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    base.write_json(path, value)


def rows(path):
    return (
        [json.loads(s) for s in path.read_text().splitlines() if s.strip()] if path.exists() else []
    )


def cap(arm):
    return 2.2 if arm == "agent" else 1.1


def settings(seed, arm):
    return SimpleNamespace(
        seed=seed,
        arm=arm,
        phase="confirmation",
        workers=8,
        k=K,
        budget_wave_size=8,
        task_model=TASK,
        reflection_model=TASK,
        task_provider="deepinfra/fp8/priority",
        candidate_limit=1000,
        proposal_limit=2000,
        run_dollar_cap=cap(arm),
        time_cap_seconds=14400,
        request_cap=25000,
        dollar_checkpoints=[],
        sampler_candidate_cap=1.5,
    )


def manifest():
    paths = [Path(__file__), FIXTURE, PRICES, Path(base.__file__)]
    paths += [
        ROOT / "src/validation_sampling" / f"{n}.py"
        for n in (
            "research_sampler",
            "research_transport",
            "llm_validation",
            "uncertainty_bayes",
            "maintained_agent",
            "maintained_agent_v2",
            "reconstruction_sampler",
            "reconstruction_sampler_v2",
            "reconstruction_sampler_v3",
            "change_sampler",
            "analysis_sandbox",
            "agent_evidence",
        )
    ]
    return dict(
        version=8,
        implementation="flipscout-companion",
        request_reservation_estimator=reservation_mode(),
        arms=ARMS,
        seeds=SEEDS,
        task=TASK,
        provider="deepinfra/fp8/priority",
        agent=AGENT,
        task_budget=TASK_BUDGET,
        k=K,
        fixture=str(FIXTURE.relative_to(ROOT)),
        splits={"proposal": 150, "validation": 300, "test": 300},
        proposer="engine.pack_reflection; structured diagnosis and instruction; 1024 tokens",
        seed_prompt=base.SEED,
        task_decoding=dict(temperature=0.6, top_p=0.95, top_k=20, reasoning=False, max_tokens=96),
        bayes=dict(risk_limit=0.067, future_weight=4.0, cap_multiplier=5.0),
        agent_settings=dict(
            version="v3",
            exploration=24,
            discretionary=96,
            coverage_floor=16,
            effort="high",
            turns=8,
            tokens=6144,
            seconds=360,
            candidate_dollars=1.5,
            strict_no_fallback=True,
        ),
        search_caps={a: cap(a) for a in ARMS},
        audit_cap=AUDIT_CAP,
        audit_repeats=AUDIT_REPS,
        suite_max_dollars=MAX_SUITE_DOLLARS,
        search_group_cap=MAX_SUITE_DOLLARS - AUDIT_CAP,
        primary="Held-out normalized exact match of final selected prompt at 3000 task executions; report any cap/failure separately.",
        budget="Counts task validation and parent/child proposal executions. Proposer and selector calls separately billed. Dollar guards are safety ceilings, not equal-dollar treatment.",
        stopping="Before another proposal reserve six proposal task calls and a maximum candidate validation (300 full/Bayes, 120 others). No partial candidate solely to fill the execution ceiling.",
        failures="Retain all calls and interrupted candidates; last completed candidate pool is audited, but failed/capped runs are labeled. Never silently replace a seed or substitute an arm.",
        test="All searches finish before audit; exact prompt hashes share one fresh 300-example test pass across arms/seeds. No search reads test outcomes.",
        inference="Paired seed t intervals; four seeds are a pilot. Fixed shared test set; no general noninferiority claim.",
        old_runs="New hosted Qwen3-14B block. Do not pool with Ollama Qwen3-8B or the mixed pilot.",
        gepa_commit=GEPA_COMMIT,
        hashes={
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths
        },
    )


def check_freeze():
    if json.loads((OUT / "protocol.json").read_text()) != json.loads(json.dumps(manifest())):
        raise ValueError(
            "Frozen settings or sources changed; create an explicit amendment before continuing."
        )


class PaperLedger(BudgetLedger):
    """Atomic experiment-wide cap in addition to the existing project/run caps."""

    def reserve(self, amount, parent=None):
        amount = float(amount)
        if amount < 0:
            raise ValueError("Negative reservation")
        with self._state() as state:
            if parent:
                block = state["pending"].get(parent)
                if not block or block["bucket"] != self.bucket or block["amount"] + 1e-12 < amount:
                    raise BudgetExceeded("Candidate reservation exhausted")
                block["amount"] -= amount
            else:

                def used(include):
                    return sum(
                        v["charged_usd"] for k, v in state["buckets"].items() if include(k)
                    ) + sum(v["amount"] for v in state["pending"].values() if include(v["bucket"]))

                paper = lambda name: name.startswith("paper_final_")
                search = lambda name: paper(name) and name != "paper_final_heldout"
                if used(paper) + amount > MAX_SUITE_DOLLARS + 1e-12:
                    raise BudgetExceeded("Final-paper total dollar ceiling")
                if (
                    search(self.bucket)
                    and used(search) + amount > MAX_SUITE_DOLLARS - AUDIT_CAP + 1e-12
                ):
                    raise BudgetExceeded("Final-paper search ceiling; audit funds reserved")
                if (
                    state["charged_usd"]
                    + sum(v["amount"] for v in state["pending"].values())
                    + amount
                    > state["limit_usd"] + 1e-12
                ):
                    raise BudgetExceeded("Global research dollar ceiling")
                bucket = state["buckets"][self.bucket]
                if (
                    bucket["charged_usd"]
                    + sum(
                        v["amount"] for v in state["pending"].values() if v["bucket"] == self.bucket
                    )
                    + amount
                    > bucket["limit_usd"] + 1e-12
                ):
                    raise BudgetExceeded("Run dollar ceiling")
            key = uuid.uuid4().hex
            state["pending"][key] = dict(
                amount=amount, bucket=self.bucket, timestamp=time.time(), parent=parent
            )
            return key


class Client(BudgetedClient):
    def post(self, payload, log=None):
        if payload["model"] == AGENT:
            payload = {k: v for k, v in payload.items() if k != "temperature"}
            return super().post(payload, log)
        for group in range(6):
            try:
                return super().post(payload, log)
            except RuntimeError as error:
                if "status=429" not in str(error) or group == 5:
                    raise
                self._log(dict(event="rate_limit_backoff", seconds=45, group=group + 1), log)
                time.sleep(45)


def client(name, ceiling, directory):
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise ValueError("Set OPENROUTER_API_KEY for a paid hosted run.")
    ledger = OUT / "budget.json"
    api = Client(
        key,
        "https://openrouter.ai/api/v1",
        ledger,
        limit_usd=MAX_SUITE_DOLLARS,
        prices=json.loads(PRICES.read_text()),
        bucket="paper_final_" + name,
        bucket_limit=ceiling,
        attempts=8,
        timeout=90,
        log_path=directory / "transport.jsonl",
    )
    api.budget = PaperLedger(
        ledger, limit_usd=MAX_SUITE_DOLLARS, bucket="paper_final_" + name, bucket_limit=ceiling
    )
    return api


def call_identity(stage, metadata, messages=None):
    if stage == "search/reflection":
        identity = base.sha256(json.dumps(messages, sort_keys=True))
    else:
        identity = (metadata.get("candidate_sha256"), metadata.get("example_id"))
    return (
        stage,
        identity,
        *(metadata.get(k) for k in ("iteration", "candidate_id", "parent_id", "replicate")),
    )


def saved_calls(archives):
    """Keep observations from all attempts, including a previous attempt's unused suffix."""
    recovered = {}
    for archive in archives:
        history = rows(archive / "api_ledger.jsonl")
        requests = {r["call"]: r for r in history if r["event"] == "request"}
        retry_cost = defaultdict(float)
        for row in history:
            if row["event"] == "transport_failure":
                retry_cost[row["call"]] += row.get("cost", 0.0)
        current = defaultdict(deque)
        for row in history:
            if row["event"] != "ok":
                continue
            stage = row["stage"]
            if stage not in (
                "search/validation",
                "search/reflection",
                "search/proposal_parent",
                "search/proposal_child",
            ):
                raise ValueError("Unexpected stage in search recovery.")
            messages = None
            if stage == "search/reflection":
                messages = row.get("recovered_input") or requests[row["call"]]["input"]
            current[call_identity(stage, row, messages)].append(
                (row, retry_cost[row["call"]] + row.get("recovered_transport_cost", 0.0))
            )
        for identity, records in current.items():
            if len(records) >= len(recovered.get(identity, ())):
                recovered[identity] = records
    return recovered


class Search(base.Search):
    def __init__(self, args, fixture, api, directory):
        super().__init__(args, fixture, api, directory)
        self.store = ObservationStore()
        self.bayes = BayesianValueSampler(
            len(self.val), K, args.seed, risk_limit=0.067, future_weight=4.0, cap_multiplier=5.0
        )
        self.selector_client = (
            client(directory.name, cap(args.arm), directory) if args.arm == "agent" else None
        )
        if self.selector_client is not None:
            self.selector_client.attempts = 1
        self.archives = sorted((OUT / "recovery" / directory.name).glob("*"))
        recovered = saved_calls(self.archives)
        if recovered:
            original_post = self.calls.post

            def post(payload, stage, metadata, **kwargs):
                with self.calls.lock:
                    saved = recovered.get(call_identity(stage, metadata, payload["messages"]))
                    if saved:
                        old, failed_cost = saved.popleft()
                        self.calls.requests += 1
                        self.calls.successes[stage] += 1
                        self.calls.costs[stage] += old["cost"] + failed_cost
                        record = {
                            **old,
                            **metadata,
                            "call": self.calls.requests,
                            "recovered_observation": True,
                            "recovered_transport_cost": failed_cost,
                        }
                        if stage == "search/reflection":
                            record["recovered_input"] = payload["messages"]
                        self.calls.log(record)
                        return record
                return original_post(payload, stage, metadata, **kwargs)

            self.calls.post = post

    def task_count(self):
        return sum(
            self.calls.successes[s]
            for s in ("search/validation", "search/proposal_parent", "search/proposal_child")
        )

    def next_cost(self):
        maximum = len(self.val) if not self.records or self.arm in ("full", "bayes") else K
        if self.task_count() + maximum + (6 if self.records else 0) > TASK_BUDGET:
            raise base.RunStop("task_budget")
        return super().next_cost()

    def collect(self, jobs, task, payload_for, stage, out):
        jobs = list(jobs)
        if stage.startswith("search/") and self.task_count() + len(jobs) > TASK_BUDGET:
            raise base.RunStop("task_budget")
        if isinstance(self.calls.client, BudgetedClient):
            # Each retry keeps its own atomic monetary reservation. Reserving a
            # whole wave for just one attempt can falsely exhaust that block
            # after an uncertain timeout even while the run has ample funds.
            for offset in range(0, len(jobs), self.wave_size):
                wave = jobs[offset : offset + self.wave_size]
                self.calls.check(len(wave))
                base.collect_tasks(self.pool, task, wave, out)
            return
        return super().collect(jobs, task, payload_for, stage, out)

    def validation_batch(self, pairs):
        cid = len(self.records)
        prompt = pairs[0][0]
        if (
            self.pending is not None
            or [id(x) for _, x in pairs] != [id(x) for x in self.val]
            or any(p != prompt for p, _ in pairs)
        ):
            raise RuntimeError("Unexpected validation batch")
        before = self.calls.snapshot()
        bought = []
        selection = []

        def buy(ids):
            measured = []

            def one(i):
                return self.calls.task(
                    prompt,
                    self.val[i],
                    "search/validation",
                    dict(
                        iteration=self.iteration,
                        parent_id=self.parent,
                        candidate_id=cid,
                        item=i,
                        replicate=base.SEARCH_REPLICATE,
                    ),
                )

            self.collect(
                ids,
                one,
                lambda i: self.calls.task_payload(prompt, self.val[i]),
                "search/validation",
                measured,
            )
            bought.extend(measured)
            return measured

        def choose(messages):
            context = reconstruction_sampler_v3.make_context(
                messages,
                self.val,
                history=purchased_history(self.store),
                lineage={r["candidate_id"]: r["parent_id"] for r in self.records},
            )

            def log(e):
                self.events(dict(event="selector", candidate_id=cid, event_data=e))
                if e["event"] in ("billed", "transport_failure"):
                    self.calls.costs["search/sampler"] += float(e.get("cost") or 0.0)
                    self.calls.transport_attempts += 1
                    self.calls.requests += 1
                    self.calls.successes["search/sampler"] += int(e["event"] == "billed")

            name = f"selection_{cid}.json"
            digest = base.sha256(json.dumps(context, sort_keys=True))
            saved = next((a / name for a in reversed(self.archives) if (a / name).exists()), None)
            if saved:
                record = json.loads(saved.read_text())
                if record["context_sha256"] != digest:
                    raise ValueError("Recovered selector context does not match this candidate.")
                ids = record["selected"]
                self.calls.costs["search/sampler"] += record["cost"]
                self.calls.requests += record["requests"]
                self.calls.successes["search/sampler"] += record["successes"]
                self.calls.transport_attempts += record["requests"]
            else:
                initial_cost = self.calls.costs["search/sampler"]
                initial_requests = self.calls.requests
                initial_successes = self.calls.successes["search/sampler"]
                ids, _ = reconstruction_sampler_v3.run_agent(
                    context,
                    self.selector_client,
                    model=AGENT,
                    candidate_cap=1.5,
                    candidate_seconds=360,
                    max_turns=8,
                    trajectory_path=self.out / f"agent_{cid}.json",
                    log=log,
                )
                record = dict(
                    context_sha256=digest,
                    selected=ids,
                    cost=self.calls.costs["search/sampler"] - initial_cost,
                    requests=self.calls.requests - initial_requests,
                    successes=self.calls.successes["search/sampler"] - initial_successes,
                )
            selection.extend(
                reconstruction_sampler_v3.validate_selection({"selected": ids}, context)
            )
            write(self.out / name, record)
            return json.dumps({"selected": selection})

        try:
            if self.arm == "bayes":
                parent = self.records[self.parent]["scores"] if cid else None
                ids = (
                    self.bayes.select(cid, self.parent, parent)
                    if cid
                    else list(range(len(self.val)))
                )
                measured = buy(ids)
                scores = self.bayes.observe(
                    cid, self.parent, ids, [r["score"] for r in measured], parent
                ).tolist()
            else:
                sampled = sample_candidate(
                    "planner" if self.arm == "agent" else self.arm,
                    cid,
                    prompt,
                    self.parent,
                    self.val,
                    self.store,
                    buy,
                    complete=choose,
                    k=K,
                    seed=self.args.seed,
                    objective=base.OBJECTIVE,
                    candidate_dollar_cap=1.5,
                )
                ids, scores = sampled["observed"], sampled["scores"]
                if (
                    self.arm == "agent"
                    and cid
                    and (ids[24:] != selection or len(selection) != 96 or sampled["fallback_count"])
                ):
                    raise RuntimeError(
                        "Agent failed strict selection; no fallback arm is substituted"
                    )
            if [r["item"] for r in bought] != ids or len(set(ids)) != len(ids):
                raise RuntimeError("Purchase alignment failed")
        except Exception as error:
            self.reason = self.calls.stop_reason or (
                "dollar_cap" if isinstance(error, BudgetExceeded) else "validation_error"
            )
            self.validation_events(
                dict(
                    event="incomplete",
                    candidate_id=cid,
                    reason=str(error),
                    completed_ids=[r["item"] for r in bought],
                )
            )
            raise
        after = self.calls.snapshot()
        observed = set(ids)
        provenance = ["measured" if i in observed else "inherited" for i in range(len(self.val))]
        self.pending = dict(
            candidate_id=cid,
            parent_id=self.parent,
            prompt=prompt,
            prompt_sha256=base.sha256(prompt),
            edge_sha256=base.sha256(
                self.records[self.parent]["prompt_sha256"] + base.sha256(prompt)
            )
            if cid
            else None,
            observed=ids,
            scores=scores,
            provenance=provenance,
            iteration=self.iteration,
            validation_dollars=after["stage_dollars"].get("search/validation", 0)
            - before["stage_dollars"].get("search/validation", 0),
            sampler_dollars=after["stage_dollars"].get("search/sampler", 0)
            - before["stage_dollars"].get("search/sampler", 0),
        )
        return [(s, {"provenance": p}) for s, p in zip(scores, provenance, strict=True)]


def run(seed, arm):
    check_freeze()
    require_engine()
    fixture = load_fixture()
    directory = OUT / f"{arm}_s{seed}"
    if arm == "agent":
        from validation_sampling.maintained_agent import verify_runtime

        verify_runtime()
        maintained_agent_v2.run_selection.__globals__["MODEL"] = AGENT
        reconstruction_sampler_v3.MODEL_PARAMETERS = {
            **reconstruction_sampler_v3.MODEL_PARAMETERS,
            "reasoning": {"effort": "high"},
            "tool_choice": "auto",
        }
    api = client(directory.name, cap(arm), directory)
    directory.mkdir(exist_ok=False)
    search = Search(settings(seed, arm), fixture, api, directory)
    try:
        result = search.run()
    except Exception as e:
        write(directory / "failed.json", dict(error_type=type(e).__name__, error=str(e)))
        raise
    finally:
        result = search.result()
        if result.get("selected_candidate"):
            write(
                directory / "finalist.json",
                {
                    k: result[k]
                    for k in ("seed", "arm", "selected_index", "selected_candidate", "stop_reason")
                },
            )
    print(
        json.dumps(
            dict(
                run=directory.name,
                candidates=result["validated_candidates"],
                tasks=result["task_executions"],
                dollars=result["dollars"],
                stop=result["stop_reason"],
            )
        ),
        flush=True,
    )


def suite():
    check_freeze()
    jobs = [(s, a) for s in SEEDS for a in ARMS]
    transport_halt = threading.Event()

    def one(job):
        s, a = job
        directory = OUT / f"{a}_s{s}"
        if directory.exists():
            if network_interruption(directory):
                transport_halt.set()
                return directory.name, "network_recovery_required"
            if (directory / "finalist.json").exists() or (directory / "failed.json").exists():
                return directory.name, "retained"
            raise RuntimeError(f"Incomplete directory needs reconciliation: {directory}")
        if transport_halt.is_set():
            return directory.name, "deferred_after_network_failure"
        with (OUT / f"{a}_s{s}.log").open("w") as f:
            p = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__)),
                    "run",
                    "--arm",
                    a,
                    "--seed",
                    str(s),
                    "--out",
                    str(OUT),
                ],
                stdout=f,
                stderr=subprocess.STDOUT,
            )
        failure = directory / "failed.json"
        if p.returncode and failure.exists() and "API transport failed" in failure.read_text():
            transport_halt.set()
        return directory.name, p.returncode

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = [future.result() for future in as_completed(pool.submit(one, j) for j in jobs)]
    for result in results:
        print(result, flush=True)
    if any(status not in (0, "retained") for _, status in results):
        raise SystemExit("Some searches stopped early. Inspect their logs before audit.")


def audit():
    check_freeze()
    fixture = load_fixture()
    finalists = {}
    for s in SEEDS:
        for a in ARMS:
            d = OUT / f"{a}_s{s}"
            if network_interruption(d):
                raise RuntimeError(f"Unresolved transport interruption in {d}")
            if (d / "finalist.json").exists():
                finalists[d.name] = json.loads((d / "finalist.json").read_text())
            elif not (d / "failed.json").exists():
                raise RuntimeError(f"Outstanding run {d}")
    directory = OUT / "audit"
    directory.mkdir(exist_ok=True)
    lockfile = directory / "locked_finalists.json"
    if lockfile.exists():
        if json.loads(lockfile.read_text()) != finalists:
            raise ValueError("Search endpoints differ from the locked audit panel.")
    else:
        write(lockfile, finalists)
    prompts = {
        base.sha256(f["selected_candidate"]): f["selected_candidate"] for f in finalists.values()
    }
    prompts[base.sha256(base.SEED)] = base.SEED
    api = client("heldout", AUDIT_CAP, directory)
    calls = base.Calls(directory, api, settings(0, "full"), audit=True)
    cache = {
        (r["candidate_sha256"], r["example_id"], r["replicate"])
        for r in rows(directory / "audit_ledger.jsonl")
        if r["event"] == "ok"
    }
    with ThreadPoolExecutor(max_workers=12) as pool:
        for h, prompt in prompts.items():
            jobs = [
                (e, r)
                for r in range(AUDIT_REPS)
                for e in fixture["test"]
                if (h, e["id"], r) not in cache
            ]
            base.collect_tasks(
                pool,
                lambda job: calls.task(prompt, job[0], "audit", {"replicate": job[1]}),
                jobs,
                [],
            )
            print("audited", h[:12], len(jobs), flush=True)
    report()


def report():
    observations = {}
    for r in rows(OUT / "audit/audit_ledger.jsonl"):
        if r["event"] == "ok":
            key = (r["candidate_sha256"], r["example_id"], r["replicate"])
            if key in observations:
                raise ValueError("Duplicate audit cell")
            observations[key] = r["score"]
    test = load_fixture()["test"]
    panel_path = OUT / "audit/locked_finalists.json"
    if not panel_path.exists():
        raise ValueError("The held-out finalist panel has not been locked.")
    panel = json.loads(panel_path.read_text())
    prompts = {base.sha256(row["selected_candidate"]) for row in panel.values()}
    prompts.add(base.sha256(base.SEED))
    expected = {(h, e["id"], rep) for h in prompts for e in test for rep in range(AUDIT_REPS)}
    if expected != observations.keys() or any(v not in (0, 1) for v in observations.values()):
        raise ValueError("A complete binary outcome panel is required for reporting.")
    runs = []
    ledger = json.loads((OUT / "budget.json").read_text())
    for seed in SEEDS:
        for arm in ARMS:
            d = OUT / f"{arm}_s{seed}"
            if not (d / "finalist.json").exists():
                continue
            s = json.loads((d / "optimization.json").read_text())
            if s["selected_candidate"] != panel[d.name]["selected_candidate"]:
                raise ValueError(f"Finalist differs from locked panel: {d.name}")
            h = base.sha256(s["selected_candidate"])
            vals = [observations.get((h, e["id"], r)) for e in test for r in range(AUDIT_REPS)]
            if any(x is None for x in vals):
                raise ValueError(f"Incomplete audit {d.name}")
            child = s["candidate_records"][1:]
            selector = s["stage_dollars"].get("search/sampler", 0)
            successful = [r for r in rows(d / "api_ledger.jsonl") if r["event"] == "ok"]
            common_cost = sum(
                (r["input_tokens"] * 0.12 + r["output_tokens"] * 0.24) / 1_000_000
                for r in successful
            )
            runs.append(
                dict(
                    seed=seed,
                    arm=arm,
                    candidates=s["validated_candidates"],
                    proposals=s["iterations"],
                    task_executions=s["task_executions"],
                    validation_executions=s["validation_requests"],
                    child_purchases=[len(c["observed"]) for c in child],
                    search_usd=s["dollars"],
                    selector_usd=selector,
                    standardized_search_usd=common_cost + selector,
                    charged_search_usd=ledger["buckets"]["paper_final_" + d.name]["charged_usd"],
                    test_accuracy=float(np.mean(vals)),
                    selected_index=s["selected_index"],
                    prompt_sha256=h,
                    stop=s["stop_reason"],
                    failed=(d / "failed.json").exists(),
                )
            )
    summary = {}
    for arm in ARMS:
        rr = [r for r in runs if r["arm"] == arm]
        full = {r["seed"]: r for r in runs if r["arm"] == "full"}
        if not rr:
            continue
        delta = np.array(
            [
                100 * (r["test_accuracy"] - full[r["seed"]]["test_accuracy"])
                for r in rr
                if r["seed"] in full
            ]
        )
        summary[arm] = {
            k: float(np.mean([r[k] for r in rr]))
            for k in (
                "candidates",
                "proposals",
                "task_executions",
                "validation_executions",
                "search_usd",
                "standardized_search_usd",
                "charged_search_usd",
                "selector_usd",
                "test_accuracy",
            )
        }
        n = sum(len(r["child_purchases"]) for r in rr)
        summary[arm].update(
            n_seeds=len(rr),
            mean_child_purchases=sum(sum(r["child_purchases"]) for r in rr) / n if n else None,
            all_reached_task_budget=all(r["stop"] == "task_budget" and not r["failed"] for r in rr),
            paired_difference_pp=float(delta.mean()) if len(delta) else None,
            paired_ci95_pp=(
                [
                    float(delta.mean() - 3.182446305 * delta.std(ddof=1) / 2),
                    float(delta.mean() + 3.182446305 * delta.std(ddof=1) / 2),
                ]
                if len(delta) == 4
                else None
            ),
        )
    result = dict(
        protocol="protocol.json",
        runs=runs,
        summary=summary,
        audit_cells=len(observations),
        audit_repeats=AUDIT_REPS,
        actual_suite_usd=ledger["charged_usd"],
        limits="Four seeds; shared reused test set; different serving protocol from colleague; label failures and dollar-limited endpoints.",
    )
    write(OUT / "results.json", result)
    print(json.dumps(summary, indent=2), flush=True)


def load_fixture():
    raw = gzip.decompress(FIXTURE.read_bytes())
    if hashlib.sha256(raw).hexdigest() != FIXTURE_SHA256:
        raise ValueError("Hosted fixture differs from the frozen study.")
    fixture = json.loads(raw)
    expected = {"proposal": 150, "validation": 300, "test": 300}
    if {name: len(examples) for name, examples in fixture.items()} != expected:
        raise ValueError("Hosted split sizes changed.")
    ids = [row["id"] for examples in fixture.values() for row in examples]
    if len(set(ids)) != sum(expected.values()):
        raise ValueError("Duplicate example ID in hosted splits.")
    if hashlib.sha256(PRICES.read_bytes()).hexdigest() != PRICES_SHA256:
        raise ValueError("Hosted reservation prices differ from the frozen study.")
    return fixture


def require_engine():
    """Check the importable engine sources, including installs from local git archives."""
    import importlib.util

    spec = importlib.util.find_spec("gepa")
    if spec is not None and spec.origin:
        package = Path(spec.origin).parent
        digest = hashlib.sha256()
        for path in sorted(package.rglob("*.py")):
            digest.update(
                path.relative_to(package).as_posix().encode()
                + b"\0"
                + hashlib.sha256(path.read_bytes()).digest()
            )
        if digest.hexdigest() == "e8bc3facf961884faca73e7a434773231b3c1ba0eb79688072bf65bc1a268dd1":
            return
    raise RuntimeError(
        f"Install experiments/hosted_live/requirements.txt in a separate environment "
        f"for hosted GEPA revision {GEPA_COMMIT}."
    )


def network_interruption(directory):
    return any(
        r.get("event") == "error" and "API transport failed" in r.get("error", "")
        for r in rows(directory / "api_ledger.jsonl")
    )


def recover(seed, arm):
    """Archive a failed task transport attempt and restore its completed measurements."""
    check_freeze()
    require_engine()
    directory = OUT / f"{arm}_s{seed}"
    if not network_interruption(directory):
        raise ValueError("Recovery needs a recorded task transport failure.")
    if (OUT / "audit/locked_finalists.json").exists():
        raise ValueError("The audit panel is locked.")
    archive = OUT / "recovery" / directory.name
    archive.mkdir(parents=True, exist_ok=True)
    directory.rename(archive / str(time.time_ns()))
    run(seed, arm)


@contextmanager
def study_lock(exclusive):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / ".study.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        yield


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=["dry-run", "freeze", "run", "suite", "recover", "audit", "report"]
    )
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument(
        "--out", type=Path, default=OUT, help="Study directory, shared by search and audit."
    )
    args = parser.parse_args()
    OUT = args.out.resolve()
    if args.mode in ("run", "recover") and (args.arm is None or args.seed is None):
        parser.error("run and recover require --arm and --seed")
    if args.mode == "dry-run":
        load_fixture()
        print(json.dumps(manifest(), indent=2))
        return
    with study_lock(exclusive=args.mode != "run" and args.mode != "suite"):
        if args.mode == "freeze":
            load_fixture()
            if (OUT / "protocol.json").exists():
                raise FileExistsError("A frozen protocol already exists in this directory.")
            write(OUT / "protocol.json", manifest())
        elif args.mode == "run":
            if (OUT / "audit/locked_finalists.json").exists():
                raise ValueError("The audit panel is locked.")
            run(args.seed, args.arm)
        elif args.mode == "recover":
            recover(args.seed, args.arm)
        elif args.mode == "suite":
            require_engine()
            if not os.environ.get("OPENROUTER_API_KEY"):
                parser.error("suite requires OPENROUTER_API_KEY")
            from validation_sampling.maintained_agent import verify_runtime

            verify_runtime()
            suite()
        elif args.mode == "audit":
            audit()
        else:
            check_freeze()
            report()


if __name__ == "__main__":
    main()
