"""Exercise the final-paper arms through real GEPA with offline task responses."""

import sys
import json
import shutil
import io
from pathlib import Path
import pytest

import threading
from contextlib import contextmanager

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.hosted_live import run as trial
from experiments.hosted_live.engine import REFLECTION_SYSTEM, SEED
from validation_sampling.research_transport import BudgetExceeded


def hosted_engine():
    try:
        trial.require_engine()
    except RuntimeError as exc:
        pytest.skip(str(exc))


class OfflineClient:
    attempts = 1

    def __init__(self, fixture, *, fail_validation=False, reject_child=False):
        self.fixture = {item["question"]: item for rows in fixture.values() for item in rows}
        self.fail_validation = fail_validation
        self.reject_child = reject_child
        self.posts = []
        self.blocks = []
        self.child_validation_calls = 0
        self.active_block = False
        self.lock = threading.Lock()

    def estimate(self, payload):
        return 0.002

    def can_reserve(self, amount):
        return amount <= 1

    @contextmanager
    def reserve_block(self, amount):
        assert not self.active_block
        self.active_block = True
        self.blocks.append(amount)
        try:
            yield
        finally:
            self.active_block = False

    def post(self, payload, log):
        system, user = (message["content"] for message in payload["messages"][:2])
        with self.lock:
            self.posts.append(payload)
        log({"event": "transport_failure", "cost": 0.0001})
        if system == REFLECTION_SYSTEM:
            output = json.dumps(
                {"diagnosis": "Use specific evidence.", "instruction": "Return the short answer."}
            )
        elif payload["model"].startswith("google/"):
            output = "{}"
        else:
            example = self.fixture[user.rsplit("\nQuestion: ", 1)[1]]
            is_validation = example["id"].startswith("validation")
            if is_validation:
                assert self.active_block
            if self.fail_validation and is_validation and system != SEED:
                with self.lock:
                    self.child_validation_calls += 1
                    if self.child_validation_calls > 3:
                        raise BudgetExceeded("injected budget denial")
            output = "invalid" if system == SEED or self.reject_child else example["answer"]
        log({"event": "billed", "cost": 0.001})
        return {
            "choices": [{"message": {"content": output}, "finish_reason": "stop"}],
            "usage": {"cost": 0.001},
            "_research_cost": 0.001,
        }, 0.1


def fixture():
    return {
        split: [
            dict(
                id=f"{split}-{i}",
                question=f"Question {split}-{i}?",
                passages=f"Evidence {i}",
                answer=f"Gold {i}",
            )
            for i in range(n)
        ]
        for split, n in [("proposal", 12), ("validation", 300), ("test", 10)]
    }


@pytest.mark.parametrize("arm", trial.ARMS)
def test_real_engine_all_arms_and_cost_accounting(tmp_path, monkeypatch, arm):
    hosted_engine()
    f = fixture()
    api = OfflineClient(f)
    monkeypatch.setattr(trial, "client", lambda *args: api)

    def agent(context, *args, **kwargs):
        return context["eligible_ids"][:96], {}

    monkeypatch.setattr(trial.reconstruction_sampler_v3, "run_agent", agent)
    args = trial.settings(51, arm)
    args.candidate_limit = 2
    args.proposal_limit = 1
    s = trial.Search(args, f, api, tmp_path)
    r = s.run()
    assert r["validated_candidates"] == 2 and r["stop_reason"] == "candidate_limit"
    root, child = r["candidate_records"]
    assert len(root["observed"]) == 300
    assert len(child["observed"]) == (300 if arm == "full" else (194 if arm == "bayes" else 120))
    assert all(v == (1 if i in child["observed"] else 0) for i, v in enumerate(child["scores"]))
    assert r["task_executions"] == 300 + len(child["observed"]) + 6
    assert r["dollars"] == pytest.approx(len(api.posts) * 0.0011)
    assert not any("Question test-" in str(p) for p in api.posts)


def test_budget_stops_before_an_unaffordable_candidate(tmp_path, monkeypatch):
    hosted_engine()
    f = fixture()
    api = OfflineClient(f)
    monkeypatch.setattr(trial, "TASK_BUDGET", 425)
    s = trial.Search(trial.settings(51, "volatility"), f, api, tmp_path)
    r = s.run()
    assert r["validated_candidates"] == 1
    assert r["task_executions"] == 300 and r["stop_reason"] == "task_budget"
    assert r["sampler_requests"] == 0


def test_startup_recovery_reuses_only_original_seed_and_costs(tmp_path, monkeypatch):
    hosted_engine()
    f = fixture()
    api = OfflineClient(f)
    monkeypatch.setattr(trial, "OUT", tmp_path)
    archive = tmp_path / "recovery/full_s51/1"
    archive.mkdir(parents=True)
    old = dict(
        event="ok",
        call=1,
        stage="search/validation",
        candidate_id=0,
        iteration=0,
        parent_id=None,
        replicate=100,
        candidate_sha256=trial.base.sha256(trial.base.SEED),
        example_id=f["validation"][0]["id"],
        item=0,
        score=1,
        answer="Recovered",
        output="Recovered",
        cost=0.002,
    )
    (archive / "api_ledger.jsonl").write_text(json.dumps(old) + "\n")
    out = tmp_path / "full_s51"
    out.mkdir()
    args = trial.settings(51, "full")
    args.candidate_limit = 1
    search = trial.Search(args, f, api, out)
    result = search.run()
    assert len(api.posts) == 299
    assert result["task_executions"] == 300
    assert result["candidate_records"][0]["scores"][0] == 1
    assert result["dollars"] == pytest.approx(299 * 0.0011 + 0.002)


@pytest.mark.parametrize("arm", ["full", "random", "bayes"])
def test_recover_complete_task_and_proposer_history_without_new_calls(tmp_path, monkeypatch, arm):
    hosted_engine()
    f = fixture()
    monkeypatch.setattr(trial, "OUT", tmp_path)
    directory = tmp_path / f"{arm}_s51"
    directory.mkdir()
    args = trial.settings(51, arm)
    args.candidate_limit = 2
    args.proposal_limit = 1
    original = trial.Search(args, f, OfflineClient(f), directory).run()
    archive = tmp_path / "recovery" / directory.name
    archive.mkdir(parents=True)
    shutil.move(str(directory), archive / directory.name)
    directory.mkdir()

    class NoNetwork:
        def post(self, *args, **kwargs):
            raise AssertionError("Recovery purchased a duplicate")

        def estimate(self, payload):
            return 0.0

    recovered = trial.Search(args, f, NoNetwork(), directory).run()
    assert recovered["selected_candidate"] == original["selected_candidate"]
    assert recovered["task_executions"] == original["task_executions"]
    assert recovered["dollars"] == pytest.approx(original["dollars"])
    for left, right in zip(original["candidate_records"], recovered["candidate_records"]):
        assert left["scores"] == right["scores"] and left["observed"] == right["observed"]


def test_uncertain_timeout_retry_keeps_atomic_budget_without_false_wave_cap(tmp_path, monkeypatch):
    from validation_sampling import research_transport as transport

    calls = []

    def request(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise TimeoutError("injected network interruption")
        return io.BytesIO(
            json.dumps(
                {
                    "choices": [{"message": {"content": "answer"}, "finish_reason": "stop"}],
                    "usage": {"cost": 0.00001},
                }
            ).encode()
        )

    monkeypatch.setattr(transport, "urlopen", request)
    monkeypatch.setattr(transport.time, "sleep", lambda seconds: None)
    api = trial.Client(
        "test",
        "https://example.invalid",
        tmp_path / "budget.json",
        limit_usd=1,
        prices={trial.TASK: {"prompt": 0.000001, "completion": 0.000001}},
        attempts=2,
    )
    directory = tmp_path / "full_s51"
    directory.mkdir()
    search = trial.Search(trial.settings(51, "full"), fixture(), api, directory)
    payload = {
        "model": trial.TASK,
        "messages": [{"role": "user", "content": "test"}],
        "max_tokens": 8,
    }
    measured = []
    try:
        search.collect(
            [0],
            lambda i: search.calls.post(payload, "search/validation", {"item": i}),
            lambda i: payload,
            "search/validation",
            measured,
        )
    finally:
        search.pool.shutdown(wait=True)
    assert len(calls) == 2 and len(measured) == 1
    state = api.budget.snapshot()
    assert state["charged_usd"] > 0.00001 and not state["pending"]
    assert search.calls.snapshot()["dollars"] == pytest.approx(state["charged_usd"])


def test_paper_aggregate_cap_preserves_audit_reserve(tmp_path, monkeypatch):
    monkeypatch.setattr(trial, "MAX_SUITE_DOLLARS", 1.0)
    monkeypatch.setattr(trial, "AUDIT_CAP", 0.3)
    path = tmp_path / "budget.json"
    first = trial.PaperLedger(path, bucket="paper_final_a", bucket_limit=1.0)
    second = trial.PaperLedger(path, bucket="paper_final_b", bucket_limit=1.0)
    audit = trial.PaperLedger(path, bucket="paper_final_heldout", bucket_limit=1.0)
    key = first.reserve(0.6)
    with pytest.raises(trial.BudgetExceeded, match="audit funds"):
        second.reserve(0.2)
    first.settle(key, 0.6)
    key = second.reserve(0.1)
    second.settle(key, 0.1)
    key = audit.reserve(0.3)
    with pytest.raises(trial.BudgetExceeded, match="total dollar"):
        audit.reserve(0.01)
    audit.settle(key, 0.3)
    assert first.snapshot()["charged_usd"] == pytest.approx(1.0)


def test_frozen_inputs_and_dry_run(tmp_path, monkeypatch, capsys):
    out = tmp_path / "unused"
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(sys, "argv", ["run.py", "dry-run", "--out", str(out)])
    trial.main()
    plan = json.loads(capsys.readouterr().out)
    assert plan["task_budget"] == 3000 and plan["k"] == 120
    assert plan["suite_max_dollars"] == 19.9
    assert plan["gepa_commit"] == trial.GEPA_COMMIT and len(plan["arms"]) == 5
    assert not out.exists()


def test_rejected_selector_does_not_substitute_policy(tmp_path, monkeypatch):
    hosted_engine()
    f = fixture()
    api = OfflineClient(f)
    monkeypatch.setattr(trial, "client", lambda *args: api)
    monkeypatch.setattr(
        trial.reconstruction_sampler_v3, "run_agent", lambda *args, **kwargs: ([], {})
    )
    args = trial.settings(51, "agent")
    args.candidate_limit = 2
    args.proposal_limit = 1
    s = trial.Search(args, f, api, tmp_path)
    with pytest.raises(Exception):
        s.run()
    assert len(s.records) == 1
    incomplete = trial.rows(tmp_path / "candidates.jsonl")[-1]
    assert incomplete["event"] == "incomplete" and len(incomplete["completed_ids"]) == 24


def test_recovery_reuses_completed_agent_selection(tmp_path, monkeypatch):
    hosted_engine()
    f = fixture()
    monkeypatch.setattr(trial, "OUT", tmp_path)
    monkeypatch.setattr(trial, "client", lambda *args: OfflineClient(f))

    def initial_selection(context, *args, **kwargs):
        kwargs["log"]({"event": "billed", "cost": 0.02})
        return context["eligible_ids"][:96], {}

    monkeypatch.setattr(trial.reconstruction_sampler_v3, "run_agent", initial_selection)
    directory = tmp_path / "agent_s51"
    directory.mkdir()
    args = trial.settings(51, "agent")
    args.candidate_limit = 2
    args.proposal_limit = 1
    initial = trial.Search(args, f, OfflineClient(f), directory).run()
    archive = tmp_path / "recovery" / "agent_s51" / "1"
    archive.parent.mkdir(parents=True)
    directory.rename(archive)
    directory.mkdir()

    def no_network(*args, **kwargs):
        raise AssertionError("Recovery requested an already purchased observation")

    monkeypatch.setattr(trial.reconstruction_sampler_v3, "run_agent", no_network)
    api = OfflineClient(f)
    monkeypatch.setattr(api, "post", no_network)
    recovered = trial.Search(args, f, api, directory).run()
    assert (
        recovered["candidate_records"][-1]["scores"] == initial["candidate_records"][-1]["scores"]
    )
    assert recovered["stage_dollars"] == pytest.approx(initial["stage_dollars"])


def test_audit_requires_all_endpoints_before_calling_provider(tmp_path, monkeypatch):
    monkeypatch.setattr(trial, "OUT", tmp_path)
    trial.write(tmp_path / "protocol.json", trial.manifest())
    with pytest.raises(RuntimeError, match="Outstanding run"):
        trial.audit()
    assert not (tmp_path / "audit").exists()


def test_audit_deduplicates_prompts_and_resumes_without_rebilling(tmp_path, monkeypatch):
    monkeypatch.setattr(trial, "OUT", tmp_path)
    f = fixture()
    monkeypatch.setattr(trial, "load_fixture", lambda: f)
    monkeypatch.setattr(trial, "check_freeze", lambda: None)
    api = OfflineClient(f)
    monkeypatch.setattr(trial, "client", lambda *args: api)
    monkeypatch.setattr(trial, "report", lambda: None)
    for seed in trial.SEEDS:
        for arm in trial.ARMS:
            directory = tmp_path / f"{arm}_s{seed}"
            trial.write(directory / "finalist.json", {"selected_candidate": "One shared prompt."})
    failed = tmp_path / "agent_s51"
    trial.write(failed / "failed.json", {"error": "selector turn limit"})
    trial.audit()
    assert len(api.posts) == 2 * len(f["test"])
    locked = json.loads((tmp_path / "audit/locked_finalists.json").read_text())
    assert len(locked) == 20 and "agent_s51" in locked
    trial.audit()
    assert len(api.posts) == 2 * len(f["test"])
    trial.write(failed / "finalist.json", {"selected_candidate": "Changed finalist"})
    with pytest.raises(ValueError, match="locked audit panel"):
        trial.audit()
    assert len(api.posts) == 2 * len(f["test"])


def test_sources_and_fixture_are_frozen_before_search(tmp_path, monkeypatch):
    monkeypatch.setattr(trial, "OUT", tmp_path)
    original = trial.manifest()
    trial.write(tmp_path / "protocol.json", original)
    trial.check_freeze()
    monkeypatch.setattr(trial, "K", 60)
    with pytest.raises(ValueError, match="Frozen settings"):
        trial.check_freeze()
