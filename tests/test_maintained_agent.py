import json
import os
from contextlib import nullcontext

import pytest

from validation_sampling import maintained_agent as maintained
from validation_sampling.agent_evidence import SUBMISSION_MARKER


pytestmark = pytest.mark.skipif(
    not maintained.DEPENDENCIES.is_dir(), reason="Requires the pinned local mini-SWE-agent runtime."
)


def context():
    ids = list(range(300))
    exploration = ids[:12]
    return dict(
        candidate_id=1, parent_id=0, edit="Check the bridge entity.",
        eligible_ids=ids[12:], exploration_ids=exploration, selection_count=48,
        task_fields=["ID", "question"], tasks=[[i, f"Question {i}?"] for i in ids],
        history_fields=["candidate_id", "item_id", "score", "answer"],
        history=[[0, i, i % 2, f"Answer {i}"] for i in ids],
    )


class ToolModel:
    attempts = 2
    timeout = 5.0

    def __init__(self, commands, *, bound=.002, retry_first=False):
        self.commands = iter(commands)
        self.payloads = []
        self.reserves = []
        self.bound = bound
        self.retry_first = retry_first

    def estimate(self, payload):
        return self.bound

    def reserve_block(self, amount):
        self.reserves.append(amount)
        return nullcontext()

    def post(self, payload, log):
        self.payloads.append(payload)
        turn = len(self.payloads)
        if turn == 1 and self.retry_first:
            log({"event": "transport_failure", "cost": .0002, "attempt": 0})
        log({"event": "billed", "cost": .001, "input_tokens": 20, "output_tokens": 15, "seconds": .1})
        name, command = next(self.commands)
        message = {
            "role": "assistant", "content": "", "tool_calls": [{
                "type": "function", "id": f"call-{turn}",
                "function": {"name": name, "arguments": json.dumps({"command": command})},
            }],
        }
        return {
            "id": f"response-{turn}", "provider": "stub", "_research_cost": .001,
            "choices": [{"message": message, "finish_reason": "tool_calls"}],
            "usage": {"cost": .001, "prompt_tokens": 20, "completion_tokens": 15,
                      "completion_tokens_details": {"reasoning_tokens": 7}},
        }, .1


class FakeWorkspace:
    image_id = "sha256:synthetic"
    commands = []

    def __init__(self, files, **kwargs):
        manifest = json.loads(files["manifest.json"])
        self.eligible = manifest["eligible_ids"]
        self.selection = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def read(self, path):
        assert path == "selection.json"
        return json.dumps({"selected": self.selection})

    def bash(self, command):
        self.commands.append(command)
        if command == "inspect":
            return dict(exit_code=0, stdout="summary\n", stderr="", timed_out=False, output_truncated=False)
        if command == "submit invalid":
            self.selection = [4] + self.eligible[:47]
        elif command in {"submit valid", "submit mismatch"}:
            self.selection = self.eligible[:48]
        else:
            raise AssertionError(command)
        emitted = self.eligible[1:49] if command == "submit mismatch" else self.selection
        stdout = "checked task file\nfinished diagnostics\n" + SUBMISSION_MARKER + "\n"
        stdout += json.dumps({"selected": emitted}) + "\n"
        return dict(exit_code=0, stdout=stdout, stderr="",
                    timed_out=False, output_truncated=False)


def test_upstream_agent_and_native_feedback_handle_one_invalid_then_valid_file(tmp_path, monkeypatch):
    monkeypatch.setattr(maintained, "AnalysisSandbox", FakeWorkspace)
    client = ToolModel([("bash", "submit invalid"), ("bash", "submit valid")], retry_first=True)
    events = []
    trajectory = tmp_path / "agent.json"
    selected, metadata = maintained.run_selection(context(), client, trajectory_path=trajectory, log=events.append)

    assert selected == list(range(12, 60))
    assert metadata["exit_status"] == "Submitted"
    assert metadata["invalid_submissions"] == 1
    assert metadata["provider_attempts"] == 3
    assert metadata["sampler_dollars"] == pytest.approx(.0022)
    tool_message = client.payloads[1]["messages"][-1]
    assert tool_message["role"] == "tool" and tool_message["tool_call_id"] == "call-1"
    assert "Invalid or reserved IDs: [4]." in tool_message["content"]
    assert "Model turns remaining: 7. Bash actions remaining: 7." in tool_message["content"]
    assert "Seconds remaining:" in tool_message["content"]
    assert "Write and submit a valid selection before these limits." in tool_message["content"]
    assert "Use the next Bash action" not in tool_message["content"]
    assert "at most 8 model turns and 8 Bash actions" in client.payloads[0]["messages"][1]["content"]
    system_prompt = client.payloads[0]["messages"][0]["content"]
    assert "earlier scores as authoritative" in system_prompt
    assert "Finish within 8 model turns." in system_prompt
    assert client.payloads[0]["model"] == maintained.MODEL
    assert client.payloads[0]["reasoning"] == {"effort": "medium"}
    assert client.payloads[0]["temperature"] == .2 and client.payloads[0]["max_tokens"] == 6144
    assert len(client.payloads[0]["tools"]) == 1
    assert client.payloads[0]["tools"][0]["function"]["name"] == "bash"
    assert [r["reasoning_tokens"] for r in events if r["event"] == "ok"] == [7, 7]

    sdk_trajectory = json.loads(trajectory.read_text())
    assert sdk_trajectory["info"]["config"]["agent_type"] == "minisweagent.agents.default.DefaultAgent"
    assert sdk_trajectory["info"]["mini_version"] == "2.4.6"
    assert sdk_trajectory["info"]["model_stats"]["instance_cost"] == pytest.approx(.0022)


def test_upstream_observation_prompts_submission_when_near_the_turn_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(maintained, "AnalysisSandbox", FakeWorkspace)
    client = ToolModel([("bash", "inspect")] * 4 + [("bash", "submit valid")])
    selected, _ = maintained.run_selection(
        context(), client, trajectory_path=tmp_path / "agent.json", log=lambda _: None,
    )

    assert len(selected) == 48
    assert "Use the next Bash action" not in client.payloads[3]["messages"][-1]["content"]
    observation = client.payloads[4]["messages"][-1]["content"]
    assert "Model turns remaining: 4. Bash actions remaining: 4." in observation
    assert "Use the next Bash action to write selection.json and run python input/submit.py selection.json." in observation


def test_defaultagent_stops_after_eight_model_turns_without_submission(tmp_path, monkeypatch):
    monkeypatch.setattr(maintained, "AnalysisSandbox", FakeWorkspace)
    client = ToolModel([("bash", "inspect")] * 8)
    with pytest.raises(maintained.MaintainedAgentError) as caught:
        maintained.run_selection(context(), client, trajectory_path=tmp_path / "agent.json", log=lambda _: None)

    assert caught.value.exit_status == "LimitsExceeded"
    assert len(client.payloads) == 8


def test_sdk_format_error_recovers_through_upstream_loop(tmp_path, monkeypatch):
    monkeypatch.setattr(maintained, "AnalysisSandbox", FakeWorkspace)
    client = ToolModel([("wrong_tool", "ignored"), ("bash", "submit valid")])
    events = []
    selected, metadata = maintained.run_selection(context(), client, trajectory_path=tmp_path / "agent.json",
                                                  log=events.append)
    assert len(selected) == 48 and metadata["harness_model_calls"] == 2
    assert metadata["sampler_dollars"] == pytest.approx(.002)
    assert [r["command"] for r in events if r["event"] == "tool"] == ["submit valid"]


def test_marker_payload_must_match_the_independently_validated_file(tmp_path, monkeypatch):
    monkeypatch.setattr(maintained, "AnalysisSandbox", FakeWorkspace)
    client = ToolModel([("bash", "submit mismatch"), ("bash", "submit valid")])
    selected, metadata = maintained.run_selection(
        context(), client, trajectory_path=tmp_path / "agent.json", log=lambda _: None,
    )
    assert selected == list(range(12, 60))
    assert metadata["invalid_submissions"] == 1
    assert "submission helper output does not match selection.json" in client.payloads[1]["messages"][-1]["content"]


def test_unaffordable_sdk_turn_never_dispatches_model(tmp_path, monkeypatch):
    monkeypatch.setattr(maintained, "AnalysisSandbox", FakeWorkspace)
    client = ToolModel([], bound=.26)
    events = []
    with pytest.raises(maintained.MaintainedAgentError) as caught:
        maintained.run_selection(context(), client, trajectory_path=tmp_path / "agent.json", log=events.append)
    assert caught.value.exit_status == "candidate_dollar_cap"
    assert not client.payloads and not client.reserves
    assert [r["event"] for r in events] == ["sampler_allowance_exhausted"]


@pytest.mark.skipif(os.getenv("GEPA_TEST_DOCKER") != "1", reason="Requires the local Docker daemon.")
def test_upstream_agent_uses_real_sandbox_to_write_and_submit(tmp_path):
    client = ToolModel([("bash", """python - <<'PY2'
import json
with open('input/manifest.json') as file:
    ids = json.load(file)['eligible_ids'][:48]
with open('selection.json', 'w') as file:
    json.dump({'selected': ids}, file)
PY2
printf 'prepared selection for validation\\n' && python input/submit.py selection.json""")])
    events = []
    result, metadata = maintained.run_selection(context(), client, trajectory_path=tmp_path / "agent.json",
                                                log=events.append)
    assert result == list(range(12, 60))
    assert metadata["image_id"].startswith("sha256:")
    assert any(r["event"] == "submission_accepted" for r in events)
