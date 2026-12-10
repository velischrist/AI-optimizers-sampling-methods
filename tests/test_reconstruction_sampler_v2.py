"""Named evidence loader, directional prompt, and maintained SDK adapter checks."""

import json
import os
import subprocess
import sys

import pytest

from validation_sampling import maintained_agent, reconstruction_sampler as v1, reconstruction_sampler_v2 as v2
from test_maintained_agent import ToolModel


def _context():
    ids = list(range(300))
    return dict(
        protocol=v2.PROTOCOL, candidate_id=2, parent_id=1, parent_ancestry=[1, 0],
        edit='Return the full date when the question requests it.',
        parent_instruction='Return the year.', candidate_instruction='Return the full date when requested.',
        eligible_ids=ids[12:], exploration_ids=ids[:12], selection_count=48,
        task_fields=list(v1._TASK_FIELDS),
        tasks=[
            [i, f'Which date is recorded for task {i}?', f'Gold {i}', f'Paid answer {i}', i % 2,
             i % 2, 1 - i % 2, 2 - i % 2, i % 2 + 1, 44, i % 3, i % 3, [1, i % 2]] for i in ids
        ],
        history_fields=['candidate_id', 'item_id', 'score', 'answer'],
        history=[[0, i, i % 2, f'Paid answer {i}'] for i in ids],
    )


def test_v2_loader_reconstructs_all_named_rows_and_lazy_history(tmp_path):
    context = _context()
    files = v2._agent_files(context)
    work = tmp_path / 'input'
    work.mkdir()
    for name, value in files.items():
        (work / name).write_text(value, encoding='utf-8')
    assert all(len(text.encode('utf-8')) <= 7000 for text in files.values())

    command = ('import json; from input.read_evidence import load_tasks, load_history; '
               'print(json.dumps({"tasks":load_tasks(),"history":load_history()}))')
    loaded = subprocess.run([sys.executable, '-c', command], cwd=tmp_path, capture_output=True, text=True,
                            check=True, timeout=5)
    data = json.loads(loaded.stdout)
    assert [r['id'] for r in data['tasks']] == context['eligible_ids']
    assert data['tasks'] == [dict(zip(v2._TASK_KEYS, context['tasks'][i], strict=True))
                             for i in context['eligible_ids']]
    assert data['history'] == [dict(zip(context['history_fields'], record, strict=True))
                               for record in context['history']]
    for filename in work.glob('history-*.json'):
        filename.unlink()
    summary = subprocess.run([sys.executable, 'input/read_evidence.py'], cwd=tmp_path, capture_output=True,
                             text=True, check=True, timeout=5)
    response = json.loads(summary.stdout)
    assert len(summary.stdout.encode('utf-8')) < 1800 and response['selection_count'] == 48
    counts = response['risk_group_counts']
    assert counts['eligible_tasks'] == 288
    assert counts['by_parent_estimate'] == counts['by_source_candidate'] == {'0': 144, '1': 144}
    assert counts['later_disagreements_by_parent_estimate'] == {'0': 96, '1': 96}
    assert len(response['examples_for_schema_only']) == 2
    assert all('id' not in example and 'question_excerpt' in example for example in response['examples_for_schema_only'])


def test_v2_directional_cutoff_check_is_shared_and_single_output_is_compact():
    context = _context()
    system, user = v2.single_messages(context)
    task = v2._agent_task(context)
    for text in (system['content'], task):
        assert 'strongest omitted estimated-correct' in text
        assert 'without fixed quotas' in text
    assert 'one compact line with no indentation' in system['content']
    assert 'Aim for two Bash actions' in task
    assert 'load_tasks, load_history' in task and 'python input/submit.py selection.json' in task
    assert len(json.loads(user['content'])['tasks']) == 300
    assert 'history' not in json.loads(user['content'])
    assert v2.MAX_OUTPUT_TOKENS == 6144 and v2.MODEL_PARAMETERS['reasoning']['effort'] == 'low'
    assert v2.single_schema(context) == v1.single_schema(context)


@pytest.mark.skipif(os.getenv('GEPA_TEST_DOCKER') != '1' or not maintained_agent.DEPENDENCIES.is_dir(),
                    reason='Requires local Docker and the pinned mini-SWE SDK')
def test_v2_real_sdk_and_docker_submit_after_two_mocked_model_calls(tmp_path):
    client = ToolModel([
        ('bash', 'python input/read_evidence.py'),
        ('bash', """python - <<'PY'
import json
from input.read_evidence import load_tasks
rows = load_tasks()
assert len(rows) == 288 and all('source_candidate' in row and 'question' in row for row in rows)
with open('selection.json', 'w') as file:
    json.dump({'selected': [row['id'] for row in rows[:48]]}, file)
PY
python input/submit.py selection.json"""),
    ])
    events = []
    trace = tmp_path / 'trajectory.json'
    selected, metadata = v2.run_agent(_context(), client, max_turns=8, trajectory_path=trace, log=events.append)
    assert selected == list(range(12, 60))
    assert metadata['workspace_actions'] == metadata['harness_model_calls'] == 2
    assert metadata['image_id'].startswith('sha256:')
    assert all(p['reasoning'] == {'effort': 'low'} and p['max_tokens'] == 6144 for p in client.payloads)
    assert any(r['event'] == 'submission_accepted' and r['selected'] == selected for r in events)
    assert json.loads(trace.read_text())['info']['config']['agent_type'] == 'minisweagent.agents.default.DefaultAgent'
