"""Coverage, one bounded model correction, and trusted submission checks."""

import json
import os
import subprocess
import sys

import pytest

from validation_sampling import maintained_agent, reconstruction_sampler_v3 as v3
from validation_sampling.agent_evidence import SUBMISSION_MARKER
from validation_sampling.change_sampler import SelectionProtocolError
from test_maintained_agent import ToolModel
from test_reconstruction_sampler_v2 import _context as _v2_context


def _context():
    return v3._with_coverage(_v2_context())


def _response(ids):
    return {'selected': ids}


def test_catalog_only_exposes_eligible_rows_and_prompts_share_coverage():
    context = _context()
    system, user = v3.single_messages(context)
    catalog = json.loads(user['content'])
    assert catalog['minimum_per_parent_estimate'] == {'0': 16, '1': 16}
    assert [row[0] for row in catalog['tasks']] == context['eligible_ids']
    assert not {'history', 'history_fields', 'eligible_ids', 'exploration_ids'} & catalog.keys()
    for instructions in (system['content'], v3._agent_task(context)):
        assert 'at least 16 IDs with carried score 0 and at least 16 with carried score 1' in instructions
        assert 'remaining 16 slots' in instructions
        assert 'without fixed quotas' not in instructions
    assert v3.MAX_OUTPUT_TOKENS == 6144 and v3.MODEL_PARAMETERS['reasoning']['effort'] == 'low'


def test_coverage_rejects_starved_group_and_caps_floor_at_available_stock():
    all_zero = list(range(12, 108, 2))
    with pytest.raises(SelectionProtocolError, match='Carried 1: 0 selected, at least 16 required'):
        v3.validate_selection(_response(all_zero), _context())
    sparse = _v2_context()
    for row in sparse['tasks']:
        row[4] = int(row[0] in (1, 3, 17))
    sparse = v3._with_coverage(sparse)
    assert sparse['minimum_per_parent_estimate'] == {'0': 16, '1': 1}
    with pytest.raises(SelectionProtocolError, match='Carried 1: 0 selected, at least 1 required'):
        v3.validate_selection(_response(all_zero), sparse)
    assert v3.validate_selection(_response([17] + all_zero[1:]), sparse) == [17] + all_zero[1:]


def test_reserved_or_duplicate_slot_correction_preserves_all_other_positions():
    context = _context()
    original = [3, 13, 13] + list(range(15, 60))
    corrected = [62, 13, 64] + original[3:]
    ids, messages = v3.eligibility_repair(_response(original), context)
    brief = json.loads(messages[1]['content'])
    assert ids == original
    assert brief['invalid_ids_by_zero_based_position'] == {'0': 3, '2': 13}
    assert brief['max_additional_valid_changes'] == 0
    assert not {3, 13} & {row[0] for row in brief['tasks']}
    assert v3.validate_eligibility_repair(_response(corrected), context, original) == corrected
    with pytest.raises(SelectionProtocolError, match='changed 1 valid positions, at most 0'):
        v3.validate_eligibility_repair(_response([62, 61, 64] + original[3:]), context, original)


def test_quota_correction_discounts_invalid_slots_and_rejects_extra_changes():
    context = _context()
    original = [3] + list(range(12, 106, 2))
    _, messages = v3.eligibility_repair(_response(original), context)
    brief = json.loads(messages[1]['content'])
    assert brief['group_shortfalls_before_replacement'] == {'0': 0, '1': 16}
    assert brief['max_additional_valid_changes'] == 15
    corrected = list(range(13, 45, 2)) + original[16:]
    assert v3.validate_eligibility_repair(_response(corrected), context, original) == corrected
    with pytest.raises(SelectionProtocolError, match='changed 16 valid positions, at most 15'):
        v3.validate_eligibility_repair(_response(corrected[:16] + [290] + corrected[17:]), context, original)
    with pytest.raises(SelectionProtocolError, match='coverage requirement failed'):
        v3.validate_eligibility_repair(_response([13] + original[1:]), context, original)
    floor_only = [106] + original[1:]
    _, messages = v3.eligibility_repair(_response(floor_only), context)
    assert json.loads(messages[1]['content'])['max_additional_valid_changes'] == 16


def test_complete_bare_array_allows_copy_but_incomplete_and_ambiguous_shapes_do_not():
    context = _context()
    ids = list(range(12, 60))
    original, _ = v3.eligibility_repair(json.dumps(ids), context)
    assert original == ids
    assert v3.validate_eligibility_repair(_response(ids), context, original) == ids
    with pytest.raises(SelectionProtocolError, match='format correction changed'):
        v3.validate_eligibility_repair(_response([62] + ids[1:]), context, original)
    for raw in (_response(ids), _response(ids[:-1]), _response([True] + ids[1:]),
                json.dumps(_response(ids))[:-2], {'selection': ids},
                json.dumps(_response(ids)).replace('{', '{"selected":[],', 1)):
        assert v3.eligibility_repair(raw, context) is None


def test_immutable_helper_reports_floor_failures_with_no_submission_marker(tmp_path):
    inputs = tmp_path / 'input'
    inputs.mkdir()
    for name, content in v3._agent_files(_context()).items():
        (inputs / name).write_text(content, encoding='utf-8')
    selection = tmp_path / 'selection.json'
    selection.write_text(json.dumps(_response(list(range(12, 108, 2)))), encoding='utf-8')
    command = [sys.executable, 'input/submit.py', 'selection.json']
    rejected = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, timeout=5)
    assert rejected.returncode == 2 and SUBMISSION_MARKER not in rejected.stdout
    assert json.loads(rejected.stdout)['missing_by_parent_estimate'] == {'0': 0, '1': 16}
    selection.write_text(json.dumps(_response(list(range(12, 60)))), encoding='utf-8')
    accepted = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, check=True, timeout=5)
    marker, payload = accepted.stdout.splitlines()
    assert marker == SUBMISSION_MARKER and json.loads(payload) == _response(list(range(12, 60)))


@pytest.mark.skipif(os.getenv('GEPA_TEST_DOCKER') != '1' or not maintained_agent.DEPENDENCIES.is_dir(),
                    reason='Requires local Docker and the pinned mini-SWE SDK')
def test_real_sdk_and_docker_reject_helper_bypass_and_accept_covered_selection(tmp_path):
    client = ToolModel([
        ('bash', f'''python - <<'PY'
import json
selection = {{'selected': list(range(12, 108, 2))}}
with open('selection.json', 'w') as file:
    json.dump(selection, file)
print({SUBMISSION_MARKER!r})
print(json.dumps(selection))
PY'''),
        ('bash', '''python - <<'PY'
import json
from input.read_evidence import load_tasks
with open('selection.json', 'w') as file:
    json.dump({'selected': [row['id'] for row in load_tasks()[:48]]}, file)
PY
python input/submit.py selection.json'''),
    ])
    events = []
    selected, info = v3.run_agent(_context(), client, max_turns=8, trajectory_path=tmp_path / 'trace.json',
                                  log=events.append)
    assert selected == list(range(12, 60)) and info['invalid_submissions'] == 1
    assert any(row['event'] == 'submission_rejected' and 'Carried 1: 0 selected' in row['detail'] for row in events)
    assert any(row['event'] == 'submission_accepted' and row['selected'] == selected for row in events)
