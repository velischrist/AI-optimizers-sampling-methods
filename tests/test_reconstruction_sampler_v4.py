"""Grouped selection and exact slot-only repair on purchased-only fixtures."""

from copy import deepcopy
import json

import pytest

from validation_sampling import reconstruction_sampler_v3 as v3, reconstruction_sampler_v4 as v4
from validation_sampling.change_sampler import SelectionProtocolError
from test_reconstruction_sampler_v2 import _context as _v2_context


def _context():
    return v3._with_coverage(_v2_context())


def _valid():
    return {'carried_0': list(range(12, 44, 2)), 'carried_1': list(range(13, 45, 2)), 'flex': list(range(44, 60))}


def _flatten(response):
    return [item for ids in response.values() for item in ids]


def test_prompt_groups_every_eligible_row_without_exploration_or_history():
    context = _context()
    system, user = v4.single_messages(context)
    schema = v4.single_schema(context)
    catalog = json.loads(user['content'])
    grouped = catalog['tasks_by_carried_score']
    assert {row[0] for rows in grouped.values() for row in rows} == set(context['eligible_ids'])
    assert all(row[4] == int(group[-1]) for group, rows in grouped.items() for row in rows)
    assert not {'history', 'history_fields', 'exploration_ids', 'eligible_ids', 'tasks'} & catalog.keys()
    assert schema['required'] == ['carried_0', 'carried_1', 'flex'] and schema['additionalProperties'] is False
    for group, properties in schema['properties'].items():
        assert properties == {'type': 'array', 'items': {'type': 'integer'}, 'minItems': 16, 'maxItems': 16}
        assert f'{group} with exactly 16 integer IDs' in system['content']
    assert v4.MODEL_PARAMETERS == v3.MODEL_PARAMETERS and v4.MAX_OUTPUT_TOKENS == 6144


@pytest.mark.parametrize('zeros_in_flex', range(17))
def test_grouped_response_can_represent_each_v3_feasible_score_mix(zeros_in_flex):
    context = _context()
    response = {
        'carried_0': list(range(12, 44, 2)), 'carried_1': list(range(13, 45, 2)),
        'flex': list(range(60, 60 + zeros_in_flex * 2, 2)) + list(range(61, 61 + (16 - zeros_in_flex) * 2, 2)),
    }
    accepted = v4.validate_grouped_selection(json.dumps(response), context)
    assert accepted == v3.validate_selection({'selected': _flatten(response)}, context)
    assert sum(item % 2 == 0 for item in accepted) == 16 + zeros_in_flex


def test_wrong_group_slots_repaired_without_changing_any_valid_id_or_position():
    context = _context()
    original = _valid()
    original['carried_0'][2], original['carried_1'][4] = original['carried_1'][4], original['carried_0'][2]
    initial = deepcopy(original)
    with pytest.raises(SelectionProtocolError, match='wrong_carried_score'):
        v4.validate_grouped_selection(original, context)
    snapshot, messages, schema = v4.targeted_repair(original, context)
    brief = json.loads(messages[1]['content'])
    assert brief['invalid_slots_in_replacement_order'] == [
        {'group': 'carried_0', 'position': 2, 'original_id': 21, 'error': 'wrong_carried_score'},
        {'group': 'carried_1', 'position': 4, 'original_id': 16, 'error': 'wrong_carried_score'},
    ]
    assert snapshot == initial and schema['properties']['replacements']['minItems'] == 2
    remaining = {row[0] for rows in brief['tasks_by_carried_score'].values() for row in rows}
    assert {16, 21, 60, 61} <= remaining and not {12, 13, 44, 45}.intersection(remaining)
    final = v4.validate_targeted_repair({'replacements': [60, 61]}, context, snapshot)
    assert [i for i, pair in enumerate(zip(_flatten(initial), final, strict=True)) if pair[0] != pair[1]] == [2, 20]
    assert final[2] == 60 and final[20] == 61
    assert original == snapshot == initial
    for bad in ({'replacements': [61, 60]}, {'replacements': [60]}, {'replacements': [60, 61, 63]},
                {'replacements': [60, 61], 'flex': [1]}, {'replacements': [12, 61]},
                {'replacements': [60, 61.0]}):
        with pytest.raises(SelectionProtocolError):
            v4.validate_targeted_repair(bad, context, snapshot)


def test_duplicate_keeps_valid_carried_slot_and_repairs_only_duplicate_and_reserved():
    context = _context()
    original = _valid()
    original['flex'][0] = original['carried_0'][0]
    original['flex'][1] = context['exploration_ids'][0]
    snapshot, messages, _ = v4.targeted_repair(original, context)
    slots = json.loads(messages[1]['content'])['invalid_slots_in_replacement_order']
    assert [(slot['group'], slot['position'], slot['error']) for slot in slots] == [
        ('flex', 0, 'duplicate_id'), ('flex', 1, 'ineligible_id')]
    final = v4.validate_targeted_repair({'replacements': [61, 62]}, context, snapshot)
    assert final[:32] == _flatten(original)[:32] and final[32:34] == [61, 62]
    assert final[34:] == _flatten(original)[34:]
    with pytest.raises(SelectionProtocolError, match='duplicate_id'):
        v4.validate_targeted_repair({'replacements': [61, 61]}, context, snapshot)


def test_shortage_caps_floor_and_repair_fails_when_preserving_valid_slots_is_impossible():
    scarce = _v2_context()
    for row in scarce['tasks']:
        row[4] = int(row[0] == 13)
    context = v3._with_coverage(scarce)
    schema = v4.single_schema(context)
    assert [slot['maxItems'] for slot in schema['properties'].values()] == [16, 1, 31]
    response = {'carried_0': list(range(14, 30)), 'carried_1': [13], 'flex': list(range(30, 61))}
    assert len(v4.validate_grouped_selection(response, context)) == 48
    response['carried_1'][0], response['flex'][0] = response['flex'][0], response['carried_1'][0]
    assert v4.targeted_repair(response, context) is None
    scarce['tasks'][13][4] = 0
    context = v3._with_coverage(scarce)
    assert [slot['maxItems'] for slot in v4.single_schema(context)['properties'].values()] == [16, 32]


def test_incomplete_wrong_shape_or_unneeded_repairs_have_no_salvage():
    context = _context()
    valid = _valid()
    invalid_type = {**valid, 'carried_0': [True] + valid['carried_0'][1:]}
    for response in (valid, {'selected': _flatten(valid)}, {**valid, 'flex': valid['flex'][:-1]}, invalid_type,
                     json.dumps(valid)[:-2], json.dumps(valid).replace('{', '{"flex":[],', 1)):
        assert v4.targeted_repair(response, context) is None
    with pytest.raises(SelectionProtocolError, match='no supported slot correction'):
        v4.validate_targeted_repair({'replacements': [62]}, context, valid)
