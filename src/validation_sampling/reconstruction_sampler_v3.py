"""Reconstruction selectors with minimum coverage of both carried score groups."""

from collections import Counter
import json
from types import FunctionType

from validation_sampling import reconstruction_sampler as _v1
from validation_sampling import reconstruction_sampler_v2 as _v2
from validation_sampling.agent_evidence import MAX_EVIDENCE_PAGE_BYTES
from validation_sampling.change_sampler import SelectionProtocolError, _decode_response, validate_selection as _validate_ids


PROTOCOL = 'reconstruction-v3'
MIN_PER_PARENT_ESTIMATE = 16
MAX_OUTPUT_TOKENS = _v2.MAX_OUTPUT_TOKENS
REASONING_EFFORT = _v2.REASONING_EFFORT
MODEL_PARAMETERS = _v2.MODEL_PARAMETERS
single_schema = _v2.single_schema


_SUBMIT = '''"""Check both score groups before sending the maintained harness a submission."""

from contextlib import redirect_stdout
from io import StringIO
import json
import sys

from _submit_base import main as submit_base
from read_evidence import load_manifest, load_tasks


def main():
    output = StringIO()
    with redirect_stdout(output):
        status = submit_base()
    result = output.getvalue()
    if status:
        sys.stdout.write(result)
        return status
    selected = json.loads(result.splitlines()[-1])['selected']
    labels = {row['id']: str(row['parent_estimate']) for row in load_tasks()}
    floors = load_manifest()['minimum_per_parent_estimate']
    counts = {label: sum(labels[item] == label for item in selected) for label in floors}
    missing = {label: max(0, floors[label] - counts[label]) for label in floors}
    if any(missing.values()):
        print(json.dumps(dict(ok=False, error='Carried score coverage requirement failed.',
                              minimum_per_parent_estimate=floors, selected_by_parent_estimate=counts,
                              missing_by_parent_estimate=missing), separators=(',', ':')))
        return 2
    sys.stdout.write(result)
    return 0


if __name__ == '__main__':
    sys.exit(main())
'''


def _labels(context):
    eligible = set(context['eligible_ids'])
    return {row[0]: str(row[4]) for row in context['tasks'] if row[0] in eligible}


def _with_coverage(context):
    labels = _labels(context)
    if set(labels) != set(context['eligible_ids']) or set(labels.values()) - {'0', '1'}:
        raise ValueError('Reconstruction coverage requires a carried binary score for every eligible task')
    stock = Counter(labels.values())
    floors = {label: min(MIN_PER_PARENT_ESTIMATE, stock[label]) for label in ('0', '1')}
    if sum(floors.values()) > context['selection_count']:
        raise ValueError('The carried score coverage floors exceed the discretionary allowance')
    return {**context, 'protocol': PROTOCOL, 'minimum_per_parent_estimate': floors}


def make_context(frozen_messages, items, *, history, lineage, version='v3'):
    if version != 'v3':
        raise ValueError('Unknown reconstruction sampler version')
    return _with_coverage(_v2.make_context(frozen_messages, items, history=history, lineage=lineage))


def _coverage_instruction(context):
    zero = context['minimum_per_parent_estimate']['0']
    one = context['minimum_per_parent_estimate']['1']
    flexible = context['selection_count'] - zero - one
    return (f'Coverage requirement: choose at least {zero} IDs with carried score 0 and at least {one} with carried '
            f'score 1. Allocate the remaining {flexible} slots where the evidence is strongest. The carried score is '
            'the parent estimate in each task row. Count both groups before submitting.')


def _apply_coverage_wording(instructions, context):
    instructions = instructions.replace('where the evidence warrants it, without imposing a quota.',
                                        'within the coverage requirement.')
    instructions = instructions.replace('Choose stronger evidence without fixed quotas.',
                                        _coverage_instruction(context))
    return instructions


def _visible_catalog(context, allowed_ids):
    omitted = {'history', 'history_fields', 'eligible_ids', 'exploration_ids', 'tasks'}
    brief = {key: value for key, value in context.items() if key not in omitted}
    return {**brief, 'tasks': [row for row in context['tasks'] if row[0] in allowed_ids]}


def single_messages(context):
    instructions = _apply_coverage_wording(f'{_v1._INSTRUCTIONS}\n\n{_v2._DIRECTION_CHECK}', context)
    count = context['selection_count']
    output = (f'Select exactly {count} distinct integer IDs in priority order. Use only the ID in the first column '
              'of each eligible task row. Return a complete JSON object with the single key selected and an integer '
              'array on one compact line without indentation.')
    catalog = _visible_catalog(context, set(context['eligible_ids']))
    return [dict(role='system', content=f'{instructions}\n\n{output}'),
            dict(role='user', content=_v1._json(catalog))]


def validate_selection(raw, context):
    """Validate the exact budget and minimum group coverage on the trusted host."""
    selected = _validate_ids(raw, context)
    labels = _labels(context)
    counts = Counter(labels[item] for item in selected)
    floors = context['minimum_per_parent_estimate']
    if any(counts[label] < minimum for label, minimum in floors.items()):
        raise SelectionProtocolError(
            'Carried score coverage requirement failed. '
            f'Carried 0: {counts["0"]} selected, at least {floors["0"]} required. '
            f'Carried 1: {counts["1"]} selected, at least {floors["1"]} required.')
    return selected


def _repair_plan(selected, context):
    if (not isinstance(selected, list) or len(selected) != context['selection_count']
            or any(type(item) is not int for item in selected)):
        return None
    labels = _labels(context)
    seen, invalid = set(), {}
    for position, item in enumerate(selected):
        if item in labels and item not in seen:
            seen.add(item)
        else:
            invalid[position] = item
    counts = Counter(labels[item] for item in seen)
    floors = context['minimum_per_parent_estimate']
    deficits = {label: max(0, minimum - counts[label]) for label, minimum in floors.items()}
    max_valid_changes = max(0, sum(deficits.values()) - len(invalid))
    if not invalid and max_valid_changes == 0:
        return None
    return set(labels), seen, invalid, deficits, max_valid_changes


def eligibility_repair(raw, context):
    """Offer one model-only correction for an unambiguous complete list."""
    try:
        response = _decode_response(raw)
    except SelectionProtocolError:
        return None
    if isinstance(response, list):
        try:
            selected = validate_selection({'selected': response}, context)
        except SelectionProtocolError:
            return None
        instructions = ('Copy the supplied ordered list into a JSON object with only the selected key and an integer '
                        'array. Keep every integer at its original position.')
        return selected, [dict(role='system', content=instructions), dict(role='user', content=_v1._json(selected))]
    if not isinstance(response, dict) or set(response) != {'selected'}:
        return None
    selected = response['selected']
    plan = _repair_plan(selected, context)
    if plan is None:
        return None
    allowed, originally_valid, invalid, deficits, max_valid_changes = plan
    catalog = _visible_catalog(context, allowed if max_valid_changes else allowed - originally_valid)
    brief = {**catalog, 'original_selected': selected, 'invalid_ids_by_zero_based_position': invalid,
             'group_shortfalls_before_replacement': deficits, 'max_additional_valid_changes': max_valid_changes}
    instructions = (
        'Replace each listed invalid entry at its zero-based position with a distinct eligible task ID. '
        f'Change at most {max_valid_changes} other positions. Keep every remaining original ID in its position. '
        'Meet both carried-score group minimums in the complete list. Use the edit and purchased evidence to '
        'choose the replacements and, where required, which original IDs to replace. '
        'Return all selected IDs as one compact JSON object with only the selected key and an integer array.'
    )
    return selected, [dict(role='system', content=instructions), dict(role='user', content=_v1._json(brief))]


def validate_eligibility_repair(raw, context, original_ids):
    selected = validate_selection(raw, context)
    plan = _repair_plan(original_ids, context)
    if plan is None:
        original = validate_selection({'selected': original_ids}, context)
        if selected != original:
            raise SelectionProtocolError('The format correction changed originally valid IDs or positions')
        return selected
    _, _, invalid, _, max_valid_changes = plan
    changed = sum(before != after for position, (before, after) in enumerate(zip(original_ids, selected, strict=True))
                  if position not in invalid)
    if changed > max_valid_changes:
        raise SelectionProtocolError(f'The validation correction changed {changed} valid positions, at most '
                                     f'{max_valid_changes} were allowed')
    return selected


def _agent_files(context):
    files = _v2._agent_files(context)
    manifest = json.loads(files['manifest.json'])
    manifest.update(protocol=PROTOCOL, minimum_per_parent_estimate=context['minimum_per_parent_estimate'])
    files['manifest.json'] = _v1._json(manifest)
    if len(files['manifest.json'].encode('utf-8')) > MAX_EVIDENCE_PAGE_BYTES:
        raise ValueError('Reconstruction evidence manifest exceeds 7000 bytes')
    files['_submit_base.py'] = files['submit.py']
    files['submit.py'] = _SUBMIT
    return files


def _agent_task(context):
    return _apply_coverage_wording(_v2._agent_task(context), context)


def run_agent(context, client, **kwargs):
    """Add coverage validation to the existing mini-SWE-agent submission guard."""
    from validation_sampling.maintained_agent_v2 import run_selection

    original = run_selection.__globals__

    class CoverageWorkspace(original['_Workspace']):
        execute = FunctionType(original['_Workspace'].execute.__code__,
                               original['_Workspace'].execute.__globals__ | {'validate_selection': validate_selection},
                               argdefs=original['_Workspace'].execute.__defaults__)

    globals_for_run = original | {'build_agent_evidence': _agent_files, 'agent_task': _agent_task,
                                  '_Workspace': CoverageWorkspace,
                                  'MODEL_KWARGS': original['MODEL_KWARGS'] | MODEL_PARAMETERS
                                  | {'max_tokens': MAX_OUTPUT_TOKENS}}
    bound = FunctionType(run_selection.__code__, globals_for_run, name='run_reconstruction_v3_agent',
                         argdefs=run_selection.__defaults__, closure=run_selection.__closure__)
    bound.__kwdefaults__ = dict(run_selection.__kwdefaults__ or {})
    return bound(context, client, **kwargs)
