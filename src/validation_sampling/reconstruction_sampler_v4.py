"""Grouped response and slot-only correction for the V4 single-call selector."""

from collections import Counter

from validation_sampling import reconstruction_sampler as _v1
from validation_sampling import reconstruction_sampler_v2 as _v2
from validation_sampling import reconstruction_sampler_v3 as _v3
from validation_sampling.change_sampler import SelectionProtocolError, _decode_response


PROTOCOL = 'reconstruction-v4-grouped-single'
MIN_PER_PARENT_ESTIMATE = _v3.MIN_PER_PARENT_ESTIMATE
MAX_OUTPUT_TOKENS = _v3.MAX_OUTPUT_TOKENS
REASONING_EFFORT = _v3.REASONING_EFFORT
MODEL_PARAMETERS = _v3.MODEL_PARAMETERS
validate_selection = _v3.validate_selection
_CARRIED = {'carried_0': '0', 'carried_1': '1'}


def make_context(frozen_messages, items, *, history, lineage, version='v4'):
    if version != 'v4':
        raise ValueError('Unknown reconstruction sampler version')
    return {**_v3.make_context(frozen_messages, items, history=history, lineage=lineage), 'protocol': PROTOCOL}


def _group_lengths(context):
    floors = context['minimum_per_parent_estimate']
    lengths = {group: floors[label] for group, label in _CARRIED.items()}
    lengths['flex'] = context['selection_count'] - sum(lengths.values())
    # Omit unused fields when a carried label is absent or a group consumes the allowance.
    return {group: count for group, count in lengths.items() if count}


def _schema(lengths):
    return dict(type='object', additionalProperties=False, required=list(lengths), properties={
        field: dict(type='array', items={'type': 'integer'}, minItems=count, maxItems=count)
        for field, count in lengths.items()
    })


def single_schema(context):
    return _schema(_group_lengths(context))


def _catalog(context, allowed):
    visible = _v3._visible_catalog(context, allowed)
    rows = visible.pop('tasks')
    visible['tasks_by_carried_score'] = {
        group: [row for row in rows if str(row[4]) == label] for group, label in _CARRIED.items()
    }
    return visible


def single_messages(context):
    base = _v3._apply_coverage_wording(f'{_v1._INSTRUCTIONS}\n\n{_v2._DIRECTION_CHECK}', context)
    lengths = _group_lengths(context)
    layout = ', '.join(f'{group} with exactly {count} integer IDs' for group, count in lengths.items())
    instruction = (
        f'Return one compact JSON object with these arrays: {layout}. '
        'For each carried group in the response, use its matching task catalog. Flex IDs can come from either catalog. '
        'Use only IDs in each row’s first column. Each ID can appear once across the entire response. '
        'Choose the strongest tasks within each carried group first, then use the flex slots where the remaining '
        'evidence is strongest. Keep IDs in priority order within each array.'
    )
    brief = _catalog(context, set(context['eligible_ids']))
    return [dict(role='system', content=f'{base}\n\n{instruction}'),
            dict(role='user', content=_v1._json(brief))]


def _decode_arrays(raw, lengths):
    response = _decode_response(raw)
    if not isinstance(response, dict) or set(response) != set(lengths):
        raise SelectionProtocolError(f'Expected exactly these selection arrays: {", ".join(lengths)}')
    for group, expected in lengths.items():
        values = response[group]
        if not isinstance(values, list) or len(values) != expected or any(type(item) is not int for item in values):
            raise SelectionProtocolError(f'Expected exactly {expected} integer IDs in {group}')
    return {group: response[group].copy() for group in lengths}


def _inspect_selection(grouped, labels):
    kept = set()
    invalid = []
    for group, ids in grouped.items():
        for position, item in enumerate(ids):
            score = labels.get(item)
            if score is None:
                error = 'ineligible_id'
            elif group in _CARRIED and score != _CARRIED[group]:
                error = 'wrong_carried_score'
            elif item in kept:
                error = 'duplicate_id'
            else:
                kept.add(item)
                continue
            invalid.append(dict(group=group, position=position, original_id=item, error=error))
    return kept, invalid


def validate_grouped_selection(raw, context):
    """Validate each slot and flatten the model's arrays in carried-0, carried-1, flex order."""
    grouped = _decode_arrays(raw, _group_lengths(context))
    _, invalid = _inspect_selection(grouped, _v3._labels(context))
    if invalid:
        raise SelectionProtocolError(f'Invalid grouped selection slots: {_v1._json(invalid)}')
    return validate_selection({'selected': [item for ids in grouped.values() for item in ids]}, context)


def _repair_details(grouped, labels):
    kept, invalid = _inspect_selection(grouped, labels)
    if not invalid:
        return None
    stock = set(labels) - kept
    available_by_label = Counter(labels[item] for item in stock)
    invalid_by_group = Counter(slot['group'] for slot in invalid)
    if len(invalid) > len(stock) or any(invalid_by_group[group] > available_by_label[label]
                                        for group, label in _CARRIED.items()):
        return None
    if invalid_by_group['flex'] == 0:
        needed = {_CARRIED[group] for group in invalid_by_group}
        stock = {item for item in stock if labels[item] in needed}
    return invalid, stock


def targeted_repair(raw, context):
    """Offer one correction for invalid slots in a complete, unambiguous grouped reply."""
    try:
        grouped = _decode_arrays(raw, _group_lengths(context))
    except SelectionProtocolError:
        return None
    repair = _repair_details(grouped, _v3._labels(context))
    if repair is None:
        return None
    invalid, stock = repair
    brief = _catalog(context, stock)
    brief['invalid_slots_in_replacement_order'] = invalid
    count = len(invalid)
    instructions = (
        f'Return one JSON object with the single key replacements and an array of exactly {count} integer IDs. '
        'Give one replacement per listed invalid slot, in the same order as the list. A carried group slot needs an '
        'ID from its matching task catalog. A flex slot can use either catalog. Use distinct IDs from the supplied '
        'rows, choosing the strongest remaining evidence for each slot. The host will preserve every valid original slot.'
    )
    messages = [dict(role='system', content=instructions), dict(role='user', content=_v1._json(brief))]
    return grouped, messages, _schema({'replacements': count})


def validate_targeted_repair(raw, context, original_grouped):
    """Apply only the model's explicit replacement IDs to previously invalid slots."""
    corrected = _decode_arrays(original_grouped, _group_lengths(context))
    repair = _repair_details(corrected, _v3._labels(context))
    if repair is None:
        raise SelectionProtocolError('The original selection has no supported slot correction')
    invalid, _ = repair
    replacements = _decode_arrays(raw, {'replacements': len(invalid)})['replacements']
    for slot, item in zip(invalid, replacements, strict=True):
        corrected[slot['group']][slot['position']] = item
    return validate_grouped_selection(corrected, context)
