"""Paged purchased-only evidence and a selection helper for an established Bash agent."""

import json
import math

from validation_sampling.change_sampler import _INSTRUCTIONS


MAX_EVIDENCE_PAGE_BYTES = 7000
SUBMISSION_MARKER = 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'
PROTOCOL = 'paged-agent-evidence-v1'


# The isolated workspace can execute this standard-library-only helper. The
# trusted host independently validates any selection returned by the agent.
_SUBMIT_HELPER = f'''import json
from pathlib import Path
import sys

MARKER = {SUBMISSION_MARKER!r}


def decode_fields(pairs):
    result = {{}}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'Duplicate JSON key {{key!r}}')
        result[key] = value
    return result


def fail(report):
    print(json.dumps(dict(ok=False, **report), separators=(',', ':')))
    return 2


def main():
    if len(sys.argv) != 2:
        return fail(dict(parse_error='Usage: python input/submit.py selection.json'))
    manifest_path = Path(__file__).resolve().parent / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    expected = manifest['selection_count']
    try:
        response = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'), object_pairs_hook=decode_fields)
    except (OSError, UnicodeError, ValueError) as exc:
        return fail(dict(expected_count=expected, parse_error=str(exc)))
    if not isinstance(response, dict) or set(response) != {{'selected'}} or not isinstance(response['selected'], list):
        return fail(dict(expected_count=expected, parse_error='Use one JSON object with only a selected array.'))

    selected = response['selected']
    eligible = set(manifest['eligible_ids'])
    reserved = set(manifest['exploration_ids'])
    ints = [item for item in selected if type(item) is int]
    invalid = sorted(set(ints) - eligible)
    wrong_types = [index for index, item in enumerate(selected) if type(item) is not int]
    seen, duplicates = set(), set()
    for item in ints:
        if item in seen:
            duplicates.add(item)
        seen.add(item)
    valid_count = len(seen & eligible)
    missing = max(0, expected - valid_count)
    if len(selected) != expected or invalid or duplicates or wrong_types:
        return fail(dict(expected_count=expected, received_count=len(selected), valid_unique_count=valid_count,
                         invalid_ids=invalid, reserved_ids=sorted(set(invalid) & reserved),
                         unknown_ids=sorted(set(invalid) - reserved), duplicates=sorted(duplicates),
                         non_integer_positions=wrong_types, missing_count=missing,
                         extra_count=max(0, len(selected) - expected)))
    print(MARKER)
    print(json.dumps(dict(selected=selected), separators=(',', ':')))
    return 0


if __name__ == '__main__':
    sys.exit(main())
'''


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def _pages(prefix, rows, limit):
    pending = []
    size = 2
    pages = {}
    for row in rows:
        record = _json(row)
        width = len(record.encode('utf-8'))
        if width + 2 > limit:
            raise ValueError(f'A complete {prefix} record exceeds the page limit')
        if pending and size + 1 + width > limit:
            pages[f'{prefix}-{len(pages) + 1:03}.json'] = '[' + ','.join(pending) + ']'
            pending = []
            size = 2
        size += width + bool(pending)
        pending.append(record)
    if pending:
        pages[f'{prefix}-{len(pages) + 1:03}.json'] = '[' + ','.join(pending) + ']'
    return pages


def build_agent_evidence(context, *, page_bytes=MAX_EVIDENCE_PAGE_BYTES):
    """Return relative input filenames for a runner to mount read-only.

    Accepts the canonical measured-only context from change_sampler.make_context.
    Its global numerical item aliases are preserved on every page.
    """
    if type(page_bytes) is not int or not 1 <= page_bytes <= MAX_EVIDENCE_PAGE_BYTES:
        raise ValueError('Evidence page limit must be an integer between 1 and 7000 bytes')
    current, parent = context['candidate_id'], context['parent_id']
    if type(current) is not int or type(parent) is not int or not 0 <= parent < current:
        raise ValueError('Evidence requires an earlier parent and chronological integer candidate IDs')
    tasks, history = context['tasks'], context['history']
    size = len(tasks)
    task_fields, history_fields = context['task_fields'], context['history_fields']
    if not task_fields or any(len(row) != len(task_fields) or type(row[0]) is not int or row[0] != i
                              for i, row in enumerate(tasks)):
        raise ValueError('Task summaries require complete rows and stable ordered aliases')
    eligible, exploration = context['eligible_ids'], context['exploration_ids']
    all_ids = eligible + exploration
    if any(type(item) is not int for item in all_ids) or sorted(all_ids) != list(range(size)):
        raise ValueError('Eligible and exploration aliases must partition the tasks')
    count = context['selection_count']
    if type(count) is not int or not 1 <= count <= len(eligible):
        raise ValueError('Selection count must fit the eligible evidence')
    if history_fields != ['candidate_id', 'item_id', 'score', 'answer']:
        raise ValueError('Expected canonical purchased-history fields')
    for row in history:
        if len(row) != len(history_fields):
            raise ValueError('Expected a complete purchased history row')
        previous, item, score, answer = row
        if (type(previous) is not int or not 0 <= previous < current or type(item) is not int or
                not 0 <= item < size or type(score) not in (int, float) or not math.isfinite(score) or
                not 0 <= score <= 1 or (answer is not None and not isinstance(answer, str))):
            raise ValueError('History pages require purchased outcomes from earlier candidates only')

    eligible_set = set(eligible)
    task_pages = _pages('tasks', (row for row in tasks if row[0] in eligible_set), page_bytes)
    history_pages = _pages('history', history, page_bytes)
    manifest = dict(
        protocol=PROTOCOL, candidate_id=current, parent_id=parent, candidate_instruction=context.get('candidate_instruction'),
        parent_instruction=context.get('parent_instruction'), edit=context.get('edit'),
        prior_estimated_incumbent=context.get('prior_estimated_incumbent'), selection_count=count,
        eligible_ids=eligible, exploration_ids=exploration, task_fields=task_fields, history_fields=history_fields,
        history_provenance='Purchased measurements from completed earlier candidates only.',
        prior_baseline='Round 100 times prior historical disagreement. Adjust for concrete task-specific edit evidence.',
        task_pages=[f'input/{name}' for name in task_pages], history_pages=[f'input/{name}' for name in history_pages],
        selection_path='selection.json', page_limit_bytes=page_bytes,
    )
    manifest_text = _json(manifest)
    if len(manifest_text.encode('utf-8')) > MAX_EVIDENCE_PAGE_BYTES:
        raise ValueError('Selection manifest exceeds 7000 bytes')
    return {'manifest.json': manifest_text, **task_pages, **history_pages, 'submit.py': _SUBMIT_HELPER}


def agent_task(context):
    count = context['selection_count']
    return (f'{_INSTRUCTIONS}\n\nStart with cat input/manifest.json. It gives the exact eligible IDs, the edit, '
            'column names, and paths to small evidence pages. The task pages contain eligible IDs only. Read the pages '
            'you need or use Bash with the installed Python standard library to analyze them in place. Keep output short. '
            f'Write selection.json with one JSON object containing only the key selected and exactly {count} distinct '
            'integer IDs from the manifest. Then run python input/submit.py selection.json. The helper reports exact '
            'invalid and duplicate IDs if correction is needed. A valid submission ends the run.')
