"""Reconstruction selectors with a named, bulk evidence interface for mini-SWE-agent."""

from collections import Counter
import json
from types import FunctionType

from validation_sampling import reconstruction_sampler as _v1
from validation_sampling.agent_evidence import MAX_EVIDENCE_PAGE_BYTES
from validation_sampling.change_sampler import validate_selection


PROTOCOL = 'reconstruction-v2'
MAX_OUTPUT_TOKENS = 6144
REASONING_EFFORT = 'low'
MODEL_PARAMETERS = {'temperature': .2, 'reasoning': {'effort': REASONING_EFFORT},
                    'provider': {'require_parameters': True}}
_DIRECTION_CHECK = (
    'Consider estimated-incorrect and estimated-correct items separately before merging their best candidates. '
    'For a carried 0, look for a specific repair such as extracting the correct span from a verbose prior answer. '
    'For a carried 1, look for a specific way the edit could break a correct answer, such as changing date precision, '
    'losing required words, or adding interpretation. Recent contrary purchases can make an inherited score suspect '
    'even when the edit is weak. Before finalizing, compare the strongest omitted estimated-correct cases against '
    'the weakest included estimated-incorrect cases, and the reverse. Choose stronger evidence without fixed quotas.'
)
_TASK_KEYS = (
    'id', 'question', 'gold_answer', 'source_answer_excerpt', 'parent_estimate', 'source_candidate',
    'parent_ancestry_hops', 'source_age', 'prior_purchase_count', 'historical_disagreement_x100',
    'later_purchased_candidate_count', 'later_scores_differing_from_source', 'latest_purchase',
)


_LOADER = '''"""Read immutable evidence pages as named dictionaries."""

import json
from pathlib import Path


INPUT = Path(__file__).resolve().parent


def load_manifest():
    with (INPUT / 'manifest.json').open(encoding='utf-8') as file:
        return json.load(file)


def _load_pages(manifest, pages_key, keys_key):
    records = []
    keys = manifest[keys_key]
    for name in manifest[pages_key]:
        with (INPUT / Path(name).name).open(encoding='utf-8') as file:
            records.extend(dict(zip(keys, row, strict=True)) for row in json.load(file))
    return records


def load_tasks():
    """Return all eligible task records in catalog order."""
    return _load_pages(load_manifest(), 'task_pages', 'task_keys')


def load_history():
    """Load earlier purchased measurements only when needed."""
    return _load_pages(load_manifest(), 'history_pages', 'history_fields')


def main():
    manifest = load_manifest()
    tasks = load_tasks()
    examples = []
    for parent_estimate in (0, 1):
        task = next((row for row in tasks if row['parent_estimate'] == parent_estimate), None)
        if task is not None:
            examples.append({key: task[key] for key in (
                'parent_estimate', 'source_candidate', 'parent_ancestry_hops', 'source_age',
                'later_scores_differing_from_source', 'latest_purchase',
            )} | {'question_excerpt': task['question'][:90] if task['question'] else None})
    print(json.dumps({
        'candidate_id': manifest['candidate_id'], 'parent_id': manifest['parent_id'],
        'edit': manifest['edit'], 'selection_count': manifest['selection_count'],
        'task_keys': manifest['task_keys'], 'risk_group_counts': manifest['risk_group_counts'],
        'examples_for_schema_only': examples,
    }, ensure_ascii=False, separators=(',', ':')))


if __name__ == '__main__':
    main()
'''


def make_context(frozen_messages, items, *, history, lineage, version='v2'):
    if version != 'v2':
        raise ValueError('Unknown reconstruction sampler version')
    context = _v1.make_context(frozen_messages, items, history=history, lineage=lineage)
    return {**context, 'protocol': PROTOCOL}


def single_messages(context):
    messages = _v1.single_messages(context)
    messages[0]['content'] += (f'\n\n{_DIRECTION_CHECK}\n'
                               'Emit the selected JSON on one compact line with no indentation.')
    return messages


single_schema = _v1.single_schema
recover_complete_selection = _v1.recover_complete_selection


def _summary(context):
    eligible = set(context['eligible_ids'])
    tasks = [dict(zip(_TASK_KEYS, row, strict=True)) for row in context['tasks'] if row[0] in eligible]
    by_estimate = Counter(row['parent_estimate'] for row in tasks)
    by_source = Counter(row['source_candidate'] for row in tasks)
    by_age = Counter(row['source_age'] for row in tasks)
    by_hops = Counter(row['parent_ancestry_hops'] for row in tasks)
    contrary = Counter(row['parent_estimate'] for row in tasks if row['later_scores_differing_from_source'])
    return dict(
        eligible_tasks=len(tasks), by_parent_estimate=dict(sorted(by_estimate.items())),
        by_source_candidate=dict(sorted(by_source.items())), by_source_age=dict(sorted(by_age.items())),
        by_parent_ancestry_hops=dict(sorted(by_hops.items())),
        later_disagreements_by_parent_estimate=dict(sorted(contrary.items())),
    )


def _agent_files(context):
    files = _v1._agent_files(context)
    manifest = json.loads(files['manifest.json'])
    manifest.update(protocol=PROTOCOL, task_keys=list(_TASK_KEYS), risk_group_counts=_summary(context))
    files['manifest.json'] = _v1._json(manifest)
    files['read_evidence.py'] = _LOADER
    if len(files['manifest.json'].encode('utf-8')) > MAX_EVIDENCE_PAGE_BYTES:
        raise ValueError('Reconstruction evidence manifest exceeds 7000 bytes')
    return files


def _agent_task(context):
    count = context['selection_count']
    edit = context.get('edit') or '(no wording difference)'
    return (
        f'{_v1._INSTRUCTIONS}\n\n{_DIRECTION_CHECK}\n\nCandidate edit: {edit}\n'
        'Aim for two Bash actions. First run python input/read_evidence.py once for the compact schema, counts '
        'and two preview rows. Then use one Python command for your own scoring, file write and submission. '
        'In Python, from input.read_evidence import load_tasks, load_history. load_tasks() gives all eligible '
        'rows as named dictionaries and takes care of page paths. load_history() is optional for a specific '
        'earlier purchased answer. The manifest has the supplied instructions and parent line. '
        'Use the purchased score as the source score, without recomputing exact match from an answer excerpt. '
        'Keep analysis in the script and output compact summaries. '
        f'Use your analysis to choose exactly {count} distinct eligible integer IDs. Write selection.json as '
        'one JSON object with the selected key. In the same Bash action run python input/submit.py selection.json. '
        'The helper checks count and eligibility and reports exact errors. A valid submission ends the run.'
    )


def run_agent(context, client, **kwargs):
    """Bind the v2 evidence interface to the unchanged maintained SDK and submission guard."""
    from validation_sampling.maintained_agent_v2 import run_selection

    original = run_selection.__globals__
    globals_for_run = original | {'build_agent_evidence': _agent_files, 'agent_task': _agent_task,
                                  'MODEL_KWARGS': original['MODEL_KWARGS'] | MODEL_PARAMETERS
                                  | {'max_tokens': MAX_OUTPUT_TOKENS}}
    bound = FunctionType(run_selection.__code__, globals_for_run, name='run_reconstruction_v2_agent',
                         argdefs=run_selection.__defaults__, closure=run_selection.__closure__)
    bound.__kwdefaults__ = dict(run_selection.__kwdefaults__ or {})
    return bound(context, client, **kwargs)
