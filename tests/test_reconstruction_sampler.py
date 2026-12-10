"""Small tests for purchased-source reconstruction and strict selector adapters."""

import json

import pytest

from validation_sampling import maintained_agent_v2, reconstruction_sampler as sampler
from validation_sampling.change_sampler import purchased_history
from validation_sampling.research_sampler import ObservationStore, sample_candidate


def _items():
    return [dict(id=f'item-{i}', question=f'What year and location apply to task {i}? ', answer=f'Gold {i}',
                 oracle_label='never disclose') for i in range(300)]


def _branched_inputs():
    items, store = _items(), ObservationStore()
    evaluate = lambda ids: [dict(score=i % 2, answer=f'source-{i}') for i in ids]
    sample_candidate('full', 0, 'Initial prompt', None, items, store, evaluate)
    branch1 = sample_candidate('random', 1, 'Parent prompt', 0, items, store, evaluate, k=60)
    branch2 = sample_candidate('random', 2, 'Other branch', 0, items, store,
                               lambda ids: [dict(score=1 - i % 2, answer=f'other-{i}') for i in ids], k=60)
    lineage = {0: None, 1: 0, 2: 0}
    history = purchased_history(store)
    return items, store, lineage, history, branch1, branch2


def test_inherited_source_follows_parent_line_and_marks_conflicting_purchases():
    items, store, lineage, history, branch1, branch2 = _branched_inputs()
    cross = next(i for i in branch2['observed'] if i not in branch1['observed'])
    direct = branch1['observed'][0]
    selected = []

    def complete(messages):
        context = sampler.make_context(messages, items, history=history, lineage=lineage)
        hdr = context['task_fields']
        assert context['parent_ancestry'] == [1, 0] and context['selection_count'] == 48
        assert len(context['history']) == 420 and len(context['eligible_ids']) == 288
        stale = dict(zip(hdr, context['tasks'][cross]))
        assert stale['source candidate'] == 0 and stale['parent ancestry hops'] == 1
        assert stale['parent estimate'] == cross % 2
        assert stale['purchased source answer excerpt'] == f'source-{cross}'
        assert stale['source age'] == 3 and stale['prior purchase count'] == 2
        assert stale['later candidate scores differing from source'] == 1
        assert stale['latest purchased [candidate,score]'] == [2, 1 - cross % 2]
        known = dict(zip(hdr, context['tasks'][direct]))
        assert known['parent ancestry hops'] == 0 and known['source candidate'] == 1
        assert known['source age'] == 2
        prompt = sampler.single_messages(context)
        assert 'exactly 48' in prompt[0]['content'] and 'A stale parent estimate' in prompt[0]['content']
        assert 'likely gains' in prompt[0]['content'] and 'regressions' in prompt[0]['content']
        assert 'without regrading that source' in prompt[0]['content']
        assert 'current child secret' not in prompt[1]['content'] and 'never disclose' not in prompt[1]['content']
        visible = json.loads(prompt[1]['content'])
        assert 'history' not in visible and visible['tasks'] == context['tasks']
        files = sampler._agent_files(context)
        manifest = json.loads(files['manifest.json'])
        assert manifest['parent_ancestry'] == [1, 0] and manifest['protocol'] == sampler.PROTOCOL
        task_rows = [r for p in manifest['task_pages'] for r in json.loads(files[p.removeprefix('input/')])]
        assert task_rows == [context['tasks'][i] for i in context['eligible_ids']]
        assert all('current child secret' not in content for content in files.values())
        picks = sampler.validate_selection({'selected': context['eligible_ids'][:48]}, context)
        selected.extend(picks)
        return json.dumps(dict(selected=picks))

    result = sample_candidate('planner', 3, 'Edited prompt', 1, items, store,
                               lambda ids: [dict(score=0, answer='current child secret') for _ in ids],
                               complete=complete, k=60)
    assert result['observed'] == result['exploration'] + selected and result['executions'] == 60
    assert result['fallback_count'] == 0
    assert result['scores'][cross] == (0 if cross in result['observed'] else cross % 2)


def test_invalid_purchased_history_and_lineage_are_rejected_before_model_evidence():
    items, store, lineage, history, _, _ = _branched_inputs()

    def complete(messages):
        with pytest.raises(ValueError, match='completed candidates'):
            sampler.make_context(messages, items, history=history, lineage={**lineage, 3: 0})
        with pytest.raises(ValueError, match='earlier candidates'):
            sampler.make_context(messages, items, history=[*history, dict(candidate_id=3, item=8, score=1)],
                                 lineage=lineage)
        future = {**lineage, 1: 2}
        with pytest.raises(ValueError, match='stable chronological parents'):
            sampler.make_context(messages, items, history=history, lineage=future)
        context = sampler.make_context(messages, items, history=history, lineage=lineage)
        return json.dumps(dict(selected=context['eligible_ids'][:48]))

    sample_candidate('planner', 3, 'Edited prompt', 1, items, store,
                     lambda ids: [dict(score=0) for _ in ids], complete=complete, k=60)


def test_full_question_and_gold_with_authoritative_source_score_and_excerpts():
    items = _items()
    items[0]['question'] = 'What was the exact long title? ' * 8
    items[0]['answer'] = 'An Act to provide for the better government ' * 5
    answer = 'Long purchased response ' * 12
    store = ObservationStore()
    sample_candidate('full', 0, 'Initial prompt', None, items, store,
                     lambda ids: [dict(score=1, answer=answer) for _ in ids])

    def complete(messages):
        ctx = sampler.make_context(messages, items, history=purchased_history(store), lineage={0: None})
        task = dict(zip(ctx['task_fields'], ctx['tasks'][0]))
        assert task['question'] == items[0]['question'] and task['gold answer'] == items[0]['answer']
        assert len(task['purchased source answer excerpt']) == 160
        assert task['purchased source answer excerpt'].endswith('…') and task['parent estimate'] == 1
        assert ctx['history'][0][-1] == answer
        assert 'aim to finish within three Bash actions' in sampler._agent_task(ctx)
        return json.dumps(dict(selected=ctx['eligible_ids'][:48]))

    sample_candidate('planner', 1, 'Edited prompt', 0, items, store,
                     lambda ids: [dict(score=0) for _ in ids], complete=complete, k=60)


def test_only_fully_preserved_exact_lists_can_receive_format_repair():
    context = {'selection_count': 48, 'eligible_ids': list(range(12, 300))}
    ids = list(range(50, 98))[::-1]
    array = json.dumps(ids)
    assert sampler.single_schema(context)['properties']['selected'] == dict(type='array', minItems=48, maxItems=48,
                                                                            items=dict(type='integer'))
    assert sampler.recover_complete_selection(array, context) == ids
    assert sampler.recover_complete_selection('```json\n{"selected":' + array + ',"why":"unfinished', context) == ids
    assert sampler.recover_complete_selection(json.dumps({'why': 'extra field', 'selected': ids}), context) == ids
    for invalid in (
        '{"selected":' + array[:-1], '{"selected":' + array + ',"selected":[]}',
        'An example is {"selected":' + array + '}', json.dumps(ids[:-1]), json.dumps([*ids[:-1], 0]),
        json.dumps([*ids[:-1], ids[0]]), json.dumps([*ids[:-1], True]),
    ):
        assert sampler.recover_complete_selection(invalid, context) is None


def test_agent_binding_reuses_selector_workflow_without_mutating_maintained_agent(monkeypatch):
    captured = []

    def fixture_run(context, client, **kwargs):
        captured.append((build_agent_evidence, agent_task, MODEL_KWARGS, client, kwargs))  # noqa: F821
        return [4], {'exit_status': 'Submitted'}

    monkeypatch.setitem(fixture_run.__globals__, 'MODEL_KWARGS', {'max_tokens': 6144})
    monkeypatch.setitem(fixture_run.__globals__, 'build_agent_evidence', object())
    monkeypatch.setitem(fixture_run.__globals__, 'agent_task', object())
    monkeypatch.setattr(maintained_agent_v2, 'run_selection', fixture_run)
    client = object()
    assert sampler.run_agent({}, client, candidate_cap=.25) == ([4], {'exit_status': 'Submitted'})
    assert captured == [(sampler._agent_files, sampler._agent_task, {'max_tokens': 2048}, client, {'candidate_cap': .25})]
    assert fixture_run.__globals__['MODEL_KWARGS']['max_tokens'] == 6144
