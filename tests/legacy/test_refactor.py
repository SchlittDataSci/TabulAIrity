"""Offline regressions for the scheduler and request compatibility."""
import asyncio
import json
import os
import sys
import threading
import time
from collections import Counter
from types import SimpleNamespace

os.environ.setdefault('LITELLM_LOCAL_MODEL_COST_MAP', 'True')

import networkx as nx
import pandas as pd
import pytest
from tabulairity import core


def graph(nodes, edges):
    result = nx.MultiDiGraph()
    for name, settings in nodes.items():
        result.add_node(name, prompt=f'{name}|', persona='tester', tokens=100,
                        model='test', fx='pass', extra_params=None)
        result.nodes[name].update(settings)
    for edge in edges:
        source, target, *fx = edge
        cleaner = fx[0] if fx else 'null'
        result.add_edge(source, target, key=cleaner, fx=cleaner, prompt='')
    return result


class Model:
    def __init__(self):
        self.responses = {}
        self.delays = {}
        self.prompts = {}
        self.personas = {}
        self.calls = Counter()
        self.starts = {}
        self.finishes = {}
        self.active = 0
        self.maxActive = 0
        self.hook = None
        self.lock = threading.Lock()

    def __call__(self, prompt, persona, **kwargs):
        name = prompt.split('|')[0]
        with self.lock:
            self.calls[name] += 1
            self.prompts[name] = prompt
            self.personas[name] = persona
            self.starts[name] = time.monotonic()
            self.active += 1
            self.maxActive = max(self.active, self.maxActive)
        try:
            if self.hook:
                self.hook(name)
            time.sleep(self.delays.get(name, 0))
            response = self.responses.get(name, name.lower())
            if isinstance(response, Exception):
                raise response
            return response
        finally:
            with self.lock:
                self.finishes[name] = time.monotonic()
                self.active -= 1


@pytest.fixture
def model(monkeypatch):
    fake = Model()
    monkeypatch.setattr(core, 'askChatQuestion', fake)
    monkeypatch.setattr(core, 'getYN', lambda text: str(text).lower())
    return fake


def run(G, variables=None, functions=None, workers=4, tolerant=False):
    return asyncio.run(core.walkChatNetAsync(G, functions or {}, variables or {}, 0,
                                             workers, tolerant))


def test_independent_nodes_on_linear_path_queue_early(model):
    G = graph({'Start': {}, 'Slow': {}, 'Early': {}},
              [('Start', 'Slow'), ('Slow', 'Early')])
    model.delays['Slow'] = .05
    result = run(G, workers=2)
    assert result['success']
    assert model.starts['Early'] < model.finishes['Slow']
    assert model.maxActive == 2


def test_fast_branch_continues_while_other_branch_runs(model):
    G = graph({'Start': {}, 'Slow': {}, 'Fast': {}, 'Child': {'prompt': 'Child|[Fast]'}},
              [('Start', 'Slow'), ('Start', 'Fast'), ('Fast', 'Child')])
    model.delays.update(Slow=.07, Fast=.01)
    assert run(G, workers=2)['success']
    assert model.finishes['Fast'] <= model.starts['Child'] < model.finishes['Slow']


def test_join_waits_for_all_data_and_persona_and_runs_once(model):
    G = graph({'Start': {}, 'A': {}, 'B': {},
               'Join': {'prompt': 'Join|[A]', 'persona': '[B_raw]'}},
              [('Start', 'A'), ('Start', 'B'), ('A', 'Join'), ('B', 'Join')])
    model.delays['B'] = .04
    assert run(G)['success']
    assert model.calls['Join'] == 1
    assert model.prompts['Join'] == 'Join|a'
    assert model.personas['Join'] == 'b'
    assert model.starts['Join'] >= model.finishes['B']


@pytest.mark.parametrize('verdict', ['yes', 'no'])
def test_conditional_edge_gates_all_descendants(model, verdict):
    G = graph({'Start': {}, 'Filter': {}, 'A': {}, 'B': {}},
              [('Start', 'Filter'), ('Filter', 'A', 'isYes'), ('A', 'B')])
    model.responses['Filter'] = verdict
    model.delays['Filter'] = .04
    assert run(G)['success']
    if verdict == 'no':
        assert not model.calls['A'] and not model.calls['B']
    else:
        assert model.starts['A'] >= model.finishes['Filter']
        assert model.starts['B'] >= model.finishes['Filter']


def test_bypass_path_still_waits_for_upstream_filter(model):
    G = graph({'Start': {}, 'Filter': {}, 'A': {}, 'Join': {}, 'Tail': {}},
              [('Start', 'Filter'), ('Start', 'Join'), ('Filter', 'A', 'isYes'),
               ('A', 'Join'), ('Join', 'Tail')])
    model.responses['Filter'] = 'no'
    model.delays['Filter'] = .04
    assert run(G)['success']
    assert not model.calls['A']
    assert model.starts['Join'] >= model.finishes['Filter']
    assert model.starts['Tail'] >= model.finishes['Filter']


def test_gate_edge_finishes_before_descendants_are_dispatched(model):
    edgeFinished = []
    def slowFilter(response, variables):
        time.sleep(.03)
        variables['filter_side_effect'] = 'settled'
        edgeFinished.append(time.monotonic())
        return True
    G = graph({'Start': {}, 'Filter': {}, 'A': {}, 'B': {'prompt': 'B|[filter_side_effect]'}},
              [('Start', 'Filter'), ('Filter', 'A', 'slowFilter'), ('A', 'B')])
    assert run(G, functions={'slowFilter': slowFilter})['success']
    assert model.starts['A'] >= edgeFinished[0]
    assert model.starts['B'] >= edgeFinished[0]
    assert model.prompts['B'] == 'B|settled'


def test_pruned_gate_does_not_block_live_merge_path(model):
    G = graph({'Start': {}, 'Reject': {}, 'DeadFilter': {}, 'Live': {}, 'Join': {}},
              [('Start', 'Reject'), ('Reject', 'DeadFilter', 'isYes'),
               ('DeadFilter', 'Join', 'isYes'), ('Start', 'Live'), ('Live', 'Join')])
    model.responses['Reject'] = 'no'
    assert run(G)['success']
    assert not model.calls['DeadFilter']
    assert model.calls['Join'] == 1


def test_parallel_conditions_same_target_run_once(model):
    G = graph({'Start': {}, 'Filter': {}, 'Child': {}},
              [('Start', 'Filter'), ('Filter', 'Child', 'isYes'),
               ('Filter', 'Child', 'isNo')])
    model.responses['Filter'] = 'yes'
    assert run(G)['success']
    assert model.calls['Child'] == 1


def test_dynamic_reference_waits_for_selector_then_selected_producer(model):
    G = graph({'Start': {}, 'mod_var': {}, 'Selected': {},
               'Dynamic': {'prompt': 'Dynamic|[[mod_var]]'}, 'Tail': {}},
              [('Start', 'mod_var'), ('Start', 'Selected'),
               ('mod_var', 'Dynamic'), ('Dynamic', 'Tail')])
    model.responses.update(mod_var='Selected', Selected='chosen')
    model.delays.update(Selected=.06, Dynamic=.03)
    assert run(G)['success']
    assert model.starts['Dynamic'] >= model.finishes['mod_var']
    assert model.starts['Dynamic'] >= model.finishes['Selected']
    assert model.prompts['Dynamic'] == 'Dynamic|chosen'
    assert model.starts['Tail'] >= model.finishes['Dynamic']


def test_dynamic_cleaner_creates_unknown_variable_for_descendant(model):
    def emit(response, variables):
        variables['runtime_key'] = response + '-created'
        return response
    G = graph({'Start': {}, 'mod_var': {},
               'Dynamic': {'prompt': 'Dynamic|[[mod_var]]', 'fx': 'emit'},
               'Tail': {'prompt': 'Tail|[runtime_key]'}},
              [('Start', 'mod_var'), ('mod_var', 'Dynamic'), ('Dynamic', 'Tail')])
    model.responses['mod_var'] = 'seed_key'
    assert run(G, {'seed_key': 'seed'}, {'emit': emit})['success']
    assert model.prompts['Tail'] == 'Tail|dynamic-created'


def test_dynamic_node_can_extend_control_graph(model):
    G = graph({'Start': {}, 'mod_var': {},
               'Dynamic': {'prompt': 'Dynamic|[[mod_var]]', 'fx': 'extend'}},
              [('Start', 'mod_var'), ('mod_var', 'Dynamic')])
    def extend(response, variables):
        G.add_node('Created', prompt='Created|[new_key]', persona='tester',
                   tokens=100, model='test', fx='pass')
        G.add_edge('Dynamic', 'Created', key='null', fx='null', prompt='')
        variables['new_key'] = 'new-value'
        return response
    model.responses['mod_var'] = 'seed_key'
    assert run(G, {'seed_key': 'seed'}, {'extend': extend})['success']
    assert model.calls['Created'] == 1
    assert model.prompts['Created'] == 'Created|new-value'


def test_missing_dynamic_target_fails_without_running_descendants(model):
    G = graph({'Start': {}, 'mod_var': {},
               'Dynamic': {'prompt': 'Dynamic|[[mod_var]]'}, 'Tail': {}, 'Other': {}},
              [('Start', 'mod_var'), ('mod_var', 'Dynamic'),
               ('Dynamic', 'Tail'), ('Start', 'Other')])
    model.responses['mod_var'] = 'absent'
    result = run(G, tolerant=True)
    assert not result['success']
    assert not model.calls['Dynamic'] and not model.calls['Tail']
    assert model.calls['Other'] == 1


def test_pruned_data_producer_cannot_be_replaced_by_stale_initial_value(model):
    G = graph({'Start': {}, 'Reject': {}, 'Producer': {},
               'Consumer': {'prompt': 'Consumer|[Producer]'}},
              [('Start', 'Reject'), ('Reject', 'Producer', 'isYes'), ('Start', 'Consumer')])
    model.responses['Reject'] = 'no'
    result = run(G, {'Producer': 'stale'}, tolerant=True)
    assert not result['success']
    assert not model.calls['Producer'] and not model.calls['Consumer']


def test_merge_json_is_an_unknown_output_barrier_and_overwrites(model):
    G = graph({'Start': {}, 'Extract': {'fx': 'mergeJson'},
               'Tail': {'prompt': 'Tail|[unknown_field]'}},
              [('Start', 'Extract'), ('Extract', 'Tail')])
    model.responses['Extract'] = '```json\n{"unknown_field": "new", "count": 4}\n```'
    model.delays['Extract'] = .03
    result = run(G, {'unknown_field': 'old'})
    assert result['success'] and result['count'] == 4
    assert model.prompts['Tail'] == 'Tail|new'
    assert result['Extract'] == {'unknown_field': 'new', 'count': 4}


def test_custom_cleaner_hidden_reads_and_writes_retain_ancestor_order(model):
    def hidden(response, variables):
        variables['computed'] = variables['Earlier'] + '-computed'
        return response
    G = graph({'Start': {}, 'Earlier': {}, 'Hidden': {'fx': 'hidden'},
               'Tail': {'prompt': 'Tail|[computed]'}},
              [('Start', 'Earlier'), ('Earlier', 'Hidden'), ('Hidden', 'Tail')])
    model.delays['Earlier'] = .03
    assert run(G, functions={'hidden': hidden})['success']
    assert model.prompts['Tail'] == 'Tail|earlier-computed'


def test_node_error_blocks_dependents_but_tolerates_independent_work(model):
    G = graph({'Start': {}, 'Bad': {}, 'Good': {},
               'Dependent': {'prompt': 'Dependent|[Bad]'}},
              [('Start', 'Bad'), ('Start', 'Good'), ('Bad', 'Dependent')])
    model.responses['Bad'] = RuntimeError('inference failed')
    result = run(G, tolerant=True)
    assert not result['success'] and result['errors']
    assert model.calls['Good'] == 1 and not model.calls['Dependent']


def test_strict_failure_drains_running_nodes_without_new_dispatches(model):
    G = graph({'Start': {}, 'Bad': {}, 'Running': {},
               'Later': {'prompt': 'Later|[Running]'}},
              [('Start', 'Bad'), ('Start', 'Running'), ('Running', 'Later')])
    model.responses['Bad'] = RuntimeError('failed')
    model.delays.update(Bad=.01, Running=.03)
    result = run(G, workers=2)
    assert not result['success'] and result['Running'] == 'running'
    assert not model.calls['Later']


def test_edge_failure_blocks_its_branch_and_preserves_other_edges(model):
    def broken(response, variables):
        raise ValueError('bad filter')
    G = graph({'Start': {}, 'Filter': {}, 'Blocked': {}, 'Allowed': {}},
              [('Start', 'Filter'), ('Filter', 'Blocked', 'broken'), ('Filter', 'Allowed')])
    result = run(G, functions={'broken': broken}, tolerant=True)
    assert not result['success'] and result['errors'][0]['type'] == 'edge'
    assert not model.calls['Blocked'] and model.calls['Allowed'] == 1


def test_dependency_cycle_is_reported_instead_of_running_bad_prompts(model):
    G = graph({'Start': {}, 'A': {'prompt': 'A|[B]'}, 'B': {'prompt': 'B|[A]'}},
              [('Start', 'A'), ('A', 'B')])
    result = run(G)
    assert not result['success'] and not model.calls['A'] and not model.calls['B']
    assert any('cycle' in next(value for key, value in error.items() if key != 'type')
               for error in result['errors'])


def test_overlay_does_not_change_control_edges_and_graph_can_be_reused(model):
    G = graph({'Start': {}, 'Filter': {}, 'Child': {}},
              [('Start', 'Filter'), ('Filter', 'Child', 'isYes')])
    edges = list(G.edges(keys=True, data=True))
    model.responses['Filter'] = 'no'
    assert run(G)['success'] and not model.calls['Child']
    model.responses['Filter'] = 'yes'
    assert run(G)['success'] and model.calls['Child'] == 1
    assert list(G.edges(keys=True, data=True)) == edges
    assert 'barrier' in G.graph['dependency_graph']['Filter']['Child']['kinds']


def test_concurrent_node_updates_do_not_overwrite_other_commits(model):
    def a(response, variables):
        variables.update(a_field='A')
        return response
    def b(response, variables):
        variables.update(b_field='B')
        return response
    G = graph({'Start': {}, 'A': {'fx': 'a'}, 'B': {'fx': 'b'}},
              [('Start', 'A'), ('Start', 'B')])
    result = run(G, functions={'a': a, 'b': b})
    assert result['success'] and result['a_field'] == 'A' and result['b_field'] == 'B'


def test_timeout_worker_cannot_commit_late_results(model, monkeypatch):
    originalWait = asyncio.wait_for
    async def shortWait(awaitable, timeout):
        return await originalWait(awaitable, timeout=.01)
    monkeypatch.setattr(core.asyncio, 'wait_for', shortWait)
    def late(response, variables):
        variables['late_key'] = 'must not escape'
        return response
    G = graph({'Start': {}, 'Slow': {'fx': 'late'}, 'Tail': {}},
              [('Start', 'Slow'), ('Slow', 'Tail')])
    model.delays['Slow'] = .04
    result = run(G, tolerant=True)
    assert not result['success'] and not model.calls['Tail']
    assert 'late_key' not in result and 'Slow' not in result


@pytest.mark.parametrize('workers', [0, -1, 1.5])
def test_invalid_worker_count_rejected(workers):
    with pytest.raises(ValueError):
        run(graph({'Start': {}}, []), workers=workers)


@pytest.mark.parametrize('values', [
    {'mod_var': 'selected', 'selected': 'resolved'},
    {'selected': 'resolved', 'mod_var': 'selected'},
])
def test_nested_template_independent_of_dictionary_order(values):
    assert core.insertChatVars('[[mod_var]]', values) == 'resolved'
    assert core.insertChatVars('[prefix[mod_var]]', dict(values, prefixselected='prefixed')) == 'prefixed'


def test_inserted_article_brackets_are_not_interpreted_as_new_templates():
    assert core.insertChatVars('[article]', {'article': 'Literal [x]', 'x': 'replaced'}) == 'Literal [x]'
    assert core.insertChatVars('[yes] / [unknown]', {}) == '[yes] / [unknown]'
    assert core.insertChatVars(None, {}) is None


@pytest.mark.parametrize('response, expected', [
    ('{"x": [1, {"quoted": "[braces] {inside}"}]}', {'x': [1, {'quoted': '[braces] {inside}'}]}),
    ('Prose [note] before {"x": 1} after', {'x': 1}),
    ('```json\n{"x": null, "bool": true}\n```', {'x': None, 'bool': True}),
    ('<think>{"wrong": 1}</think>\n{"right": 2}', {'right': 2}),
    ("{'x': True, 'values': (1, 2)}", {'x': True, 'values': (1, 2)}),
    ('[1, 2, {"x": 3}]', [1, 2, {'x': 3}]),
    ('(1, 2)', (1, 2)),
    ('```python\n(1, 2)\n```', (1, 2)),
    ('{}', {}),
    ('[]', []),
])
def test_json_cleaning_preserves_complete_values(response, expected):
    assert core.insertJson(response) == expected


@pytest.mark.parametrize('response', [
    '', 'not json', '{"outer": {"valid": 1}',
    '{"broken": WHAT, "nested": {"valid": 1}}',
    '```json\n{"broken": WHAT, "nested": {"valid": 1}}\n```',
    '__import__("os").system("echo unsafe")', 'true', '42',
])
def test_json_rejects_invalid_or_partial_containers(response):
    with pytest.raises(ValueError):
        core.insertJson(response)


def test_decoded_containers_return_unchanged_and_merge_overwrites():
    obj = {'existing': 2, 'new': [1, 2]}
    assert core.insertJson(obj) is obj
    values = {'existing': 1, 'keep': 3}
    assert core.mergeJson(obj, values) is obj
    assert values == {'existing': 2, 'new': [1, 2], 'keep': 3}
    with pytest.raises(ValueError):
        core.mergeJson('[1, 2]', values)


@pytest.mark.parametrize('wrapper', ['{}', '```json\n{}\n```', 'Prose [note] before {} after'])
def test_json_cleaner_preserves_reasoning_tags_inside_data(wrapper):
    obj = {'value': '<think>literal content</think>', 'other': '<analysis>preserve me</analysis>'}
    assert core.insertJson(wrapper.format(json.dumps(obj))) == obj


def test_insert_json_stores_under_node_key_without_merging(model):
    G = graph({'Start': {}, 'Structured': {'fx': 'insertJson'}}, [('Start', 'Structured')])
    model.responses['Structured'] = '[{"field": "value"}]'
    result = run(G)
    assert result['success'] and result['Structured'] == [{'field': 'value'}]
    assert 'field' not in result


def test_sync_entry_point_keeps_json_cleaners(model):
    G = graph({'Start': {}, 'Extract': {'fx': 'mergeJson'},
               'Tail': {'prompt': 'Tail|[field]'}}, [('Start', 'Extract'), ('Extract', 'Tail')])
    model.responses['Extract'] = '{"field": "value"}'
    result = core.walkChatNet(G, verbosity=0)
    assert result['success'] and model.prompts['Tail'] == 'Tail|value'


def test_sheet_build_keeps_input_unchanged_and_builtins_available():
    frame = pd.DataFrame([
        dict(type='node', key='Start', prompt='recall: {"x":1}', persona='tester',
             fx='mergeJson', tokens=100, extra_params='{"reasoning_effort":"low"}'),
        dict(type='node', key='Child', prompt='recall: [x]', persona='tester',
             fx='pass', tokens=100, extra_params=None),
        dict(type='edge', key='Start-Child', prompt='', persona='', fx='null', tokens=0),
    ])
    original = frame.copy(deep=True)
    G = core.buildChatNet(frame)
    result = run(G)
    pd.testing.assert_frame_equal(frame, original)
    assert result['success'] and result['Child'] == '1'
    assert G.nodes['Start']['extra_params'] == {'reasoning_effort': 'low'}


def test_timeout_cli_and_explicit_argument_precedence(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['runner.py', '--unrelated', 'yes', '--prompt-timeout', '1800'])
    assert core.getPromptTimeout() == 1800
    assert core.getPromptTimeout(75) == 75
    monkeypatch.setattr(sys, 'argv', ['runner.py', '--promptTimeout=900'])
    assert core.getPromptTimeout() == 900
    monkeypatch.setattr(sys, 'argv', ['runner.py'])
    assert core.getPromptTimeout() == 1200


@pytest.mark.parametrize('timeout', [0, -1, 'invalid', float('nan'), float('inf')])
def test_invalid_timeout_rejected(timeout):
    with pytest.raises(ValueError):
        core.getPromptTimeout(timeout)


def test_request_timeout_and_extra_body_are_forwarded_without_route_changes(monkeypatch):
    captured = {}
    monkeypatch.setattr(core, 'getModelRoute', lambda model: ('openai/local', 'http://localhost:1234/v1', 'dummy'))
    def completion(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=' answer '))])
    monkeypatch.setattr(core, 'completion', completion)
    params = {'reasoning_effort': 'low', 'files': [{'type': 'collection', 'id': 'test'}]}
    assert core.getChatContent([], 20, 'local', timeout=1800, extra_params=params) == 'answer'
    assert captured['timeout'] == 1800
    assert captured['reasoning_effort'] == 'low'
    assert captured['allowed_openai_params'] == ['reasoning_effort']
    assert captured['extra_body'] == {'files': params['files']}
    assert params == {'reasoning_effort': 'low', 'files': [{'type': 'collection', 'id': 'test'}]}
    assert captured['model'] == 'openai/local' and captured['api_base'] == 'http://localhost:1234/v1'


def test_ask_timeout_does_not_invalidate_legacy_cache_identity(monkeypatch):
    calls = []
    def query(key, fn, args, kwargs, **rest):
        calls.append((key, kwargs))
        return 'answer'
    monkeypatch.setattr(core, 'queryToCache', query)
    core.askChatQuestion('question', 'persona', timeout=1200)
    core.askChatQuestion('question', 'persona', timeout=1800)
    assert calls[0][0] == calls[1][0]
    assert 'timeout=600' in calls[0][0]
    assert calls[0][1]['timeout'] == 1200 and calls[1][1]['timeout'] == 1800


def test_async_entry_point_forwards_explicit_timeout(model, monkeypatch):
    timeouts = []
    def ask(prompt, persona, **kwargs):
        timeouts.append(kwargs['timeout'])
        return model(prompt, persona, **kwargs)
    monkeypatch.setattr(core, 'askChatQuestion', ask)
    G = graph({'Start': {}, 'A': {}}, [('Start', 'A')])
    assert core.walkChatNet(G, runAsync=True, verbosity=0, timeout=1600)['success']
    assert timeouts == [1600, 1600]


def test_custom_nested_mutations_are_isolated_and_committed(model):
    original = {'items': [], 'nested': {'count': 0}}
    def mutate(response, variables):
        variables['items'].append('added')
        variables['nested']['count'] += 1
        return response
    G = graph({'Start': {}, 'Custom': {'fx': 'mutate'}}, [('Start', 'Custom')])
    result = run(G, original, {'mutate': mutate})
    assert result['success'] and result['items'] == ['added']
    assert result['nested']['count'] == 1
    assert original == {'items': [], 'nested': {'count': 0}}


def test_hidden_in_place_updates_from_custom_siblings_are_not_lost(model):
    def append(response, variables):
        variables['items'].append(response)
        return response
    G = graph({'Start': {}, 'A': {'fx': 'append'}, 'B': {'fx': 'append'}},
              [('Start', 'A'), ('Start', 'B')])
    model.delays.update(A=.02, B=.02)
    result = run(G, {'items': []}, {'append': append})
    assert result['success'] and sorted(result['items']) == ['a', 'b']


def test_declared_pure_custom_cleaners_keep_parallelism(model):
    @core.parallelFx
    def clean(response, variables):
        return response.upper()
    G = graph({'Start': {}, 'A': {'fx': 'clean'}, 'B': {'fx': 'clean'},
               'Join': {'prompt': 'Join|[A] [B]'}},
              [('Start', 'A'), ('Start', 'B'), ('A', 'Join'), ('B', 'Join')])
    model.delays.update(A=.03, B=.03)
    result = run(G, functions={'clean': clean}, workers=2)
    assert result['success'] and model.maxActive == 2
    assert model.prompts['Join'] == 'Join|A B'


def test_pure_custom_filter_is_still_a_conditional_barrier(model):
    @core.parallelFx
    def reject(response, variables):
        return False
    G = graph({'Start': {}, 'Filter': {}, 'Child': {}, 'Tail': {}},
              [('Start', 'Filter'), ('Filter', 'Child', 'reject'), ('Child', 'Tail')])
    model.delays['Filter'] = .03
    assert run(G, functions={'reject': reject})['success']
    assert not model.calls['Child'] and not model.calls['Tail']


def test_custom_callback_can_receive_noncopyable_external_handle(model):
    lock = threading.Lock()
    def read(response, variables):
        assert variables['handle'] is lock
        return response
    G = graph({'Start': {}, 'Custom': {'fx': 'read'}}, [('Start', 'Custom')])
    assert run(G, {'handle': lock}, {'read': read})['success']


def test_snapshot_failure_is_structured_and_independent_branch_continues(model):
    def custom(response, variables):
        return response
    G = graph({'Start': {}, 'Custom': {'fx': 'custom'}, 'Tail': {}, 'Other': {}},
              [('Start', 'Custom'), ('Custom', 'Tail'), ('Start', 'Other')])
    result = run(G, {'nested': {'uncopyable': threading.Lock()}}, {'custom': custom}, tolerant=True)
    assert not result['success'] and model.calls['Other'] == 1
    assert not model.calls['Custom'] and not model.calls['Tail']
    assert any('snapshot failed' in error.get('Custom', '') for error in result['errors'])


def test_timeout_cannot_leak_nested_mutations(model, monkeypatch):
    originalWait = asyncio.wait_for
    async def shortWait(awaitable, timeout):
        return await originalWait(awaitable, timeout=.01)
    monkeypatch.setattr(core.asyncio, 'wait_for', shortWait)
    def late(response, variables):
        variables['items'].append('late')
        return response
    G = graph({'Start': {}, 'Slow': {'fx': 'late'}}, [('Start', 'Slow')])
    model.delays['Slow'] = .04
    original = {'items': []}
    result = run(G, original, {'late': late}, tolerant=True)
    assert not result['success'] and result['items'] == [] and original['items'] == []


def test_custom_edge_writes_gate_all_outgoing_branches(model):
    def writeAndReject(response, variables):
        variables['edge_value'] = 'written'
        return False
    G = graph({'Start': {}, 'Writer': {}, 'Rejected': {},
               'OtherBranch': {'prompt': 'OtherBranch|[edge_value]'}},
              [('Start', 'Writer'), ('Writer', 'Rejected', 'writeAndReject'),
               ('Writer', 'OtherBranch')])
    assert run(G, functions={'writeAndReject': writeAndReject})['success']
    assert model.prompts['OtherBranch'] == 'OtherBranch|written'
    assert not model.calls['Rejected']
