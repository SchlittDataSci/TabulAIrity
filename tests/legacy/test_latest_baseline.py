"""Regressions for features lost when the previous baseline was out of date."""
import ast
import asyncio
import hashlib
import json
import time
from pathlib import Path

import pandas as pd
import pytest
from test_refactor import graph, model, run
from tabulairity import core, visualization as viz






def test_false_and_absent_self_eval_do_not_invoke_evaluator(model, monkeypatch):
    monkeypatch.setattr(core, 'isUseful', lambda *args: pytest.fail('Unexpected self evaluation'))
    G = graph({'Start': {}, 'A': {'self_eval': False}}, [('Start', 'A')])
    assert run(G)['success']




def script():
    return pd.DataFrame([
        {'type': 'node', 'key': 'Start', 'prompt': 'Start|', 'persona': 'tester', 'fx': 'pass', 'tokens': 100, 'self_eval': None},
        {'type': 'node', 'key': 'Check', 'prompt': 'Check|', 'persona': 'tester', 'fx': 'pass', 'tokens': 100, 'self_eval': True},
        {'type': 'edge', 'key': 'Start-Check', 'prompt': '', 'fx': 'null'},
    ])


def test_sheet_self_eval_is_ignored_without_modifying_source():
    frame = script()
    original = frame.copy(deep=True)
    with pytest.warns(FutureWarning, match='self_eval is deprecated and ignored'):
        G = core.buildChatNet(frame)
    assert not G.nodes['Check']['self_eval']
    assert not G.nodes['Start']['self_eval']
    pd.testing.assert_frame_equal(frame, original)
    core.buildChatNetDependencies(G)
    assert not G.nodes['Check']['self_eval']  # Intentional disabled policy survives rebuilding.


def test_older_sheets_without_self_eval_keep_working():
    frame = script().drop(columns='self_eval')
    G = core.buildChatNet(frame)
    assert all(not data['self_eval'] for _, data in G.nodes(data=True))
    assert 'self_eval' not in frame.columns


@pytest.mark.parametrize('runAsync', [False, True])
def test_walk_viz_suppresses_duplicate_standalone_entries_then_restores(monkeypatch, runAsync):
    # Keep the real ask function; replace only the cached model request.
    depths = []
    events = []
    def query(*args, **kwargs):
        depths.append(core._viz_walk_active)
        return 'answer'
    monkeypatch.setattr(core, 'queryToCache', query)
    monkeypatch.setattr(core, '_viz_enabled', True)
    monkeypatch.setattr(core, '_viz_walk_active', 0)
    monkeypatch.setattr(viz, '_viz_enabled', True)
    monkeypatch.setattr(viz, 'viz_emit', lambda event, payload: events.append((event, payload)))
    core.askChatQuestion('before', 'tester')
    G = graph({'Start': {}, 'A': {}, 'B': {}}, [('Start', 'A'), ('Start', 'B')])
    G.graph['viz_id'] = 91
    assert core.walkChatNet(G, runAsync=runAsync, verbosity=0)['success']
    assert core._viz_walk_active == 0
    core.askChatQuestion('after', 'tester')
    assert depths[0] == depths[-1] == 0
    assert all(depth > 0 for depth in depths[1:-1])
    assert sum(event == 'standalone_prompt' for event, _ in events) == 2
    assert sum(event == 'standalone_response' for event, _ in events) == 2
    assert sum(event == 'prompt_response' for event, _ in events) == 3


def test_invalid_async_run_restores_existing_walk_depth(monkeypatch):
    monkeypatch.setattr(core, '_viz_walk_active', 2)
    G = graph({'Start': {}}, [])
    with pytest.raises(ValueError, match='numWorkers'):
        asyncio.run(core.walkChatNetAsync(G, {}, {}, 0, numWorkers=0))
    assert core._viz_walk_active == 2


@pytest.mark.parametrize('runAsync', [False, True])
def test_failed_walk_restores_existing_depth(model, monkeypatch, runAsync):
    monkeypatch.setattr(core, '_viz_walk_active', 2)
    model.responses['Start'] = RuntimeError('model failed')
    G = graph({'Start': {}}, [])
    result = core.walkChatNet(G, runAsync=runAsync, verbosity=0)
    assert not result['success'] and core._viz_walk_active == 2


def test_repeated_graph_builds_deduplicate_viz_and_changed_definition_does_not(monkeypatch):
    events = []
    monkeypatch.setattr(core, '_viz_enabled', True)
    monkeypatch.setattr(viz, '_viz_enabled', True)
    monkeypatch.setattr(viz, '_chatnet_hashes', {})
    monkeypatch.setattr(viz, '_next_chatnet_id', 500)
    monkeypatch.setattr(viz, '_generate_title_sync', lambda *args: 'Test')
    monkeypatch.setattr(viz, 'viz_emit', lambda event, payload: events.append((event, payload)))
    frame = script()
    G1, G2 = core.buildChatNet(frame), core.buildChatNet(frame)
    assert G1.graph['viz_id'] == G2.graph['viz_id'] == 500
    changed = frame.copy()
    changed.loc[1, 'prompt'] = 'changed prompt'
    G3 = core.buildChatNet(changed)
    assert G3.graph['viz_id'] == 501
    assert sum(event == 'graph_load' for event, _ in events) == 2






@pytest.mark.parametrize('runAsync', [False, True])
def test_self_eval_remains_disabled_for_prebuilt_graphs(model, monkeypatch, runAsync):
    def forbidden(*args):
        raise AssertionError('Deprecated evaluator must not run')
    monkeypatch.setattr(core, 'isUseful', forbidden)
    G = graph({'Start': {}, 'Check': {'self_eval': True}, 'Tail': {}},
              [('Start', 'Check'), ('Check', 'Tail')])
    result = core.walkChatNet(G, runAsync=runAsync, verbosity=0)
    assert result['success'] and result['Check'] == 'check'
    assert model.calls['Tail'] == 1
