from copy import deepcopy

import pytest

from tabulairity import core as tb
from tabulairity.workbench import (
    Workbench, graph_from_network, read_project, save_project, validate_project,
)


def network(nodes, edges=()):
    return {
        'nodes': [{'fx': 'pass', 'persona': '', 'tokens': 1, **node} for node in nodes],
        'edges': [{'source': a, 'target': b, 'fx': 'null', 'prompt': '[Start]'}
                  for a, b in edges],
    }


def examples():
    upstream = network([
        {'key': 'Start', 'prompt': 'recall: ready'},
        {'key': 'items', 'prompt': 'recall: upstream'},
        {'key': 'anchor', 'prompt': 'recall: handoff'},
    ], [('Start', 'items'), ('items', 'anchor')])
    downstream = network([
        {'key': 'Start', 'prompt': 'recall: ready'},
        {'key': 'items', 'prompt': 'recall: ["alpha","beta"]',
         'fx': 'expandIterable', 'fx_params': {'chatNet': 'leaf', 'output_keys': ['value']}},
    ], [('Start', 'items')])
    leaf = network([
        {'key': 'Start', 'prompt': 'recall: [items_item]'},
        {'key': 'value', 'prompt': 'recall: [Start]'},
    ], [('Start', 'value')])
    return upstream, downstream, leaf


@pytest.mark.parametrize('run_async', [False, True])
def test_welded_iteration_preserves_child_local_references(run_async):
    up, down, leaf = [graph_from_network(net) for net in examples()]
    down.graph['chatNets'] = {'leaf': leaf}
    original = deepcopy(down)
    combined = tb.nestChatNets(up, down, 'anchor')
    result = tb.walkChatNet(combined, runAsync=run_async, verbosity=0)
    assert result['success'], result['errors']
    assert [row['value'] for row in result['anchor_items']] == ['alpha', 'beta']
    child = combined.graph['chatNets']['leaf']
    assert child.nodes['value']['prompt'] == 'recall: [Start]'
    assert child.edges['Start', 'value', 0]['prompt'] == '[Start]'
    assert leaf.nodes['Start']['prompt'] == original.graph['chatNets']['leaf'].nodes['Start']['prompt']
    assert down.nodes['items']['fx_params']['chatNet'] == 'leaf'


def test_welded_grandchild_iteration_uses_its_immediate_source():
    up, down, _ = [graph_from_network(net) for net in examples()]
    child = graph_from_network(network([
        {'key': 'Start', 'prompt': 'recall: [items_item]'},
        {'key': 'items', 'prompt': 'recall: ["nested"]', 'fx': 'expandIterable',
         'fx_params': {'chatNet': 'grandchild', 'output_keys': ['value']}},
        {'key': 'value', 'prompt': 'recall: [items]'},
    ], [('Start', 'items'), ('items', 'value')]))
    grandchild = graph_from_network(network([
        {'key': 'Start', 'prompt': 'recall: [items_item]'},
        {'key': 'value', 'prompt': 'recall: [Start]'},
    ], [('Start', 'value')]))
    down.graph['chatNets'] = {'leaf': child, 'grandchild': grandchild}
    combined = tb.nestChatNets(up, down, 'anchor')
    result = tb.walkChatNet(combined, runAsync=True, verbosity=0)
    assert result['success'], result['errors']
    assert all("'value': 'nested'" in row['value'] for row in result['anchor_items'])


def test_workbench_join_persists_independent_children(tmp_path):
    app = Workbench(tmp_path)
    created = app.create('Joined iterations')
    doc = created['project']
    up, down, leaf = examples()
    doc['nets'].update(upstream=up, downstream=down, leaf=leaf)
    doc['entry'] = 'upstream'
    doc['output_node'] = 'items'
    save_project(app.project(created['id']), doc)
    original_children = deepcopy({name: doc['nets'][name] for name in ['downstream', 'leaf']})
    response = app.weld(created['id'], 'upstream', 'downstream', 'anchor')
    saved = read_project(app.project(created['id']))
    validate_project(saved, strict=True)
    for name, original in original_children.items():
        assert saved['nets'][name] == original
    graph = graph_from_network(saved['nets']['upstream'])
    result = tb.walkChatNet(graph, chatNets={name: graph_from_network(net)
                           for name, net in saved['nets'].items()}, runAsync=True, verbosity=0)
    assert result['success'], result['errors']
    assert [row['value'] for row in result['anchor_items']] == ['alpha', 'beta']
    alias = graph.nodes['anchor_items']['fx_params']['chatNet']
    assert alias != 'leaf'
    assert saved['nets'][alias]['pool'] == 'user'
    assert response['rename_map']['items'] == 'anchor_items'
