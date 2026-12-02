import pandas as pd
import asyncio
import json
import queue

from tabulairity import core as tb
from tabulairity import visualization as viz


def _net(*nodes, edges=(), name=None):
    rows = [dict(type="node", persona="", tokens=100, fx="pass") | n for n in nodes]
    rows += [dict(type="edge", key=f"{a}-{b}", source=a, target=b, fx=fx, prompt="")
             for a, b, fx in edges]
    graph = tb.buildChatNet(pd.DataFrame(rows))
    if name:
        graph.graph['name'] = name
    return graph


def _reset_viz(monkeypatch):
    events = []
    monkeypatch.setattr(tb, '_viz_enabled', True)
    monkeypatch.setattr(viz, '_viz_enabled', True)
    monkeypatch.setattr(viz, '_generate_title_sync', lambda graph, cid: graph.graph.get('name', f'CDEN {cid}'))
    monkeypatch.setattr(viz, 'viz_emit', lambda kind, payload: events.append((kind, payload)))
    viz._next_chatnet_id = 1
    viz._chatnet_titles.clear()
    viz._graph_id_map.clear()
    viz._chatnet_hashes.clear()
    viz._chatnet_graphs.clear()
    viz._chatnet_links.clear()
    return events


def test_live_nested_runs_share_child_graph_and_keep_item_trace(monkeypatch):
    events = _reset_viz(monkeypatch)
    child = _net({"key": "Start", "prompt": "recall: [items_item]"}, name="Child CDEN")
    parent = _net(
        {"key": "Start", "prompt": "recall: ready"},
        {"key": "items", "prompt": 'recall: ["one", "two"]', "fx": "expandIterable",
         "fx_params": {"chatNet": "child"}},
        edges=[("Start", "items", "null")], name="Parent CDEN")

    result = tb.walkChatNet(parent, chatNets={"child": child}, runAsync=True, verbosity=0)
    assert result['success']
    loads = [payload for kind, payload in events if kind == 'graph_load']
    links = [payload for kind, payload in events if kind == 'graph_link']
    child_id = child.graph['viz_id']
    assert sum(load['chatnet_id'] == child_id for load in loads) == 1
    assert len(links) == 1
    assert links[0]['child_chatnet_id'] == child_id
    traces = [payload['trace'] for kind, payload in events
              if kind == 'node_start' and payload['chatnet_id'] == child_id]
    assert traces == [['items[0]'], ['items[1]']]
    completions = [payload for kind, payload in events
                   if kind == 'chatnet_complete' and payload['chatnet_id'] == child_id]
    assert {tuple(p['trace']) for p in completions} == {('items[0]',), ('items[1]',)}


def test_live_merge_graph_load_preserves_source_segments(monkeypatch):
    events = _reset_viz(monkeypatch)
    upstream = _net({"key": "Start", "prompt": "recall: yes"},
                    {"key": "join", "prompt": "recall: merged"},
                    edges=[("Start", "join", "null")], name="Intake")
    downstream = _net({"key": "Start", "prompt": "recall: go"},
                     {"key": "finish", "prompt": "recall: done"},
                     edges=[("Start", "finish", "null")], name="Extraction")
    merged = tb.nestChatNets(upstream, downstream, 'join')
    cid = viz.viz_notify_graph_load(merged)
    payload = next(p for kind, p in events if kind == 'graph_load' and p['chatnet_id'] == cid)
    assert set(payload['merged_from']) == {upstream.graph['viz_id'], downstream.graph['viz_id']}
    assert set(payload['merged_from_fingerprints']) == {
        viz.viz_graph_fingerprint(upstream), viz.viz_graph_fingerprint(downstream)
    }
    assert set(payload['merged_from_shapes']) == {
        viz.viz_graph_shape_fingerprint(upstream), viz.viz_graph_shape_fingerprint(downstream)
    }
    node_segments = {node: seg['name'] for seg in payload['segments'] for node in seg['nodes']}
    assert node_segments['join'] == 'Intake'
    assert node_segments[merged.graph['nested_node_map']['finish']] == 'Extraction'
    assert len(payload['segments']) == 2


def test_replay_keeps_topology_and_aggregate_state_after_many_iterations(monkeypatch):
    monkeypatch.setattr(viz, '_viz_enabled', True)
    for name in ('_topology_events', '_node_activity'):
        monkeypatch.setattr(viz, name, {})
    monkeypatch.setattr(viz, '_active_graph_ids', set())
    monkeypatch.setattr(viz, '_event_log', [])
    monkeypatch.setattr(viz, '_sse_clients', [])
    viz.viz_emit('graph_load', {'chatnet_id': 1, 'nodes': [], 'edges': []})
    viz.viz_emit('graph_link', {'parent_chatnet_id': 1, 'parent_node_id': 'items', 'child_chatnet_id': 2})
    for index in range(250):
        viz.viz_notify_node_start(1, 'Start', run_id=str(index))
        viz.viz_notify_node_complete(1, 'Start', run_id=str(index))
    viz.viz_notify_node_start(1, 'Start', run_id='still-running')
    replay = [json.loads(message) for message in viz._replay_events()]
    assert len(viz._event_log) == viz._EVENT_LOG_MAX
    assert any(event['type'] == 'graph_load' for event in replay)
    assert any(event['type'] == 'graph_link' for event in replay)
    assert any(event['type'] == 'graph_active' for event in replay)
    snapshot = next(event['payload'] for event in replay if event['type'] == 'node_snapshot')
    assert snapshot['completed'] == 250 and snapshot['active'] == ['still-running']


def test_slow_client_is_told_to_reconnect_instead_of_silently_freezing(monkeypatch):
    monkeypatch.setattr(viz, '_viz_enabled', True)
    monkeypatch.setattr(viz, '_event_log', [])
    client = queue.Queue(maxsize=1)
    client.put('old event')
    monkeypatch.setattr(viz, '_sse_clients', [client])
    viz.viz_emit('heartbeat', {})
    assert not viz._sse_clients
    assert client.get_nowait() is None


def test_graph_titles_never_start_untracked_model_requests(monkeypatch):
    def unwanted_thread(*args, **kwargs):
        raise AssertionError('visualization title must not launch an inference thread')
    monkeypatch.setattr(viz.threading, 'Thread', unwanted_thread)
    graph = _net({'key': 'Start', 'prompt': 'recall: input'},
                 {'key': 'extract_country', 'prompt': 'Find the country'})
    assert viz._generate_title_sync(graph, 123) == 'Extract country'


def test_overlapping_walks_have_distinct_visual_execution_ids(monkeypatch):
    events = _reset_viz(monkeypatch)
    graph = _net({'key': 'Start', 'prompt': 'recall: input'})

    async def run():
        return await asyncio.gather(*(tb.walkChatNetAsync(graph.copy(), verbosity=0) for _ in range(2)))

    assert all(result['success'] for result in asyncio.run(run()))
    starts = [payload for kind, payload in events if kind == 'node_start']
    assert len(starts) == 2
    assert all(payload['run_id'] for payload in starts)
    assert len({payload['run_id'] for payload in starts}) == 2

