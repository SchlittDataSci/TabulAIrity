"""Scheduling gains must preserve results and the root inference budget."""

import asyncio
from collections import Counter
import json
import threading
import time

import networkx as nx
import pytest

from tabulairity import core as tb
from tabulairity.runtime import WalkContext, walk_context


def graph(nodes, edges=()):
    result = nx.MultiDiGraph()
    for name, data in nodes.items():
        result.add_node(name, prompt="recall: ready", persona="test", fx="pass",
                        model="test-model", tokens=37,
                        extra_params={"seed": 37, "temperature": 0.2})
        result.nodes[name].update(data)
    for source, target in edges:
        result.add_edge(source, target, fx="null", prompt="")
    return result


def nested_tree(depth, concurrency=None):
    nets = {}
    for level in range(depth + 1):
        start = {"prompt": f"gate-{level} [items_{level + 1}_item]"} if level < depth else {}
        start["extra_params"] = {"reasoning_effort": "none" if level % 2 else "low", "seed": 37}
        nodes = {"Start": start}
        edges = []
        if level:
            source = f"items_{level}"
            params = {"chatNet": f"level{level - 1}"}
            if concurrency is not None:
                params["concurrency"] = concurrency
            nodes[source] = {"prompt": 'recall: ["left", "right"]',
                             "fx": "expandIterable", "fx_params": params}
            nodes["result"] = {"prompt": f"recall: [{source}]"}
            edges = [("Start", source), (source, "result")]
        nets[f"level{level}"] = graph(nodes, edges)
    return nets[f"level{depth}"], nets


class Endpoint:
    def __init__(self):
        self.lock = threading.Lock()
        self.active = self.peak = 0
        self.calls = Counter()
        self.requests = Counter()

    def __call__(self, prompt, persona, **kwargs):
        with self.lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
            self.calls[prompt] += 1
            self.requests[(prompt, persona, json.dumps(kwargs, sort_keys=True))] += 1
        try:
            time.sleep(0.015)
            if prompt == "bad":
                raise ValueError("deterministic failure")
            return prompt
        finally:
            with self.lock:
                self.active -= 1


@pytest.mark.parametrize("depth", [1, 2, 4])
def test_automatic_nested_fanout_preserves_exact_results_and_request_set(monkeypatch, depth):
    reports = []
    for concurrency in (1, None):
        model = Endpoint()
        monkeypatch.setattr(tb, "askChatQuestion", model)
        root, nets = nested_tree(depth, concurrency)
        events = []
        result = tb.walkChatNet(root, runAsync=True, numWorkers=8,
                                chatNets=nets, observer=events.append, verbosity=0)
        assert result["success"], result["errors"]
        reports.append((result, model.requests, model.peak, events))
    assert reports[0][0] == reports[1][0]
    assert reports[0][1] == reports[1][1]
    assert reports[0][2] == 1
    assert 2 <= reports[1][2] <= 8
    settings = [e for e in reports[1][3] if e["event"] == "expansion_start"]
    assert settings and all(e["fanout"] <= 8 for e in settings)
    if depth == 4:
        assert reports[1][2] >= 4


@pytest.mark.parametrize("workers,concurrency,ceiling", [(2, None, 2), (8, 2, 2), (8, 1, 1)])
def test_root_and_explicit_limits_are_respected(monkeypatch, workers, concurrency, ceiling):
    model = Endpoint()
    monkeypatch.setattr(tb, "askChatQuestion", model)
    child = graph({"Start": {"prompt": "[batch_item]"}})
    root = graph({"Start": {}, "batch": {
        "prompt": "recall: " + json.dumps(list(range(16))), "fx": "expandIterable",
        "fx_params": {"chatNet": "child", "concurrency": concurrency}}}, [("Start", "batch")])
    result = tb.walkChatNet(root, runAsync=True, numWorkers=workers,
                            chatNets={"child": child}, verbosity=0)
    assert result["success"], result["errors"]
    assert model.peak == ceiling
    assert [row["batch_item"] for row in result["batch"]] == list(range(16))


def test_budget_reaches_deep_fanout_after_single_item_levels(monkeypatch):
    model = Endpoint()
    monkeypatch.setattr(tb, "askChatQuestion", model)
    nets = {"level0": graph({"Start": {"prompt": "[rows_item]"}})}
    for level in range(1, 13):
        items = list(range(12)) if level == 1 else ["one"]
        nets[f"level{level}"] = graph({"Start": {}, "rows": {
            "prompt": "recall: " + json.dumps(items), "fx": "expandIterable",
            "fx_params": {"chatNet": f"level{level - 1}", "output_keys": ["Start", "rows"]}}},
            [("Start", "rows")])
    events = []
    result = tb.walkChatNet(nets["level12"], runAsync=True, numWorkers=6,
                            chatNets=nets, observer=events.append, verbosity=0)
    assert result["success"], result["errors"]
    assert 3 <= model.peak <= 6
    assert max(len(e["path"]) for e in events) == 12


def test_sync_walk_and_direct_expansion_retain_serial_defaults(monkeypatch):
    model = Endpoint()
    monkeypatch.setattr(tb, "askChatQuestion", model)
    root, nets = nested_tree(2)
    result = tb.walkChatNet(root, numWorkers=8, runAsync=False, chatNets=nets, verbosity=0)
    assert result["success"], result["errors"]
    child = graph({"Start": {"prompt": "[batch_item]"}})
    rows = tb.expandIterable(range(4), chatNet=child, source="batch")
    assert len(rows) == 4 and model.peak == 1


def test_conditional_child_pruning_matches_serial(monkeypatch):
    results = []
    requests = []
    child = graph({"Start": {"prompt": "[batch_item]", "fx": "getYN"},
                   "accepted": {"prompt": "accepted [batch_item]"}})
    child.add_edge("Start", "accepted", fx="isYes", prompt="")
    for concurrency in (1, None):
        model = Endpoint()
        monkeypatch.setattr(tb, "askChatQuestion", model)
        root = graph({"Start": {}, "batch": {
            "prompt": 'recall: ["yes", "no", "yes", "no"]', "fx": "expandIterable",
            "fx_params": {"chatNet": "child", "concurrency": concurrency}}}, [("Start", "batch")])
        result = tb.walkChatNet(root, runAsync=True, numWorkers=4,
                                chatNets={"child": child}, verbosity=0)
        assert result["success"], result["errors"]
        results.append(result)
        requests.append(model.requests)
    assert results[0] == results[1] and requests[0] == requests[1]
    assert sum(count for request, count in requests[1].items() if request[0] == "accepted no") == 0


def test_nested_orchestration_does_not_occupy_independent_inference_positions(monkeypatch):
    async def run():
        ready = asyncio.Event()
        rendezvous = threading.Barrier(2)
        loop = asyncio.get_running_loop()

        @tb.parallelFx
        async def wait_for_independent(response, variables):
            await asyncio.wait_for(ready.wait(), 3)
            return response

        def infer(prompt, persona, **kwargs):
            rendezvous.wait(timeout=2)
            loop.call_soon_threadsafe(ready.set)
            return prompt

        monkeypatch.setattr(tb, "askChatQuestion", infer)
        child = graph({"Start": {"fx": "wait"}})
        root = graph({
            "Start": {},
            "batch": {"prompt": "recall: [1]", "fx": "expandIterable",
                      "fx_params": {"chatNet": "child", "concurrency": 1}},
            "a": {"prompt": "inference a"},
            "b": {"prompt": "inference b"},
        }, [("Start", "batch"), ("Start", "a"), ("Start", "b")])
        result = await asyncio.wait_for(tb.walkChatNetAsync(
            root, {"wait": wait_for_independent}, {}, 0, numWorkers=2,
            chatNets={"child": child}), 4)
        assert result["success"], result["errors"]

    asyncio.run(run())


@pytest.mark.parametrize("policy", ["drop", "keep"])
def test_auto_ordered_results_and_failure_records_match_serial(monkeypatch, policy):
    results = []
    for concurrency in (1, None):
        monkeypatch.setattr(tb, "askChatQuestion", Endpoint())
        child = graph({"Start": {"prompt": "[batch_item]"}})
        root = graph({
            "Start": {},
            "batch": {"prompt": 'recall: ["ok", "bad", "last"]', "fx": "expandIterable",
                      "fx_params": {"chatNet": "child", "concurrency": concurrency, "on_error": policy}},
        }, [("Start", "batch")])
        results.append(tb.walkChatNet(root, runAsync=True, numWorkers=3,
                                     chatNets={"child": child}, verbosity=0))
    assert results[0] == results[1]
    assert len(results[1]["batch_expansion_errors"]) == 1


def test_unknown_grandchild_callback_keeps_auto_expansions_serial():
    state = []

    def stateful(response, variables):
        state.append(response)
        return len(state)

    leaf = graph({"Start": {"prompt": "recall: [inner_item]", "fx": "stateful"}})
    child = graph({"Start": {}, "inner": {
        "prompt": 'recall: ["x", "y"]', "fx": "expandIterable",
        "fx_params": {"chatNet": "leaf"}}}, [("Start", "inner")])
    root = graph({"Start": {}, "outer": {
        "prompt": "recall: [1,2,3]", "fx": "expandIterable",
        "fx_params": {"chatNet": "child"}}}, [("Start", "outer")])
    events = []
    result = tb.walkChatNet(root, fxStore={"stateful": stateful}, runAsync=True,
                            numWorkers=8, chatNets={"child": child, "leaf": leaf},
                            observer=events.append, verbosity=0)
    assert result["success"], result["errors"]
    assert state == ["x", "y"] * 3
    assert all(e["concurrency"] == 1 for e in events if e["event"] == "expansion_start")


def test_root_parent_inputs_remain_isolated_without_redundant_snapshot_copy():
    def mutate(response, variables):
        variables["shared"].append(variables["batch_item"])
        return list(variables["shared"])

    child = graph({"Start": {"fx": "mutate"}})
    root = graph({"Start": {}, "batch": {
        "prompt": "recall: [0,1,2,3]", "fx": "expandIterable",
        "fx_params": {"chatNet": "child", "concurrency": 4}}}, [("Start", "batch")])
    variables = {"shared": []}
    result = tb.walkChatNet(root, fxStore={"mutate": mutate}, varStore=variables,
                            runAsync=True, numWorkers=4, chatNets={"child": child}, verbosity=0)
    assert result["success"], result["errors"]
    assert variables["shared"] == result["shared"] == []
    assert [row["shared"] for row in result["batch"]] == [[0], [1], [2], [3]]


def test_strict_failure_retains_serial_default(monkeypatch):
    model = Endpoint()
    monkeypatch.setattr(tb, "askChatQuestion", model)
    root = graph({"Start": {}, "batch": {
        "prompt": 'recall: ["ok", "bad", "later"]', "fx": "expandIterable",
        "fx_params": {"chatNet": "child", "on_error": "raise"}}}, [("Start", "batch")])
    child = graph({"Start": {"prompt": "[batch_item]"}})
    result = tb.walkChatNet(root, runAsync=True, numWorkers=8,
                            chatNets={"child": child}, verbosity=0)
    assert not result["success"]
    assert model.calls == {"ok": 1, "bad": 1}


def test_auto_expansion_cancellation_drains_child_tasks():
    async def run():
        ready = asyncio.Event()
        active = 0

        @tb.parallelFx
        async def wait(response, variables):
            nonlocal active
            active += 1
            if active == 3:
                ready.set()
            try:
                await asyncio.Event().wait()
            finally:
                active -= 1

        child = graph({"Start": {"fx": "wait"}})
        slots = asyncio.Semaphore(3)
        token = walk_context.set(WalkContext(slots, {"child": child},
                                             {"wait": wait} | tb.baseFx, workers=3))
        task = asyncio.create_task(tb.expandIterableAsync(range(30), {}, chatNet="child", source="batch"))
        try:
            await asyncio.wait_for(ready.wait(), 2)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert active == 0 and slots._value == 3
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            walk_context.reset(token)

    asyncio.run(run())
