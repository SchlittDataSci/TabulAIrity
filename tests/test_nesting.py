import asyncio
import threading
import time
from copy import deepcopy

import pandas as pd
import pytest
from tabulairity import core as tb
from tabulairity.runtime import WalkControl


def net(*nodes, edges=()):
    rows = [dict(type="node", persona="", tokens=100, fx="pass") | n for n in nodes]
    rows += [
        dict(type="edge", key=f"{a}-{b}", source=a, target=b, fx=fx, prompt="")
        for a, b, fx in edges
    ]
    return tb.buildChatNet(pd.DataFrame(rows))


def root(**params):
    return net(
        {"key": "Start", "prompt": "recall: ready"},
        {
            "key": "items",
            "prompt": 'recall: ["alpha",null,"bad","omega",""]',
            "fx": "expandIterable",
            "fx_params": {"chatNet": "child", **params},
        },
        edges=[("Start", "items", "null")],
    )


def test_repair_and_missing():
    assert tb.cleanIterable('```json\n["a", null, "", 0, false,]\n```') == [
        "a",
        0,
        False,
    ]
    assert tb.cleanIterable({"items": [1, None]}, items_key="items") == [1]
    assert tb.cleanIterable({"a": 1}) == [{"a": 1}]
    assert tb.cleanIterable(pd.Series([1, float("nan"), 2])) == [1, 2]
    assert tb.cleanIterable("[null]", dropna=False) == [None]
    with pytest.raises(ValueError):
        tb.cleanIterable("not an iterable")
    with pytest.raises(ValueError):
        tb.cleanIterable("[1,2]", max_items=1)


@pytest.mark.parametrize("run_async", [False, True])
@pytest.mark.parametrize("policy,expected", [("drop", 2), ("keep", 3)])
def test_failed_children(run_async, policy, expected):
    def check(response, variables):
        if variables["items_item"] == "bad":
            raise ValueError("invalid item")
        return response

    child = net({"key": "Start", "prompt": "recall: [items_item]", "fx": "check"})
    result = tb.walkChatNet(
        root(on_error=policy, concurrency=2),
        chatNets={"child": child},
        fxStore={"check": check},
        runAsync=run_async,
        verbosity=0,
    )
    assert result["success"], result["errors"]
    assert len(result["items"]) == expected
    assert result["items_expansion_errors"][0]["item"] == "bad"
    assert result["items"][0]["items_item"] == "alpha"
    if policy == "keep":
        assert result["items"][1]["success"] is False


def test_dataframe_required_and_no_stale_keys():
    child = net(
        {"key": "Start", "prompt": "recall: no"},
        {"key": "never", "prompt": "recall: value"},
        edges=[("Start", "never", "isYes")],
    )
    variables = {"never": "stale parent output", "keep": 10}
    result = tb.expandIterable(
        ["a", "b"],
        variables,
        chatNet=child,
        source="items",
        required=["never"],
        as_dataframe=True,
    )
    assert result.empty
    assert len(variables["items_expansion_errors"]) == 2
    assert variables["never"] == "stale parent output"


def test_nested_concurrency_does_not_deadlock(monkeypatch):
    lock = threading.Lock()
    active = peak = 0

    def infer(prompt, persona, **kw):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.025)
        with lock:
            active -= 1
        return prompt

    monkeypatch.setattr(tb, "askChatQuestion", infer)
    child = net(
        {"key": "Start", "prompt": "[items_item]", "persona": "echo"},
        {"key": "value", "prompt": "[Start]", "persona": "echo"},
        edges=[("Start", "value", "null")],
    )

    async def run():
        return await asyncio.wait_for(
            tb.walkChatNetAsync(
                root(concurrency=3), {}, {}, 0, numWorkers=1, chatNets={"child": child}
            ),
            timeout=3,
        )

    result = asyncio.run(run())
    assert result["success"], result["errors"]
    assert peak == 1
    assert [r["items_item"] for r in result["items"]] == ["alpha", "bad", "omega"]


def test_expansion_waits_for_all_ancestors():
    async def slow(response, variables):
        await asyncio.sleep(0.05)
        return "completed"

    graph = net(
        {"key": "Start", "prompt": "recall: root"},
        {"key": "upstream", "prompt": "recall: ignored", "fx": "slow"},
        {
            "key": "items",
            "prompt": "recall: [1]",
            "fx": "expandIterable",
            "fx_params": {"chatNet": "child"},
        },
        edges=[("Start", "upstream", "null"), ("upstream", "items", "null")],
    )
    child = net({"key": "Start", "prompt": "recall: [upstream]"})
    result = tb.walkChatNet(
        graph,
        fxStore={"slow": tb.parallelFx(slow)},
        chatNets={"child": child},
        runAsync=True,
        verbosity=0,
    )
    assert result["items"][0]["Start"] == "completed"


def test_expansion_does_not_gate_independent_downstream_branch(monkeypatch):
    child = net({"key": "Start", "prompt": "nested-[items_item]", "persona": "test", "fx": "pass"})
    graph = net(
        {"key": "Start", "prompt": "recall: ready"},
        {"key": "items", "prompt": 'recall: ["a", "b"]', "fx": "expandIterable",
         "fx_params": {"chatNet": "child", "concurrency": 2}},
        {"key": "independent", "prompt": "fast-independent", "persona": "test", "fx": "pass"},
        {"key": "dependent", "prompt": "uses [items]", "persona": "test", "fx": "pass"},
        edges=[("Start", "items", "null"), ("items", "independent", "null"),
               ("items", "dependent", "null")],
    )
    timeline = []
    lock = threading.Lock()

    def infer(prompt, persona, **kwargs):
        started = time.perf_counter()
        time.sleep(0.01 if prompt == "fast-independent" else 0.08)
        ended = time.perf_counter()
        with lock:
            timeline.append((prompt, started, ended))
        return "ok"

    monkeypatch.setattr(tb, "askChatQuestion", infer)
    result = tb.walkChatNet(
        graph, runAsync=True, numWorkers=4, chatNets={"child": child}, verbosity=0
    )
    assert result["success"], result["errors"]
    nested_ends = [end for prompt, _, end in timeline if prompt.startswith("nested-")]
    independent_end = next(end for prompt, _, end in timeline if prompt == "fast-independent")
    dependent_start = next(start for prompt, start, _ in timeline if prompt.startswith("uses "))
    assert independent_end < max(nested_ends)
    assert dependent_start >= max(nested_ends)


def test_empty_and_bad_configuration():
    child = net({"key": "Start", "prompt": "recall: ok"})
    assert tb.expandIterable([], chatNet=child, source="x") == []
    result = tb.walkChatNet(root(), runAsync=True, verbosity=0)
    assert not result["success"] and "Unknown nested" in str(result["errors"])


def test_nested_mutation_isolated():
    def mutate(response, variables):
        variables["shared"].append(variables["items_item"])
        return list(variables["shared"])

    variables = {"shared": []}
    child = net({"key": "Start", "prompt": "recall:", "fx": "mutate"})
    rows = tb.expandIterable(
        ["a", "b"],
        variables,
        chatNet=child,
        source="items",
        concurrency=2,
        fxStore={"mutate": mutate},
    )
    assert variables["shared"] == []
    assert [row["Start"] for row in rows] == [["a"], ["b"]]


def test_cancellation_is_never_dropped(monkeypatch):
    async def hang(response, variables):
        await asyncio.sleep(10)

    child = net({"key": "Start", "prompt": "recall:", "fx": "hang"})

    async def run():
        task = asyncio.create_task(
            tb.expandIterableAsync(
                [1], {}, chatNet=child, source="items", fxStore={"hang": hang}
            )
        )
        await asyncio.sleep(0.03)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())


def test_pause_and_resume():
    control = WalkControl()
    control.pause()
    events = []

    async def run():
        task = asyncio.create_task(
            tb.walkChatNetAsync(
                net({"key": "Start", "prompt": "recall: ok"}),
                {},
                {},
                0,
                control=control,
                observer=events.append,
            )
        )
        await asyncio.sleep(0.06)
        assert not events
        control.resume()
        result = await task
        assert result["success"]

    asyncio.run(run())


def test_weld_rewrites_and_preserves_inputs():
    up = net(
        {"key": "Start", "prompt": "recall: parent"},
        {"key": "category", "prompt": "recall: upstream"},
        edges=[("Start", "category", "null")],
    )
    down = net(
        {"key": "Start", "prompt": "recall: downstream"},
        {
            "key": "category",
            "prompt": "recall: [Start] / [Start_raw] / [Start-category]",
            "persona": "[Start]",
        },
        edges=[("Start", "category", "null")],
    )
    original = deepcopy(down.nodes["category"])
    welded = tb.nestChatNets(up, down, "category")
    renamed = welded.graph["nested_node_map"]
    assert renamed["Start"] == "category_Start"
    assert renamed["category"] == "category_category"
    assert welded.has_edge("category", "category_Start")
    assert down.nodes["category"] == original
    assert welded.nodes["category_category"]["persona"] == "[category_Start]"
    r = tb.walkChatNet(welded, runAsync=True, verbosity=0)
    assert r["success"], r["errors"]
    assert r["category_category"] == "downstream / downstream / True"
    with pytest.raises(ValueError):
        tb.nestChatNets(up, down, "absent")
    with pytest.raises(ValueError):
        tb.nestChatNets(up, down, "category", startKey="Start")


def test_weld_is_barrier_even_without_variable_refs():
    calls = []

    async def track(response, variables):
        if response == "up":
            await asyncio.sleep(0.05)
        calls.append(response)
        return response

    up = net(
        {"key": "Start", "prompt": "recall: root"},
        {"key": "slow", "prompt": "recall: up", "fx": "track"},
        edges=[("Start", "slow", "null")],
    )
    down = net(
        {"key": "Start", "prompt": "recall: child", "fx": "track"},
        {"key": "end", "prompt": "recall: end", "fx": "track"},
        edges=[("Start", "end", "null")],
    )
    r = tb.walkChatNet(
        tb.nestChatNets(up, down, "slow"),
        fxStore={"track": tb.parallelFx(track)},
        runAsync=True,
        verbosity=0,
    )
    assert r["success"], r["errors"]
    assert calls == ["up", "child", "end"]


def test_dataframe_placeholder_contains_every_row():
    import json

    frame = pd.DataFrame({"value": list(range(100))})
    assert len(json.loads(tb.insertChatVars("[table]", {"table": frame}))) == 100


def test_visualization_and_observer_errors_do_not_fail_walk(monkeypatch):
    from tabulairity import visualization

    def broken(*args, **kwargs):
        raise RuntimeError("test observer failure")

    graph = net({"key": "Start", "prompt": "recall: ok"})
    graph.graph["viz_id"] = 1
    monkeypatch.setattr(tb, "_viz_enabled", True)
    monkeypatch.setattr(visualization, "viz_notify_node_start", broken)
    monkeypatch.setattr(visualization, "viz_notify_node_complete", broken)
    result = tb.walkChatNet(graph, observer=broken, verbosity=0)
    assert result["success"] and result["Start"] == "ok"
