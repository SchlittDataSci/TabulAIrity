"""Reproducible scheduling benchmark; fixed-latency mock, not model quality QA.

Run from the source root: python tests/benchmark_nested_throughput.py --output result.json
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
import threading
import time

import networkx as nx

from tabulairity import core as tb


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def graphs(depth, width, concurrency):
    nets = {}
    for level in range(depth + 1):
        graph = nx.MultiDiGraph()
        prompt = "root gate" if level == depth else f"gate-{level} [items_{level + 1}_item]"
        graph.add_node("Start", prompt=prompt, persona="test", fx="pass", tokens=37,
                       model="test-model", extra_params={"reasoning_effort": "none" if level % 2 else "low"})
        if level:
            source = f"items_{level}"
            params = {"chatNet": f"level{level - 1}", "output_keys": (
                ["Start", f"items_{level - 1}"] if level > 1 else ["Start", "left", "right"])}
            if concurrency is not None:
                params["concurrency"] = concurrency
            graph.add_node(source, prompt="recall: " + json.dumps(list(range(width))),
                           persona="", fx="expandIterable", fx_params=params)
            graph.add_edge("Start", source, fx="null", prompt="")
        else:
            for name in ("left", "right"):
                graph.add_node(name, prompt=f"{name} [Start]", persona="test", fx="pass", tokens=37,
                               model="test-model", extra_params={"reasoning_effort": "none"})
                graph.add_edge("Start", name, fx="null", prompt="")
        nets[f"level{level}"] = graph
    return nets[f"level{depth}"], nets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--width", type=int, default=4)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--concurrency", type=int, default=None)
    parser.add_argument("--delay", type=float, default=0.015)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reports = []
    original = tb.askChatQuestion
    try:
        for _ in range(args.runs):
            lock = threading.Lock()
            active = peak = 0
            requests = Counter()

            def infer(prompt, persona, **kwargs):
                nonlocal active, peak
                with lock:
                    active += 1
                    peak = max(peak, active)
                    requests[json.dumps([prompt, persona, kwargs], sort_keys=True)] += 1
                try:
                    time.sleep(args.delay)
                    return prompt
                finally:
                    with lock:
                        active -= 1

            tb.askChatQuestion = infer
            root, nets = graphs(args.depth, args.width, args.concurrency)
            started = time.perf_counter()
            result = tb.walkChatNet(root, runAsync=True, numWorkers=args.workers,
                                    chatNets=nets, verbosity=0)
            elapsed = time.perf_counter() - started
            assert result["success"], result["errors"]
            reports.append({"elapsed_seconds": elapsed, "peak_model_calls": peak,
                            "calls": requests.total(), "result_sha256": digest(result),
                            "requests_sha256": digest(requests)})
    finally:
        tb.askChatQuestion = original
    output = {"environment": "deterministic fixed-latency mock inference; no real model",
              "depth": args.depth, "width": args.width, "workers": args.workers,
              "concurrency": args.concurrency, "delay_seconds": args.delay,
              "median_elapsed_seconds": statistics.median(r["elapsed_seconds"] for r in reports),
              "runs": reports}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output))


if __name__ == "__main__":
    main()
