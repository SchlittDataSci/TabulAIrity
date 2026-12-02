"""Qualify CDEN drafting on a real configured model using five synthetic tasks.

This is opt-in: it makes actual model requests. No judge model or invented scores.
The report measures these explicit contracts, not general authoring competence.
"""
import argparse
import csv
import json
from pathlib import Path
import sys
import tempfile
import threading

from tabulairity.workbench import Workbench, _run_worker, read_json, read_jsonl, read_project, save_project, snapshot_project

TASKS = [
    ("copy", "Create a deterministic CDEN: Start recalls ready; a node named extract recalls [text] unchanged. No inference nodes. Use extract as output_node.",
     [{"text": "Coastal birds"}], lambda results: results[0]["extract"] == "Coastal birds"),
    ("branches", "Adapt article_triage: Start recalls [relevant] with getYN; isYes leads to included recalling [text]; isNo leads to excluded recalling Excluded. Keep these exact node keys and both branch predicates. No inference. Return all extracted values.",
     [{"relevant": "yes", "text": "Keep this"}, {"relevant": "no", "text": "Discard this"}],
     lambda results: results[0].get("included") == "Keep this" and "excluded" not in results[0] and results[1].get("excluded") == "Excluded" and "included" not in results[1]),
    ("json", "Create an extraction CDEN: Start recalls ready; a model node named title extracts the book title from [text] as a JSON object with the sole key title, and uses insertJson. Use the available assistant model. Use title as output_node.",
     [{"text": "Book title: Coastal birds."}], lambda results: results[0].get("title") == {"title": "Coastal birds"}),
    ("items", "Adapt the bundled main sample: a deterministic parent node named titles recalls the JSON list in [text] and uses expandIterable with existing project child book, output_keys [title]. Preserve the required titles_item contract and select titles as output_node. Do not create an inference node.",
     [{"text": '["Coastal birds",null,"Historic maps"]'}], lambda results: [r["title"] for r in results[0]["titles"]] == ["Coastal birds", "Historic maps"]),
    ("two_levels", "Adapt nested_groups. Keep a deterministic parent node groups using expandIterable on [text], existing child nested_group, output_keys [titles], flatten titles. Reuse nested_group and nested_title unchanged. Select groups as output_node. No model nodes.",
     [{"text": '[["Coastal birds",null],["Historic maps"]]'}], lambda results: [r["title"] for r in results[0]["groups"]] == ["Coastal birds", "Historic maps"]),
]


def run_worker(root, name, operation, args):
    path = root / "runs" / name
    snapshot_project(root, path)
    _run_worker(root, path, operation, args, threading.Event(), threading.Event(), threading.BoundedSemaphore(2))
    state = read_json(path / "status.json")
    if state["status"] != "completed":
        raise ValueError(state.get("error", state["status"]))
    return path, state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--routes", required=True, type=Path, help="Existing model_routes.csv; uses the ordinary Tabulairity transport")
    parser.add_argument("--model", default="gemma4:26b", help="Exact alias from the routing CSV")
    parser.add_argument("--output", type=Path, default=Path("drafter-check"))
    parser.add_argument("--draft-tokens", type=int, default=2048)
    args = parser.parse_args()
    routes = list(csv.DictReader(args.routes.open(encoding="utf-8-sig")))
    if args.model not in {r["model"] for r in routes}:
        parser.error("--model must name an alias in --routes")
    args.output.mkdir(parents=True, exist_ok=True)
    results = []
    for name, request, inputs, check in TASKS:
        app = Workbench(args.output / "projects")
        created = app.create("Check " + name)
        identifier, doc = created["id"], created["project"]
        root = app.project(identifier)
        doc["routes"] = routes
        doc["settings"].update(assistant=args.model, supervisor=args.model, draft_tokens=args.draft_tokens, auto_review=False)
        (root / "inputs/task.json").write_text(json.dumps(inputs), encoding="utf-8")
        doc["input"] = "inputs/task.json"
        save_project(root, doc)
        item = {"task": name, "request": request, "project": str(root.resolve())}
        try:
            _, draft_state = run_worker(root, "draft", "assistant", {"kind": "cden", "network": "main", "request": request})
            app.apply_draft(identifier, "draft")
            run, state = run_worker(root, "execute", "run", {})
            outputs = [row["result"] for row in read_jsonl(run / "results.jsonl")]
            item.update(passed=bool(all(r.get("success") for r in outputs) and check(outputs)),
                        drafting_calls=draft_state["inference_calls"], execution_calls=state["inference_calls"])
        except Exception as exc:
            item.update(passed=False, error=str(exc))
        results.append(item)
        print(name + ": " + ("PASS" if item["passed"] else "FAIL"), flush=True)
    report = {"model_alias": args.model, "method": "Actual routed drafting and execution; deterministic contract checks; no LLM judge.", "tasks": results}
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0 if all(r["passed"] for r in results) else 1


if __name__ == "__main__": raise SystemExit(main())
