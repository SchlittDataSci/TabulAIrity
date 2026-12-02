import asyncio
import csv
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import zipfile
from types import SimpleNamespace

import pandas as pd
import pytest
from tabulairity import core as tb
from tabulairity import selfimprovement as si
from tabulairity.workbench import (
    Workbench,
    default_project,
    validate_project,
    validate_network,
    graph_from_network,
    read_json,
    read_project,
    save_project,
    iter_input_records,
    resolve_input_files,
    recommend_roles,
    graph_statistics,
    load_fx,
    snapshot_project,
    _run_worker,
    read_jsonl,
    discover_backends,
)
from tabulairity.runtime import WalkContext, WalkControl, walk_context


def test_pools_and_glob_batch(tmp_path):
    app = Workbench(tmp_path)
    created = app.create("Catalog")
    root = app.project(created["id"])
    doc = created["project"]
    assert doc["nets"]["main"]["pool"] == "samples"
    assert doc["nets"]["workbench_prompt"]["pool"] == "internal"
    assert (root / "cdens/internal/workbench_prompt.json").exists()
    (root / "inputs/Daily_Report_02.csv").write_text("text\nsecond\n")
    (root / "inputs/Daily_Report_01.csv").write_text("text\nfirst\n")
    records = list(iter_input_records(root, "Daily_Report_*.csv"))
    assert [row[3]["text"] for row in records] == ["first", "second"]
    assert [row[3]["input_file"] for row in records] == [
        "inputs/Daily_Report_01.csv",
        "inputs/Daily_Report_02.csv",
    ]
    with pytest.raises(ValueError):
        resolve_input_files(root, "../outside/*.csv")
    with pytest.raises(ValueError):
        resolve_input_files(root, "missing*.csv")


def test_external_edit_export_and_no_embedded_credentials(tmp_path):
    app = Workbench(tmp_path)
    created = app.create("Editable")
    root = app.project(created["id"])
    path = root / "cdens/samples/book.json"
    network = read_json(path)
    network["nodes"][1]["prompt"] = "recall: changed"
    path.write_text(json.dumps(network))
    assert (
        app.describe(created["id"])["project"]["nets"]["book"]["nodes"][1]["prompt"]
        == "recall: changed"
    )
    doc = read_project(root)
    doc["routes"] = [
        {
            "model": "test",
            "route": "openai/test",
            "ip": "http://localhost:1234/v1",
            "key": "test-secret",
        }
    ]
    save_project(root, doc)
    with zipfile.ZipFile(app.export(created["id"])) as archive:
        assert (
            "run.py" in archive.namelist()
            and "cdens/samples/book.json" in archive.namelist()
        )
        assert "test-secret" not in archive.read("project.json").decode()
        assert "test-secret" not in archive.read("config/model_routes.csv").decode()
        assert archive.read("run.py").decode().count("project_cli") == 2


def test_fx_prototype_requires_explicit_execution(tmp_path):
    app = Workbench(tmp_path)
    created = app.create("Code")
    root = app.project(created["id"])
    code = 'def trim(response, chatVars):\n    return response.strip()\n\nCHAT_FX={"trim":trim}\n'
    app.upload(created["id"], "cleaner.py", "fx", code)
    with pytest.raises(ValueError):
        load_fx(root, False)
    assert load_fx(root, True)["trim"](" x ", {}) == "x"
    with pytest.raises(SyntaxError):
        si.validateFxSource("broken python here (")


def test_recursive_expansion_preflight():
    doc = default_project("Recursive")
    doc["nets"]["main"]["nodes"][1]["fx_params"]["chatNet"] = "main"
    with pytest.raises(ValueError, match="recursion"):
        validate_project(doc, True)


def test_role_selection_never_guesses_a_score():
    routes = [{"model": "small"}]
    assert recommend_roles(routes, [])["assistant"] == "small"
    assert "assistant" not in recommend_roles([{"model": "one"}, {"model": "two"}], [])
    assert (
        recommend_roles(
            routes,
            [
                {
                    "model": "small",
                    "score": 9,
                    "source": "https://example.org/benchmark",
                    "date": "2026-10-14",
                }
            ],
        )["assistant"]
        == "small"
    )
    assert recommend_roles([{"model": "gemma4:26b"}], [])["assistant"] == "gemma4:26b"


def test_synthetic_run_and_snapshot(tmp_path):
    app = Workbench(tmp_path)
    created = app.create("Runner")
    root = app.project(created["id"])
    run = root / "runs/test"
    run.mkdir(parents=True)
    snapshot_project(root, run)
    doc = read_project(root)
    doc["nets"]["main"]["nodes"][1]["prompt"] = "recall: []"
    save_project(root, doc)
    _run_worker(
        root,
        run,
        "run",
        {},
        threading.Event(),
        threading.Event(),
        threading.BoundedSemaphore(2),
    )
    status = read_json(run / "status.json")
    assert status["status"] == "completed", status
    assert (
        status["rows"] == 3
        and status["inputs_done"] == 2
        and status["inference_calls"] == 0
    )
    assert [r["title"] for r in read_jsonl(run / "table.jsonl")] == [
        "Coastal birds",
        "Historic maps",
        "Garden design",
    ]
    assert (run / "output.csv").exists()


class Backend(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        data = (
            {"models": [{"name": "gemma4:26b"}]}
            if self.path == "/api/tags"
            else {"data": [{"id": "mock-model"}]}
        )
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append(request)
        text = request["messages"][-1]["content"]
        if text.startswith("Does the revision"):
            answer = "no"
        elif text.startswith("Does this revised"):
            answer = "yes"
        elif text.startswith("Infer the likely"):
            answer = (
                "Classify a book description; uncertain genre should remain unknown."
            )
        elif text.startswith("Identify the expected"):
            answer = "A category grounded in the supplied text."
        elif text.startswith("Identify plausible"):
            answer = "Possible missing evidence or ambiguous category definition."
        elif text.startswith("Review these extraction"):
            answer = json.dumps({"flags": [], "failure_modes": [], "revisions": []})
        else:
            answer = json.dumps(
                {
                    "node": "category",
                    "prompt": "Classify this description: [text]. Return one category.",
                    "persona": "Use only supplied evidence.",
                    "rationale": "Make the required output explicit.",
                }
            )
        data = {
            "id": "test",
            "object": "chat.completion",
            "created": 1,
            "model": "mock-model",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": answer},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 20, "completion_tokens": 20, "total_tokens": 40},
        }
        payload = json.dumps(data).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


@pytest.fixture
def backend():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Backend)
    server.requests = []
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()
    thread.join()


def test_actual_litellm_transport_prompt_cden_and_call_statistics(backend, monkeypatch):
    base = f"http://127.0.0.1:{backend.server_port}/v1"
    monkeypatch.setattr(
        tb,
        "_modelRoutes",
        pd.DataFrame(
            [{"model": "gemma4:26b", "route": "openai/mock-model", "ip": base}]
        ).set_index("model"),
    )
    network = si.SCHEMA_EXAMPLE
    events = []
    result = si.draftArtifact(
        "prompt",
        "Make the classification task clearer",
        network,
        node="category",
        observer=events.append,
    )
    assert "[text]" in result["prompt"]
    calls = [e for e in events if e["event"] == "inference_start"]
    assert len(calls) == 7 and len(backend.requests) == 7
    assert {e["node"] for e in calls} == {
        "intent",
        "expected_output",
        "failure_modes",
        "draft_prompt",
        "alignment",
        "revised_prompt",
        "revised_alignment",
    }
    assert any(
        e["event"] == "node_complete" and e["node"] == "revised_prompt" for e in events
    )


def test_discovery_and_supervisor_use_the_same_routes(backend, monkeypatch):
    base = f"http://127.0.0.1:{backend.server_port}"
    discovery = discover_backends(
        [
            {"kind": "ollama", "url": base},
            {"kind": "lmstudio", "url": base},
            {"kind": "owui", "url": base},
        ]
    )
    assert len(discovery["routes"]) == 3
    monkeypatch.setattr(
        tb,
        "_modelRoutes",
        pd.DataFrame(
            [{"model": "gemma4:26b", "route": "openai/mock-model", "ip": base + "/v1"}]
        ).set_index("model"),
    )
    records = [
        {"row_id": "0:0", "input": {"text": "test"}, "output": {"category": "test"}}
    ]
    result = si.reviewExtractions(records, si.SCHEMA_EXAMPLE)
    assert result["flags"] == [] and result["reviewed_records"] == 1
    assert len(backend.requests) == 1


def test_hidden_fx_model_call_is_visible_and_limited(backend, monkeypatch):
    monkeypatch.setattr(
        tb,
        "_modelRoutes",
        pd.DataFrame(
            [
                {
                    "model": "gemma4:26b",
                    "route": "openai/mock-model",
                    "ip": f"http://127.0.0.1:{backend.server_port}/v1",
                }
            ]
        ).set_index("model"),
    )

    def infer(response, variables):
        return tb.askChatQuestion(
            "Infer the likely task", "Use evidence.", model="gemma4:26b"
        )

    graph = graph_from_network(
        {
            "nodes": [
                {
                    "key": "Start",
                    "fx": "infer",
                    "prompt": "recall:",
                    "tokens": 1,
                    "persona": "",
                }
            ],
            "edges": [],
        }
    )
    events = []

    async def run():
        return await asyncio.wait_for(
            tb.walkChatNetAsync(
                graph, {"infer": infer}, {}, 0, numWorkers=1, observer=events.append
            ),
            3,
        )

    result = asyncio.run(run())
    assert result["success"], result["errors"]
    assert len([e for e in events if e["event"] == "inference_start"]) == 1


def test_fx_alias_and_private_helpers_are_inspected_without_running():
    code = 'def helper(value):\n    return value.strip()\n\ndef implementation(response, chatVars):\n    return helper(response)\n\nCHAT_FX={"cleanText":implementation}\n'
    assert si.validateFxSource(code) == ["cleanText"]


def test_dataframe_and_flatten_failure_policy():
    from tabulairity import core as tb

    graph = graph_from_network(
        {
            "nodes": [
                {"key": "Start", "prompt": "recall: ready", "fx": "pass"},
                {
                    "key": "rows",
                    "prompt": 'recall: [{"title":"one"},{"title":"two"}]',
                    "fx": "insertJson",
                },
            ],
            "edges": [{"source": "Start", "target": "rows", "fx": "null"}],
        }
    )
    result = tb.expandIterable(
        ["a"], {}, chatNet=graph, source="batch", flatten="rows", as_dataframe=True
    )
    assert result["title"].tolist() == ["one", "two"]
    variables = {}
    assert (
        tb.expandIterable(
            ["a"], variables, chatNet=graph, source="batch", flatten="Start"
        )
        == []
    )
    assert "must contain" in str(variables["batch_expansion_errors"])
    kept = tb.expandIterable(
        ["a"], {}, chatNet=graph, source="batch", flatten="Start", on_error="keep"
    )
    assert not kept[0]["success"]


def test_many_hidden_fx_calls_and_ordinary_inference_share_slots(backend, monkeypatch):
    monkeypatch.setattr(
        tb,
        "_modelRoutes",
        pd.DataFrame(
            [
                {
                    "model": "gemma4:26b",
                    "route": "openai/mock-model",
                    "ip": f"http://127.0.0.1:{backend.server_port}/v1",
                }
            ]
        ).set_index("model"),
    )

    def infer(response, variables):
        return tb.askChatQuestion(
            "Infer the likely task " + response, "Use evidence.", model="gemma4:26b"
        )

    child = graph_from_network(
        {
            "nodes": [
                {
                    "key": "Start",
                    "fx": "infer",
                    "prompt": "recall: [items_item]",
                    "tokens": 1,
                    "persona": "",
                }
            ],
            "edges": [],
        }
    )
    graph = graph_from_network(
        {
            "nodes": [
                {
                    "key": "Start",
                    "fx": "pass",
                    "prompt": "recall: ready",
                    "persona": "",
                },
                {
                    "key": "items",
                    "fx": "expandIterable",
                    "prompt": "recall: " + json.dumps(list(range(40))),
                    "fx_params": {"chatNet": "child", "concurrency": 40},
                    "persona": "",
                },
                {
                    "key": "ordinary",
                    "fx": "pass",
                    "prompt": "Infer the likely task ordinary",
                    "persona": "Use evidence.",
                    "model": "gemma4:26b",
                },
            ],
            "edges": [
                {"source": "Start", "target": "items", "fx": "null"},
                {"source": "Start", "target": "ordinary", "fx": "null"},
            ],
        }
    )

    async def run():
        return await asyncio.wait_for(
            tb.walkChatNetAsync(
                graph, {"infer": infer}, {}, 0, numWorkers=2, chatNets={"child": child}
            ),
            8,
        )

    result = asyncio.run(run())
    assert result["success"], result["errors"]
    assert len(result["items"]) == 40 and len(backend.requests) == 41


def test_supervisor_flags_keep_user_evidence():
    from tabulairity.workbench import merge_review_flags

    original = {
        "0:0": {"row_id": "0:0", "reason": "human observation", "author": "user"}
    }
    proposed = [
        {"row_id": "0:0", "reason": "model observation"},
        {"row_id": "1:0", "reason": "another issue"},
    ]
    merged = merge_review_flags(original, proposed)
    assert merged["0:0"]["reason"] == "human observation"
    assert merged["0:0"]["supervisor_feedback"]["reason"] == "model observation"
    assert merged["1:0"]["author"] == "supervisor"


def test_review_revision_cannot_overwrite_a_newer_prompt(tmp_path):
    from tabulairity.workbench import atomic_json

    app = Workbench(tmp_path)
    created = app.create("Guard")
    root = app.project(created["id"])
    extraction = root / "runs/extraction"
    extraction.mkdir(parents=True)
    snapshot_project(root, extraction)
    doc = read_project(root)
    doc["nets"]["main"]["nodes"][1]["prompt"] = "recall: human edit"
    save_project(root, doc)
    review = root / "runs/review"
    review.mkdir()
    snapshot_project(root, review)
    atomic_json(
        review / "draft.json",
        {
            "run_id": "extraction",
            "target_network": "main",
            "revisions": [
                {
                    "kind": "prompt",
                    "node": "titles",
                    "prompt": "recall: old draft",
                    "persona": "",
                }
            ],
        },
    )
    with pytest.raises(ValueError, match="changed after"):
        app.apply_draft(created["id"], "review", index=0)


def test_unused_prototype_does_not_block_a_valid_run(tmp_path):
    app = Workbench(tmp_path)
    created = app.create("Draft isolation")
    root = app.project(created["id"])
    doc = read_project(root)
    doc["nets"]["unfinished"] = {
        "pool": "user",
        "nodes": [{"key": "isolated", "fx": "pass", "prompt": "recall: draft"}],
        "edges": [],
    }
    save_project(root, doc)
    validate_project(doc, strict=True)
    run = root / "runs/test"
    run.mkdir(parents=True)
    snapshot_project(root, run)
    _run_worker(
        root,
        run,
        "run",
        {},
        threading.Event(),
        threading.Event(),
        threading.BoundedSemaphore(2),
    )
    assert read_json(run / "status.json")["status"] == "completed"
