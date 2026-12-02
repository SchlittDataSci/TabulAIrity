"""Knowledge-context regressions and actual routed HTTP drafting/execution.

The fixture checks what was sent, then adapts that context. It is not an LLM
quality benchmark and makes no claim about Gemma's semantic performance.
"""
import copy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading

import pytest

from tabulairity import core as tb
from tabulairity import workbench_drafting as drafting
from tabulairity.workbench import (
    Workbench, _run_worker, atomic_json, read_json, read_jsonl, read_project,
    save_project, snapshot_project,
)


@pytest.fixture
def project(tmp_path):
    app = Workbench(tmp_path / "projects")
    created = app.create("Grounded CDENs")
    return app, created["id"], created["project"], app.project(created["id"])


def context_json(prompt):
    return json.loads(prompt.split("CDEN CONTEXT (JSON):\n", 1)[1].split("\nYour last draft failed", 1)[0].strip())


def test_uses_actual_bundled_definitions_and_teaches_execution(project):
    _, _, doc, root = project
    prepared = drafting.prepare_context(doc, "main", "Extract and classify articles", root)
    prompt = prepared["prompt"]
    assert drafting.authoring_guide() in prompt
    samples = json.loads((drafting.BUNDLED / "samples.json").read_text())
    assert prepared["context"]["examples"][0]["networks"] == {
        name: drafting.definition(net) for name, net in samples.items()
    }
    assert "source's RAW" in prompt and "<expansion_node_key>_item" in prompt
    assert "not Python expressions" in prompt and "shares the outer worker limit" in prompt
    assert prepared["context"]["examples"][1]["network"]["nodes"][1]["persona"]
    patterns = prepared["context"]["provided_cden_abstractions"]
    assert patterns["answer_check"]["source"] == "Answer_Check_Network.csv"
    assert patterns["report_synthesis"]["data_dependencies"]["risk_score"] == ["compounding_factors", "response_efforts", "summary_context"]
    assert all(len(p["source_sha256"]) == 64 for p in patterns.values())
    assert prepared["context"]["input_contract"]["fields"]["text"] == ["str"]
    assert "Coastal birds" not in prompt  # actual input values are not needed
    assert len(prompt) < drafting.MAX_PROMPT_CHARS


def test_preserves_project_sample_family_and_current_inputs(project):
    _, _, doc, root = project
    doc["nets"]["custom_parent"] = copy.deepcopy(doc["nets"]["main"])
    doc["nets"]["custom_parent"]["nodes"][1]["fx_params"]["chatNet"] = "custom_child"
    doc["nets"]["custom_child"] = copy.deepcopy(doc["nets"]["book"])
    doc["nets"]["custom_child"]["nodes"][1]["prompt"] = "recall: [titles_item]"
    prepared = drafting.prepare_context(doc, "main", "Adapt custom_parent", root, ["enabled_cleaner"])
    actual = next(e["networks"] for e in prepared["context"]["examples"] if e["source"] == "project sample pool")
    assert actual["custom_parent"] == drafting.definition(doc["nets"]["custom_parent"])
    assert actual["custom_child"] == drafting.definition(doc["nets"]["custom_child"])
    assert "enabled_cleaner" in prepared["context"]["available_functions"]
    assert "project:custom_parent" in prepared["summary"]["examples"]


def test_old_project_gets_examples_without_migration_or_workflow_replacement(project):
    _, _, doc, root = project
    doc["nets"] = {"mine": {"nodes": [{"key": "Start", "prompt": "recall: [text]", "fx": "pass"}], "edges": []}}
    doc["entry"] = "mine"
    original = copy.deepcopy(doc)
    prepared = drafting.prepare_context(doc, "mine", "Create a classifier", root)
    assert len(prepared["context"]["examples"][0]["networks"]) == 6
    assert [x["name"] for x in prepared["context"]["available_project_cdens"]] == ["mine"]
    assert doc == original


def test_large_graph_is_explicitly_abstracted_and_task_is_preserved(project):
    _, _, doc, root = project
    doc["nets"]["main"]["nodes"][0]["prompt"] = "recall: " + "x" * 20000
    request = "Please adapt this graph while retaining [text]."
    prepared = drafting.prepare_context(doc, "main", request, root)
    assert prepared["context"]["current_network"]["abstraction"] is True
    assert prepared["context"]["request"] == request
    assert prepared["summary"]["notes"]
    assert len(prepared["prompt"]) < drafting.MAX_PROMPT_CHARS
    with pytest.raises(ValueError, match="at most"):
        drafting.prepare_context(doc, "main", "x" * (drafting.MAX_REQUEST_CHARS + 1), root)


@pytest.mark.parametrize("defect,expected", [("fx", "Unknown or disabled chatFX"), ("child", "nested CDEN"), ("model", "available model alias")])
def test_project_contract_is_validated_before_return(project, monkeypatch, defect, expected):
    _, _, doc, root = project
    doc["routes"] = [{"model": "local", "route": "openai/local", "ip": "http://127.0.0.1:1234/v1"}]
    network = copy.deepcopy(drafting.improvement.SCHEMA_EXAMPLE)
    network["nodes"][1]["model"] = "local"
    if defect == "fx":
        network["nodes"][1]["fx"] = "made_up_cleaner"
    elif defect == "child":
        network["nodes"][1].update(fx="expandIterable", fx_params={"chatNet": "not_registered"})
    else:
        network["nodes"][1]["model"] = "not_available"
    def structured(prompt, model, validate, **kwargs):
        validate({"name": "draft", "network": network, "rationale": "Final category output"})
    monkeypatch.setattr(drafting.constructor, "run_constructor", structured)
    prepared = drafting.prepare_context(doc, "main", "Classify text", root)
    with pytest.raises(ValueError, match=expected):
        drafting.draft_cden(prepared, doc, model="local")


def test_replaced_workflow_must_receive_knowledge_context(project):
    _, _, doc, root = project
    prepared = drafting.prepare_context(doc, "main", "Classify text", root)
    workflow = {"nodes": [{"key": "Start", "prompt": "Make some JSON"}], "edges": []}
    with pytest.raises(ValueError, match=r"consume \[request\]"):
        drafting.draft_cden(prepared, doc, model="local", workflow=workflow)


class KnowledgeBackend(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append(request)
        prompt = request["messages"][-1]["content"]
        if prompt.startswith("Draft a cden artifact"):
            # Fail closed if the GUI has stopped supplying the guide or examples.
            assert drafting.authoring_guide() in prompt
            context = context_json(prompt)
            samples = context["examples"][0]["networks"]
            assert {"main", "book", "article_triage", "nested_groups", "nested_group", "nested_title"} <= samples.keys()
            assert context["input_contract"]["fields"]["relevant"] == ["str"]
            # Derive the branch topology from the supplied real sample. Adapt
            # the included branch into the task's requested JSON extraction.
            network = copy.deepcopy(samples["article_triage"])
            network["nodes"][1].update(
                prompt="Extract the title as JSON with key title from this text: [text]",
                persona="Use the supplied evidence only.", model="local", tokens=128, fx="insertJson",
            )
            self.server.drafts += 1
            if self.server.drafts == 1:
                network["nodes"][1]["fx"] = "invented_extractor"
            else:
                assert "Unknown or disabled chatFX" in prompt
                assert "Previous draft" in prompt
            answer = {"name": "article_triage", "network": network,
                      "rationale": "Adapted conditional sample. Inputs relevant and text. Final included output is a title object; excluded is a reason."}
        else:
            assert prompt.startswith("Extract the title as JSON")
            answer = {"title": "Coastal birds"}
        content = json.dumps(answer)
        payload = json.dumps({"id": "context-test", "object": "chat.completion", "created": 1,
            "model": "local", "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def worker(root, run_id, operation, args):
    run = root / "runs" / run_id
    snapshot_project(root, run)
    _run_worker(root, run, operation, args, threading.Event(), threading.Event(), threading.BoundedSemaphore(2))
    status = read_json(run / "status.json")
    assert status["status"] == "completed", status
    return run, status


def test_worker_sends_knowledge_repairs_applies_and_executes(project):
    app, identifier, doc, root = project
    host = ThreadingHTTPServer(("127.0.0.1", 0), KnowledgeBackend)
    host.requests, host.drafts = [], 0
    thread = threading.Thread(target=host.serve_forever, daemon=True)
    thread.start()
    try:
        doc["input"] = "inputs/triage.csv"
        doc["settings"].update(assistant="local", supervisor="local")
        doc["routes"] = [{"model": "local", "route": "openai/local", "ip": f"http://127.0.0.1:{host.server_port}/v1"}]
        save_project(root, doc)
        before = read_project(root)
        draft_run, status = worker(root, "draft", "assistant", {
            "kind": "cden", "network": "main",
            "request": "Adapt article_triage: use relevant to branch; extract a JSON title from text for included articles; keep an excluded reason.",
        })
        assert status["inference_calls"] == 2
        prepared = read_json(draft_run / "authoring-context.json")
        first = host.requests[0]["messages"][-1]["content"]
        assert first.startswith(prepared["prompt"])
        assert read_project(root) == before  # proposal must not apply itself
        applied = app.apply_draft(identifier, "draft")
        assert applied["applied_network"] == "article_triage_2"
        assert applied["project"]["output_node"] == ""
        assert applied["project"]["nets"]["article_triage"] == before["nets"]["article_triage"]
        doc = applied["project"]
        doc.update(input="inputs/task.csv", output_node="")
        (root / doc["input"]).write_text('relevant,text\nyes,Coastal birds\nno,Unrelated\n')
        save_project(root, doc)
        run, status = worker(root, "execute", "run", {})
        assert status["inference_calls"] == 1
        rows = read_jsonl(run / "results.jsonl")
        assert rows[0]["result"]["included"] == {"title": "Coastal birds"}
        assert "excluded" not in rows[0]["result"]
        assert "included" not in rows[1]["result"]
        assert rows[1]["result"]["excluded"] == "Excluded by the synthetic relevance label"
    finally:
        host.shutdown()
        host.server_close()
        thread.join()


def test_replaceable_internal_drafter_can_use_a_nested_cden(project):
    _, _, doc, root = project
    host = ThreadingHTTPServer(("127.0.0.1", 0), KnowledgeBackend)
    host.requests, host.drafts = [], 0
    thread = threading.Thread(target=host.serve_forever, daemon=True); thread.start()
    try:
        doc["input"] = "inputs/triage.csv"
        doc["settings"].update(assistant="local", supervisor="local", draft_tokens=1024)
        doc["routes"] = [{"model": "local", "route": "openai/local", "ip": f"http://127.0.0.1:{host.server_port}/v1"}]
        doc["nets"]["custom_drafter"] = {
            "pool": "internal", "nodes": [
                {"key": "Start", "prompt": "[request]\n[validation_feedback]", "persona": "Return the requested CDEN JSON", "fx": "insertJson", "tokens": 8192, "model": "[assistant_model]"},
                {"key": "items", "prompt": 'recall: ["record"]', "fx": "expandIterable", "tokens": 1, "fx_params": {"chatNet": "internal_child"}},
            ], "edges": [{"source": "Start", "target": "items", "fx": "null"}], "result_nodes": ["Start"]}
        doc["nets"]["internal_child"] = {"pool": "internal", "nodes": [{"key": "Start", "prompt": "recall: [items_item]", "fx": "pass", "tokens": 1}], "edges": []}
        doc["workbench_workflows"]["cden"] = "custom_drafter"
        save_project(root, doc)
        run, status = worker(root, "nested_internal", "assistant", {"kind": "cden", "network": "main", "request": "Create an article triage CDEN"})
        assert status["inference_calls"] == 2
        assert any(e.get("network") == "internal_child" for e in read_jsonl(run / "events.jsonl"))
        assert host.requests[0]["max_tokens"] <= 1024
    finally:
        host.shutdown(); host.server_close(); thread.join()
