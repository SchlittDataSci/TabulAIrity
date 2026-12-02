"""Malformed model responses, native Ollama transport, bounded recovery and evidence."""
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading

import pytest

from tabulairity import core as tb, selfimprovement as si
from tabulairity import workbench_constructor as constructor
from tabulairity.workbench import (Workbench, _run_worker, read_json, read_project,
    save_project, snapshot_project)


NETWORK = {"nodes": [{"key": "Start", "fx": "pass", "prompt": "recall: [text]", "persona": "", "tokens": 1}], "edges": []}
DRAFT = {"name": "copy_text", "network": NETWORK, "rationale": "Copy the input", "output_node": "Start"}
MALFORMED = '{"name":"copy_text","network":{"nodes":[{"key":"Start","prompt":"Return "yes" for [text]","fx":"pass"}],"edges":[]}}'


@pytest.mark.parametrize("response", [json.dumps(DRAFT), "```json\n" + json.dumps(DRAFT) + "\n```",
    "<think>Which graph?</think>\n" + json.dumps(DRAFT), "Here is the CDEN:\n" + repr(DRAFT),
    json.dumps(json.dumps(DRAFT)), "[CDEN]\n" + json.dumps(DRAFT) + "\nUse [text] as the input."])
def test_complete_json_and_framed_literal_responses_preserve_content(response):
    value, _ = constructor.parse_response(response)
    assert value == DRAFT


def test_lossless_syntax_normalisation_does_not_rewrite_prompt_data():
    response = '{"nodes":[{"key":"Start","prompt":"recall: Line one\nLine two [text], } <think>literal</think>","persona":"","self_eval":false,}],"edges":[],}'
    value, notes = constructor.parse_response(response)
    assert value["nodes"][0]["prompt"] == 'recall: Line one\nLine two [text], } <think>literal</think>'
    assert value["nodes"][0]["self_eval"] is False
    assert any("trailing" in note for note in notes)
    assert any("control" in note for note in notes)


@pytest.mark.parametrize("response", ['{"network":{"nodes":[{"key":"Start"}],"edges":[]}',
    '{"network":{"nodes":[{"key":"Start","prompt":"cut',
    '```json\n{"network":{"nodes":[{"key":"Start"}],"edges":[]}'])
def test_incomplete_outer_graphs_cannot_be_salvaged_from_complete_inner_nodes(response):
    with pytest.raises(constructor.CdenSyntaxError) as caught:
        constructor.parse_response(response)
    assert caught.value.kind == "incomplete"


def test_malformed_quotes_require_repair_and_report_the_json_location():
    with pytest.raises(constructor.CdenSyntaxError) as caught:
        constructor.parse_response(MALFORMED)
    assert caught.value.line == 1 and caught.value.column > 1


def test_multiple_answers_and_executable_python_are_not_guessed_or_executed(tmp_path):
    with pytest.raises(constructor.CdenSyntaxError): constructor.parse_response(json.dumps(DRAFT) + "\n" + json.dumps(DRAFT))
    marker = tmp_path / "should_not_exist"
    code = f"__import__('pathlib').Path({str(marker)!r}).write_text('x')"
    with pytest.raises(constructor.CdenSyntaxError): constructor.parse_response(code)
    assert not marker.exists()


@pytest.mark.parametrize("value", [NETWORK, [{"type": "node", "key": "Start", "prompt": "recall: [text]", "fx": "pass", "tokens": 1}],
    {"name": "legacy", "network": [{"type": "node", "key": "Start", "prompt": "recall: [text]", "fx": "pass", "tokens": 1}]}])
def test_core_cden_shapes_do_not_require_display_metadata(value):
    original = deepcopy(value)
    draft, _ = constructor.normalize_draft(value)
    from tabulairity.workbench import validate_network, graph_from_network
    validate_network(draft["network"])
    result = tb.walkChatNet(graph_from_network(draft["network"]), varStore={"text": "expected"}, verbosity=0)
    assert result["success"] and result["Start"] == "expected"
    assert value == original


def test_reproduce_old_raw_loss_and_verify_new_repair_receives_failed_text(monkeypatch):
    prompts, answers = [], iter([MALFORMED, json.dumps(DRAFT)])
    def ask(prompt, persona, **kwargs):
        prompts.append(prompt)
        return next(answers)
    monkeypatch.setattr(tb, "askChatQuestion", ask)
    si._structured("Construct a CDEN", "local", lambda value: None)
    assert "Previous draft:\nNone" in prompts[1] and MALFORMED not in prompts[1]
    prompts.clear(); answers = iter([MALFORMED, json.dumps(DRAFT)])
    events = []
    result = constructor.run_constructor("Construct a CDEN", "local", lambda value: None, observer=events.append)
    assert MALFORMED in prompts[1]
    assert result["network"] == NETWORK and result["constructor"]["attempts"] == 2
    attempts = [e for e in events if e["event"] == "cden_attempt"]
    assert len(attempts) == 2 and attempts[0]["raw"] == MALFORMED


def test_bounded_failure_retains_every_raw_response(monkeypatch):
    monkeypatch.setattr(tb, "askChatQuestion", lambda *args, **kwargs: MALFORMED)
    with pytest.raises(constructor.CdenSyntaxError) as caught:
        constructor.run_constructor("Construct", "local", lambda value: None)
    assert len(caught.value.attempts) == 2
    assert all(a["raw"] == MALFORMED and a["column"] for a in caught.value.attempts)


def test_long_repair_context_preserves_the_syntax_error_site():
    raw = 'x' * 10000 + 'SYNTAX_SITE' + 'y' * 10000
    feedback = constructor._feedback(raw, constructor.CdenSyntaxError("Bad quote", line=1, column=10001))
    assert 'SYNTAX_SITE' in feedback and len(feedback) < 6500


class ConstructorBackend(BaseHTTPRequestHandler):
    def log_message(self, *_): pass

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path.endswith("/show"):
            self.reply({"capabilities": ["completion"], "model_info": {"general.architecture": "gemma4"}}); return
        self.server.requests.append({"path": self.path, "request": request})
        content = self.server.responses.pop(0)
        if self.path == "/api/chat":
            self.reply({"model": request["model"], "created_at": "2026-10-19T00:00:00Z", "done": True,
                "done_reason": "stop", "message": {"role": "assistant", "content": content},
                "prompt_eval_count": 50, "eval_count": 50})
        else:
            self.reply({"id": "constructor", "object": "chat.completion", "created": 1, "model": request["model"],
                "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 50, "total_tokens": 100}})

    def reply(self, value):
        data = json.dumps(value).encode(); self.send_response(200)
        self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(data)))
        self.end_headers(); self.wfile.write(data)


@pytest.fixture
def backend():
    host = ThreadingHTTPServer(("127.0.0.1", 0), ConstructorBackend)
    host.requests, host.responses = [], []
    thread = threading.Thread(target=host.serve_forever, daemon=True); thread.start()
    try: yield host
    finally: host.shutdown(); host.server_close(); thread.join()


def project(tmp_path, host, provider):
    app = Workbench(tmp_path / "projects"); created = app.create("Syntax regression")
    identifier, doc = created["id"], created["project"]
    doc["settings"].update(assistant="local", supervisor="local", draft_tokens=4096)
    endpoint = f"http://127.0.0.1:{host.server_port}" + ("" if provider == "ollama_chat" else "/v1")
    doc["routes"] = [{"model": "local", "route": provider + "/gemma4:26b", "ip": endpoint}]
    save_project(app.project(identifier), doc)
    return app, identifier, doc


def run(app, identifier, name, **args):
    root = app.project(identifier); folder = root / "runs" / name; snapshot_project(root, folder)
    _run_worker(root, folder, "assistant", {"kind": "cden", "network": "main", "request": "Copy [text] without a model call", **args},
                threading.Event(), threading.Event(), threading.BoundedSemaphore(2))
    return folder, read_json(folder / "status.json")


@pytest.mark.parametrize("provider", ["ollama_chat", "openai"])
def test_real_transport_repairs_syntax_retains_evidence_and_applies(tmp_path, backend, provider):
    backend.responses[:] = [MALFORMED, json.dumps(DRAFT)]
    app, identifier, doc = project(tmp_path, backend, provider)
    root = app.project(identifier); before = read_project(root)
    folder, state = run(app, identifier, "fixed", draft_tokens=8192)
    assert state["status"] == "completed", state
    assert state["inference_calls"] == 2 and state["validation_failures"] == 1
    assert read_project(root) == before
    assert MALFORMED in backend.requests[1]["request"]["messages"][-1]["content"]
    first = backend.requests[0]
    assert first["path"] == ("/api/chat" if provider == "ollama_chat" else "/v1/chat/completions")
    assert (first["request"]["options"]["num_predict"] if provider == "ollama_chat" else first["request"]["max_tokens"]) == 8192
    assert "context_length" not in json.dumps(first)
    evidence = read_json(folder / "constructor-attempts.json")
    assert len(evidence["attempts"]) == 2 and evidence["attempts"][0]["raw"] == MALFORMED
    app.apply_draft(identifier, "fixed")
    assert read_project(root)["nets"]["copy_text"]["nodes"][0]["prompt"] == "recall: [text]"


def test_failed_generation_keeps_downloadable_raw_and_does_not_apply(tmp_path, backend):
    backend.responses[:] = [MALFORMED, MALFORMED]
    app, identifier, doc = project(tmp_path, backend, "openai")
    before = read_project(app.project(identifier))
    folder, state = run(app, identifier, "failed")
    assert state["status"] == "failed" and not (folder / "draft.json").exists()
    assert len(read_json(folder / "constructor-attempts.json")["attempts"]) == 2
    assert read_project(app.project(identifier)) == before


def test_new_constructor_job_does_not_replay_bad_cached_generation(tmp_path, backend):
    app, identifier, doc = project(tmp_path, backend, "openai")
    backend.responses[:] = [MALFORMED, MALFORMED, json.dumps(DRAFT)]
    original = tb.useCache
    _, failed = run(app, identifier, "first")
    assert failed["status"] == "failed" and tb.useCache == original
    _, good = run(app, identifier, "fresh")
    assert good["status"] == "completed" and good["inference_calls"] == 1
    assert len(backend.requests) == 3 and tb.useCache == original


def test_stock_constructor_honours_a_larger_project_budget(tmp_path, backend):
    app, identifier, doc = project(tmp_path, backend, "openai")
    # dev17/dev18 saved the stock Start node with 4096 tokens, even when a
    # larger project-level draft ceiling was chosen later.
    assert doc["nets"]["workbench_cden"]["nodes"][0]["tokens"] == 4096
    doc["settings"]["draft_tokens"] = 12288
    save_project(app.project(identifier), doc)
    backend.responses[:] = [json.dumps(DRAFT)]
    _, status = run(app, identifier, "larger")
    assert status["status"] == "completed" and backend.requests[0]["request"]["max_tokens"] == 12288


def test_deliberately_reduced_workflow_node_budget_is_retained(tmp_path, backend):
    app, identifier, doc = project(tmp_path, backend, "openai")
    doc["nets"]["workbench_cden"]["nodes"][0]["tokens"] = 512
    doc["settings"]["draft_tokens"] = 12288
    save_project(app.project(identifier), doc)
    backend.responses[:] = [json.dumps(DRAFT)]
    _, status = run(app, identifier, "custom_limit")
    assert status["status"] == "completed" and backend.requests[0]["request"]["max_tokens"] == 512


@pytest.mark.parametrize("budget", [0, -1, True, 8192.5, "8192"])
def test_invalid_constructor_budget_is_rejected_before_start(tmp_path, budget):
    app = Workbench(tmp_path); identifier = app.create("Budget")["id"]
    with pytest.raises(ValueError, match="positive whole"):
        app.start(identifier, "assistant", {"kind": "cden", "draft_tokens": budget})
