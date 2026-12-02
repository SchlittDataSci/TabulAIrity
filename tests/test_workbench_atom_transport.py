"""Four-stage prompt atom through real local HTTP transport and spawned workers.

The backend is deterministic. This tests the runtime contract, not model quality.
"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import time
import uuid
from types import SimpleNamespace

import pytest

from tabulairity import core as tb
from tabulairity.workbench import (Workbench, _run_worker, read_json, read_jsonl,
    read_project, save_project, snapshot_project)
from tabulairity.workbench_atoms import insert_atom


FINAL = "Summarise [text] as JSON with finding and limitations. Use only the supplied evidence and preserve uncertainty."


class AtomBackend(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_GET(self):
        self.reply({"data": [{"id": "fixture-model"}]})

    def reply(self, value):
        payload = json.dumps(value).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload))); self.end_headers(); self.wfile.write(payload)

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append(request)
        text = request["messages"][-1]["content"]
        stage = text.splitlines()[0]
        if stage == "ATOM_STAGE: analyse":
            answer = {"intent": "Summarise evidence", "output_structure": "JSON with finding and limitations",
                "constraints": ["Preserve [text]", "Use supplied evidence"], "risks": ["Overstated certainty"], "assumptions": []}
            if self.server.bad_stage == "analyse": answer = {"intent": "wrong shape"}
        elif stage == "ATOM_STAGE: draft":
            answer = "Summarise [text] as JSON with finding and limitations."
        elif stage == "ATOM_STAGE: critique":
            assert "Summarise [text] as JSON" in text, "Critique did not consume the draft"
            answer = {"issues": ["Uncertainty omitted"], "mitigations": ["PRESERVE_UNCERTAINTY_SENTINEL"]}
            if self.server.bad_stage == "critique": answer = {"issues": "wrong type", "mitigations": []}
        elif stage == "ATOM_STAGE: revise":
            assert "PRESERVE_UNCERTAINTY_SENTINEL" in text, "Revision did not consume critique"
            answer = "" if self.server.bad_stage == "revise" else FINAL
        else:
            answer = "ready"
        content = json.dumps(answer) if isinstance(answer, dict) else answer
        self.reply({"id": "atom-fixture", "object": "chat.completion", "created": 1,
            "model": request["model"], "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 20, "total_tokens": 40}})


@pytest.fixture
def backend():
    server = ThreadingHTTPServer(("127.0.0.1", 0), AtomBackend)
    server.requests, server.bad_stage = [], None
    thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
    try: yield server
    finally: server.shutdown(); server.server_close(); thread.join()


def setup_project(tmp_path, backend):
    app = Workbench(tmp_path / "projects"); created = app.create("Prompt atom")
    identifier, doc = created["id"], created["project"]
    doc["settings"].update(assistant="writer", supervisor="writer", workers=2)
    doc["routes"] = [{"model": "writer", "route": "openai/fixture-model", "ip": f"127.0.0.1:{backend.server_port}/v1"}]
    save_project(app.project(identifier), doc)
    return app, identifier, doc


def until_done(app, identifier, run_id):
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        state = app.run_status(identifier, run_id)
        if state.get("status") in {"completed", "failed", "interrupted"}: return state
        time.sleep(.05)
    raise AssertionError("Atom worker did not finish")


def test_trial_in_spawned_worker_and_exported_cli(tmp_path, backend, monkeypatch):
    app, identifier, doc = setup_project(tmp_path, backend)
    root = app.project(identifier); before = read_project(root)
    args = {"atom": "improve_prompt", "values": {"user_prompt": "Summarise [text] as JSON. " + uuid.uuid4().hex}}
    trial = app.start(identifier, "atom_test", args)
    try:
        state = until_done(app, identifier, trial["run_id"])
        assert state["status"] == "completed", state
        assert state["inference_calls"] == 4 and state["failed_inputs"] == 0
        run = root / "runs" / trial["run_id"]
        assert read_jsonl(run / "table.jsonl")[0]["result"] == FINAL
        assert len(backend.requests) == 4
        assert read_project(root) == before
        repeated = app.start(identifier, "atom_test", args)
        reused = until_done(app, identifier, repeated["run_id"])
        assert reused["status"] == "completed" and reused["inference_calls"] == 0
        assert reused["cache_hits"] == 4 and len(backend.requests) == 4
        snapshot = read_json(run / "snapshot/project.json")
        assert snapshot["nets"]["atom_test"]["atom_instances"][0]["model_steps"] == 4
        assert all("context_length" not in request for request in backend.requests)
        # Re-execute the same frozen graph via the exported CLI, without GUI state.
        import subprocess, sys, os
        import zipfile
        export = tmp_path / "portable"
        with zipfile.ZipFile(app.export(identifier)) as archive: archive.extractall(export)
        frozen = export / "runs" / trial["run_id"] / "snapshot"
        result = subprocess.run([sys.executable, str(frozen / "run.py")], cwd=tmp_path,
            env={**os.environ, "PYTHONPATH": str(__import__("pathlib").Path(tb.__file__).resolve().parents[1])},
            capture_output=True, text=True, timeout=35)
        assert result.returncode == 0, result.stdout + result.stderr
        assert len(backend.requests) == 8
    finally:
        for process, _, _ in app.processes.values():
            process.join(timeout=3)
            if process.is_alive(): process.terminate(); process.join(timeout=3)


@pytest.mark.parametrize("stage,expected_calls", [("analyse", 1), ("critique", 3)])
def test_malformed_structured_stage_fails_and_cannot_produce_a_prompt(tmp_path, backend, monkeypatch, stage, expected_calls):
    monkeypatch.setattr(tb, "useCache", False)
    backend.bad_stage = stage
    app, identifier, doc = setup_project(tmp_path, backend); root = app.project(identifier)
    doc.update(entry="try", output_node="result", nets={"try": {"nodes": [{"key": "Start", "fx": "pass", "prompt": "recall: ready"}], "edges": []}})
    doc = insert_atom(doc, "try", doc["atoms"]["improve_prompt"], "Start", "result", {"user_prompt": {"mode": "literal", "value": "Summarise [text]"}})["project"]
    save_project(root, doc); run = root / "runs/bad"; snapshot_project(root, run)
    _run_worker(root, run, "atom_test", {}, threading.Event(), threading.Event(), threading.BoundedSemaphore(2))
    status = read_json(run / "status.json")
    assert status["status"] == "failed" and status["failed_inputs"] > 0
    assert status["inference_calls"] == expected_calls * status["inputs_done"]
    assert all(row["result"] is None for row in read_jsonl(run / "table.jsonl"))
    assert "Atom response needs" in (run / "events.jsonl").read_text()


def test_gemini_route_uses_litellm_provider_endpoint_without_network(tmp_path, monkeypatch):
    (tmp_path / "config").mkdir()
    (tmp_path / "config/model_routes.csv").write_text("model,route,ip,key_env\ngoogle,gemini/gemini-2.5-pro,remote,GEMINI_API_KEY\n")
    monkeypatch.chdir(tmp_path)
    tb.loadModelRoutes("config/model_routes.csv")
    calls = []
    def completion(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ready"))])
    monkeypatch.setattr(tb, "completion", completion)
    monkeypatch.setenv("GEMINI_API_KEY", "fixture-key")
    result = tb.getChatContent([{"role": "user", "content": "ready"}], 8, "google")
    assert result == "ready"
    assert calls[0]["model"] == "gemini/gemini-2.5-pro"
    assert calls[0]["api_base"] is None and calls[0]["api_key"] == "fixture-key"
