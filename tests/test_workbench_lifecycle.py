"""Actual worker processes: pause, live review, resume, stop, export and CLI."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import uuid
import zipfile

from tabulairity import core as tb
from tabulairity.workbench import Workbench, read_json, read_jsonl, save_project


class ControlledBackend(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with self.server.lock:
            self.server.requests.append(request)
            if request["model"] == "writer-model":
                index = self.server.writer_calls
                self.server.writer_calls += 1
            else:
                index = None
        if index is None:
            content = json.dumps({"flags": [], "failure_modes": [], "revisions": []})
        else:
            self.server.arrivals[index].set()
            assert self.server.releases[index].wait(20), "Test did not release model response"
            content = f"output-{index}"
        payload = json.dumps({"id": "lifecycle", "object": "chat.completion", "created": 1,
            "model": request["model"], "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30}}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload))); self.end_headers(); self.wfile.write(payload)


def until(predicate, timeout=25):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(.05)
    raise AssertionError("Timed out waiting for worker state")


def test_pause_live_review_resume_stop_and_export(tmp_path):
    host = ThreadingHTTPServer(("127.0.0.1", 0), ControlledBackend)
    host.requests, host.writer_calls, host.lock = [], 0, threading.Lock()
    host.arrivals = [threading.Event() for _ in range(3)]
    host.releases = [threading.Event() for _ in range(3)]
    thread = threading.Thread(target=host.serve_forever, daemon=True); thread.start()
    app = Workbench(tmp_path / "projects")
    created = app.create("Lifecycle")
    identifier, doc = created["id"], created["project"]
    root = app.project(identifier)
    try:
        unique = uuid.uuid4().hex
        (root / "inputs/work.csv").write_text("text\n" + "\n".join(unique + f"-{i}" for i in range(3)) + "\n")
        doc["nets"]["task"] = {"pool": "user", "nodes": [{"key": "Start", "prompt": "Read [text]", "persona": "Return a short output", "fx": "pass", "tokens": 20, "model": "writer"}], "edges": []}
        doc.update(entry="task", input="inputs/work.csv", output_node="Start")
        doc["settings"].update(assistant="writer", supervisor="critic", workers=1)
        doc["routes"] = [{"model": alias, "route": "openai/" + model, "ip": f"http://127.0.0.1:{host.server_port}/v1"}
            for alias, model in [("writer", "writer-model"), ("critic", "critic-model")]]
        save_project(root, doc)
        run = app.start(identifier, "run", {})["run_id"]
        assert host.arrivals[0].wait(20)
        host.releases[0].set()
        assert host.arrivals[1].wait(20)
        app.control(identifier, run, "pause")
        host.releases[1].set()
        until(lambda: app.run_status(identifier, run)["status"] == "paused")
        assert not host.arrivals[2].is_set()
        # Review completed evidence while the source run remains paused. The
        # supervisor uses the same shared inference gate, without deadlocking.
        review = app.start(identifier, "review", {"run_id": run})["run_id"]
        until(lambda: app.run_status(identifier, review)["status"] in {"completed", "failed"})
        assert app.run_status(identifier, review)["status"] == "completed"
        assert read_json(root / "runs" / review / "draft.json")["reviewed_records"] == 1
        assert any(r["model"] == "critic-model" for r in host.requests)
        app.control(identifier, run, "resume")
        assert host.arrivals[2].wait(20)
        app.control(identifier, run, "stop")
        host.releases[2].set()
        final = until(lambda: (s if (s := app.run_status(identifier, run))["status"] in {"stopped", "failed", "completed"} else None))
        assert final["status"] == "stopped", final
        assert final["inputs_done"] == 2 and final["rows"] == 2
        assert final["inference_calls"] == 3
        assert final["mean_calls_per_input"] == 1
        assert [row["Start"] for row in read_jsonl(root / "runs" / run / "table.jsonl")] == ["output-0", "output-1"]
        exported = tmp_path / "exported"
        with zipfile.ZipFile(app.export(identifier)) as archive:
            archive.extractall(exported)
        # Verify the standardized CLI on an exported project without relying on
        # the GUI. Select the bundled deterministic graph for a model-free run.
        exported_doc = read_json(exported / "project.json")
        exported_doc.update(entry="main", input="inputs/catalog.json", output_node="titles")
        save_project(exported, exported_doc)
        result = subprocess.run([sys.executable, "run.py", "--output", "cli.csv"], cwd=exported,
            env={**os.environ, "PYTHONPATH": str(Path(tb.__file__).resolve().parents[1])}, capture_output=True, text=True, timeout=25)
        assert result.returncode == 0, result.stdout + result.stderr
        assert "Coastal birds" in (exported / "cli.csv").read_text()
    finally:
        for release in host.releases: release.set()
        for process, paused, stopped in list(app.processes.values()):
            stopped.set(); paused.clear(); process.join(timeout=5)
            if process.is_alive(): process.terminate(); process.join(timeout=5)
        host.shutdown(); host.server_close(); thread.join()
