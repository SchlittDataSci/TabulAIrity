"""Browser audit fixtures, deliberately separate from real-model evaluation."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading
from http.server import ThreadingHTTPServer

from tabulairity.workbench import Workbench, Handler, atomic_json, save_project, snapshot_project
from run_usability_study import StudyBackend


def main():
    with tempfile.TemporaryDirectory(prefix="workbench-acceptance-") as directory:
        app = Workbench(Path(directory) / "projects")
        servers = [ThreadingHTTPServer(("127.0.0.1", 0), Handler), ThreadingHTTPServer(("127.0.0.1", 0), StudyBackend)]
        servers[0].app = app; servers[1].requests = []
        created = app.create("Acceptance")
        root = app.project(created["id"]); doc = created["project"]
        doc["routes"] = [{"model": alias, "route": "openai/mock-model", "ip": f"http://127.0.0.1:{servers[1].server_port}/v1"}
                         for alias in ["gemma4:26b", "better-variant"]]
        save_project(root, doc)
        app.upload(created["id"], "existing.py", "fx", 'def trim(response, chatVars):\n    return response.strip()\nCHAT_FX={"trim":trim}\n')
        run = root / "runs/long-evidence"
        snapshot_project(root, run)
        atomic_json(run / "status.json", {"status": "completed", "operation": "run", "rows": 120, "inference_calls": 0})
        with (run / "events.jsonl").open("w") as f:
            for index in range(750):
                raw = ("q" * 20000 + "FULL_RESPONSE_END") if index == 0 else f"evidence-{index}"
                f.write(json.dumps({"event": "node_complete", "seq": index + 1, "node": "titles", "raw": raw, "prompt": f"prompt-{index}"}) + "\n")
        with (run / "table.jsonl").open("w") as f:
            for index in range(120):
                f.write(json.dumps({"title": f"row-{index}", "_row_id": f"{index}:0", "_input_index": index}) + "\n")
        for server in servers: threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            result = subprocess.run(["node", str(Path(__file__).with_name("acceptance_browser.cjs"))], env={**os.environ,
                "TABULAIRITY_QA_URL": f"http://127.0.0.1:{servers[0].server_port}"}, timeout=180)
            return result.returncode
        finally:
            for process, paused, stopped in app.processes.values():
                stopped.set(); paused.clear(); process.join(timeout=5)
                if process.is_alive(): process.terminate(); process.join(timeout=5)
            for server in servers: server.shutdown(); server.server_close()


if __name__ == "__main__": raise SystemExit(main())
