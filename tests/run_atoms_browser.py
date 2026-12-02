"""Practitioner task walkthrough in Chromium with a deterministic HTTP model."""
from http.server import ThreadingHTTPServer
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import sys

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).parent)]

from tabulairity.workbench import Handler, Workbench
from test_workbench_atom_transport import AtomBackend


def main():
    with tempfile.TemporaryDirectory(prefix="atoms-browser-") as directory:
        app = Workbench(Path(directory) / "projects")
        servers = [ThreadingHTTPServer(("127.0.0.1", 0), Handler), ThreadingHTTPServer(("127.0.0.1", 0), AtomBackend)]
        servers[0].app = app; servers[1].requests = []; servers[1].bad_stage = None
        for server in servers: threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            result = subprocess.run(["node", str(Path(__file__).with_name("atoms_browser.cjs"))],
                env={**os.environ, "TABULAIRITY_QA_URL": f"http://127.0.0.1:{servers[0].server_port}",
                     "TABULAIRITY_QA_BACKEND": f"127.0.0.1:{servers[1].server_port}"}, timeout=180)
            return result.returncode
        finally:
            for process, paused, stopped in app.processes.values():
                stopped.set(); paused.clear(); process.join(timeout=5)
                if process.is_alive(): process.terminate(); process.join(timeout=3)
            for server in servers: server.shutdown(); server.server_close()


if __name__ == "__main__": raise SystemExit(main())
