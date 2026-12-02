from http.server import ThreadingHTTPServer
from pathlib import Path
import os
import subprocess
import sys
import threading
import tempfile

os.environ['LITELLM_LOCAL_MODEL_COST_MAP'] = 'True'
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
from test_workbench import Backend
from tabulairity.workbench import Workbench, Handler, STATIC


def main():
    output = Path(os.environ.get('TABULAIRITY_QA_OUTPUT', 'qa-results')).resolve()
    output.mkdir(parents=True, exist_ok=True)
    workspace = tempfile.TemporaryDirectory(prefix='tabulairity-frontend-')
    app = Workbench(Path(workspace.name) / 'projects')
    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    server.app = app
    backend = ThreadingHTTPServer(('127.0.0.1', 0), Backend)
    backend.requests = []
    threads = []
    try:
        for host in [server, backend]:
            thread = threading.Thread(target=host.serve_forever, daemon=True)
            thread.start()
            threads.append(thread)
        result = subprocess.run(
            ['node', str(ROOT / 'frontend_check.cjs')],
            env={**os.environ,
                 'TABULAIRITY_QA_ASSETS': str(STATIC),
                 'TABULAIRITY_QA_OUTPUT': str(output),
                 'TABULAIRITY_QA_URL': f'http://127.0.0.1:{server.server_port}',
                 'TABULAIRITY_QA_MODEL_URL': f'http://127.0.0.1:{backend.server_port}/v1'},
            capture_output=True, text=True, timeout=120,
        )
        log = result.stdout + result.stderr
        (output / 'frontend-check.log').write_text(log)
        print(log, flush=True)
        return result.returncode
    finally:
        for process, paused, stopped in app.processes.values():
            stopped.set()
            paused.clear()
            process.join(timeout=5)
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
        for host in [server, backend]:
            host.shutdown()
            host.server_close()
        for thread in threads:
            thread.join(timeout=5)
        workspace.cleanup()


if __name__ == '__main__':
    raise SystemExit(main())
