"""Run scripted usability tasks in a real headless browser against a local fixture.

Requires Node Playwright and BROWSER_EXECUTABLE. No real model or user participants.
"""
import json, os, subprocess, sys, tempfile, threading
from pathlib import Path
from http.server import ThreadingHTTPServer
sys.path[:0]=[str(Path(__file__).resolve().parents[1]),str(Path(__file__).parent)]
from tabulairity.workbench import Workbench, Handler
from test_workbench import Backend


class StudyBackend(Backend):
    def do_POST(self):
        request=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        self.server.requests.append(request)
        text=request['messages'][-1]['content']
        if 'Draft a cden artifact' in text:
            answer={'name':'generated_workflow','network':{'nodes':[
                {'key':'Start','prompt':'recall: ready','persona':'','tokens':1,'fx':'pass'},
                {'key':'output','prompt':'recall: [text]','persona':'','tokens':1,'fx':'pass'}],
                'edges':[{'source':'Start','target':'output','fx':'null'}]},'rationale':'Pass input text through for this deterministic test.'}
        elif text.startswith('Review these extraction'):
            answer={'flags':[],'failure_modes':[],'revisions':[]}
        else:
            answer={'node':'category','prompt':'Classify [text].','persona':'Use supplied evidence.','rationale':'Fixture response.'}
        payload=json.dumps({'id':'fixture','object':'chat.completion','created':1,'model':'mock-model','choices':[{'index':0,'message':{'role':'assistant','content':json.dumps(answer)},'finish_reason':'stop'}],'usage':{'prompt_tokens':20,'completion_tokens':20,'total_tokens':40}}).encode()
        self.send_response(200);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(payload)));self.end_headers();self.wfile.write(payload)


def main():
    with tempfile.TemporaryDirectory(prefix='workbench-study-') as d:
        app=Workbench(Path(d)/'projects')
        servers=[ThreadingHTTPServer(('127.0.0.1',0),Handler),ThreadingHTTPServer(('127.0.0.1',0),StudyBackend)]
        servers[0].app=app;servers[1].requests=[]
        for host in servers:threading.Thread(target=host.serve_forever,daemon=True).start()
        try:
            env={**os.environ,'TABULAIRITY_QA_URL':f'http://127.0.0.1:{servers[0].server_port}','TABULAIRITY_QA_MODEL_URL':f'http://127.0.0.1:{servers[1].server_port}/v1'}
            result=subprocess.run(['node',str(Path(__file__).with_name('usability_study.cjs'))],env=env,timeout=180)
            return result.returncode
        finally:
            for process,paused,stopped in app.processes.values():
                stopped.set();paused.clear();process.join(timeout=5)
                if process.is_alive():process.terminate();process.join(timeout=5)
            for host in servers:host.shutdown();host.server_close()


if __name__=='__main__':raise SystemExit(main())
