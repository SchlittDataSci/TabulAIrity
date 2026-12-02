"""Exercise real LiteLLM/OpenAI serialization against an offline HTTP stub."""
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

os.environ.setdefault('LITELLM_LOCAL_MODEL_COST_MAP', 'True')

import pandas as pd
import pytest
from tabulairity import core


@pytest.fixture
def server(monkeypatch):
    for name in ('HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'http_proxy', 'https_proxy', 'all_proxy'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('NO_PROXY', '127.0.0.1,localhost')
    requests = []
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            requests.append((self.path, payload, self.headers.get('Authorization')))
            if self.path == '/api/chat':
                result = {'model': payload['model'], 'created_at': '2026-10-10T12:00:00Z',
                          'message': {'role': 'assistant', 'content': 'answer'},
                          'done': True, 'done_reason': 'stop',
                          'prompt_eval_count': 2, 'eval_count': 1}
            else:
                result = {'id': 'chatcmpl-stub', 'object': 'chat.completion', 'created': 0,
                          'model': payload['model'],
                          'choices': [{'index': 0, 'finish_reason': 'stop',
                                       'message': {'role': 'assistant', 'content': 'answer'}}],
                          'usage': {'prompt_tokens': 2, 'completion_tokens': 1, 'total_tokens': 3},
                          'sources': [{'source': {'name': 'sentinel-document'}}]}
            data = json.dumps(result).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format, *args):
            pass
    httpd = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f'http://127.0.0.1:{httpd.server_port}', requests
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join()


@pytest.mark.parametrize('route, basePath, expectedModel, extra', [
    ('lm_studio/local-gemma', '/v1', 'local-gemma', {'reasoning_effort': 'none', 'allowed_openai_params': ['reasoning_effort']}),
    ('lm_studio/local-gemma', '/v1', 'local-gemma', {'reasoning_effort': 'medium', 'allowed_openai_params': ['reasoning_effort']}),
    ('openai/proxy-ollama', '/v1', 'proxy-ollama', None),
    ('lm_studio/local-gemma', '/v1', 'local-gemma', {'reasoning_effort': 'low'}),
    ('openai/proxy-lmstudio', '/v1', 'proxy-lmstudio', {'reasoning_effort': 'low'}),
    ('openai/owui-model', '/api', 'owui-model',
     {'files': [{'type': 'collection', 'id': 'knowledge-id'}]}),
])
def test_real_chat_route_body(server, monkeypatch, route, basePath, expectedModel, extra):
    host, requests = server
    monkeypatch.setattr(core, '_modelRoutes', pd.DataFrame([
        {'model': 'test-alias', 'route': route, 'ip': host + basePath}
    ]).set_index('model'))
    monkeypatch.setenv('ROUTE_KEYS', json.dumps({host.split('//')[1]: 'TEST_ROUTE_KEY'}))
    monkeypatch.setenv('TEST_ROUTE_KEY', 'synthetic-test-token')
    assert core.getChatContent([{'role': 'user', 'content': 'hello'}], 20,
                               'test-alias', timeout=1200, extra_params=extra) == 'answer'
    assert len(requests) == 1
    path, payload, authorization = requests[0]
    assert path == basePath + '/chat/completions'
    assert payload['model'] == expectedModel
    assert authorization == 'Bearer synthetic-test-token'
    for key, value in (extra or {}).items():
        if key == 'allowed_openai_params':
            assert key not in payload
        else:
            assert payload[key] == value
    assert 'extra_body' not in payload


def test_owui_prefix_is_only_a_caller_alias(server, monkeypatch):
    host, requests = server
    monkeypatch.setattr(core, '_modelRoutes', pd.DataFrame([
        {'model': 'knowledge-route', 'route': 'openai/workspace-model', 'ip': host + '/api'}
    ]).set_index('model'))
    assert core.getChatContent([], 20, 'owui/knowledge-route',
                              extra_params={'files': [{'type': 'collection', 'id': 'kb'}]}) == 'answer'
    assert requests[0][1]['model'] == 'workspace-model'
    assert requests[0][0] == '/api/chat/completions'


def test_local_csv_controls_real_http_request_after_other_load(server, tmp_path, monkeypatch):
    """Conflicting environment, alternate table and body cannot change CSV routing."""
    host, requests = server
    monkeypatch.chdir(tmp_path)
    for name, value in (('_modelRoutes', None), ('_localModelRoutes', None),
                        ('_localRoutesStamp', None), ('_routeLastUsed', {})):
        monkeypatch.setattr(core, name, value)
    (tmp_path / 'config').mkdir()
    pd.DataFrame([{'model': 'gemma4:26b', 'route': 'lm_studio/csv-model',
                   'ip': host + '/v1', 'key': 'csv-key'}]).to_csv('config/model_routes.csv', index=False)
    pd.DataFrame([{'model': 'gemma4:26b', 'route': 'ollama/alternate',
                   'ip': host + '/unexpected', 'key': 'alternate-key'}]).to_csv('alternate.csv', index=False)
    for name in ('OLLAMA_API_BASE', 'OLLAMA_BASE_URL', 'OLLAMA_HOST', 'LITELLM_URL',
                 'OPENAI_API_BASE', 'LM_STUDIO_API_BASE'):
        monkeypatch.setenv(name, host + '/unexpected')
    core.loadModelRoutes('alternate.csv')
    params = {'model': 'body-override', 'api_base': host + '/unexpected',
              'base_url': host + '/unexpected', 'api_key': 'body-key',
              'custom_llm_provider': 'ollama', 'reasoning_effort': 'none'}
    original = dict(params)
    assert core.getChatContent([{'role': 'user', 'content': 'hello'}], 20,
                               'ollama/gemma4:26b', extra_params=params) == 'answer'
    assert len(requests) == 1
    path, payload, authorization = requests[0]
    assert path == '/v1/chat/completions'
    assert payload['model'] == 'csv-model'
    assert payload['reasoning_effort'] == 'none'
    assert authorization == 'Bearer csv-key'
    assert not {'api_base', 'base_url', 'api_key', 'custom_llm_provider'}.intersection(payload)
    assert params == original
