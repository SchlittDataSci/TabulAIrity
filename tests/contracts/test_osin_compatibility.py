"""Recovered OSIN contracts tested against the installed package."""
import ast
import inspect
import os
import json
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import pandas as pd
import pytest
import requests
from urllib.parse import urlsplit
from tabulairity import core as tb,scrapertools as st


def path_namespace():
    source=Path(inspect.getfile(tb)).read_text()
    names={'_parseEnvLines','prepEnvironment','_readModelRoutes','_refreshLocalModelRoutes','loadModelRoutes','getModelRoute'}
    nodes=[n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name in names]
    ns=dict(os=os,pd=pd,json=json,urlsplit=urlsplit,config={},_modelRoutes=None,_localModelRoutes=None,
        _localRoutesStamp=None,_routeLastUsed={},_routeSequence=0,_routeLock=threading.Lock())
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'<installed explicit path functions>','exec'),ns)
    return ns


def test_explicit_paths_override_working_directory_files_and_hot_reload(tmp_path,monkeypatch):
    wd=tmp_path/'unrelated';wd.mkdir();(wd/'config').mkdir();monkeypatch.chdir(wd)
    selected=tmp_path/'selected';selected.mkdir()
    (wd/'config/environment_args.txt').write_text('OSIN_TEST_MARKER = wrong\n')
    (selected/'environment_args.txt').write_text('OSIN_TEST_MARKER = selected\n')
    (selected/'config.txt').write_text('g_service_json_path = wrong.json\n')
    primary=selected/'routes.csv';extra=selected/'extra.csv'
    primary.write_text('model,route,ip\na,selected,http://localhost:1111/v1\n')
    extra.write_text('model,route,ip\na,wrong,http://localhost:2222/v1\nb,additional,http://localhost:2222/v1\n')
    monkeypatch.setenv('TABULAIRITY_ENV_ARGS_PATH',str(selected/'environment_args.txt'))
    monkeypatch.setenv('TABULAIRITY_CONFIG_PATH',str(selected/'config.txt'))
    monkeypatch.setenv('TABULAIRITY_SERVICE_ACCOUNT_PATH',str(selected/'service.json'))
    monkeypatch.setenv('TABULAIRITY_MODEL_ROUTES_PATH',str(primary))
    ns=path_namespace();ns['prepEnvironment']();ns['loadModelRoutes'](str(extra))
    assert os.environ['OSIN_TEST_MARKER']=='selected'
    assert ns['config']['g_service_json_path']==str(selected/'service.json')
    assert ns['getModelRoute']('a')[:2]==('selected','http://localhost:1111/v1')
    assert ns['getModelRoute']('b')[0]=='additional'
    primary.write_text('model,route,ip\na,reloaded,http://localhost:3333/v1\n')
    assert ns['getModelRoute']('a')[:2]==('reloaded','http://localhost:3333/v1')


def test_sqlite_path_override_and_legacy_default(tmp_path,monkeypatch):
    tree=ast.parse(Path(inspect.getfile(tb)).read_text())
    value=next(n.value for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='cacheDatabase' for t in n.targets))
    expression=compile(ast.Expression(value),'<sqlite path>','eval')
    monkeypatch.setenv('TABULAIRITY_SQLITE_CACHE_PATH',str(tmp_path/'chosen.db'))
    assert eval(expression,{'os':os})==str(tmp_path/'chosen.db')
    monkeypatch.delenv('TABULAIRITY_SQLITE_CACHE_PATH')
    assert eval(expression,{'os':os})=='TabulAIrityCache.db'


class Response(requests.Response):
    def __init__(self,chunks,headers=None,status=200):
        super().__init__();self.status_code=status;self.url='https://source.test/article';self.encoding='utf-8'
        self.headers.update(headers or {});self.chunks=chunks;self.yielded=0;self.text_reads=0;self.was_closed=False
    def iter_content(self,chunk_size=1,**kwargs):
        for chunk in self.chunks:self.yielded+=1;yield chunk
    @property
    def text(self):self.text_reads+=1;return super().text
    def close(self):self.was_closed=True


@pytest.fixture
def guarded(monkeypatch):
    st._robots_cache.clear();st._not_before.clear();st._policy_delays.clear()
    monkeypatch.setattr(st,'sleep',lambda _:None)
    def install(response):
        get=Mock(return_value=response);monkeypatch.setattr(st.requests,'get',get);return get
    return install


@pytest.mark.parametrize('chunks,headers,yielded',[
    ([b'never read'],{'Content-Type':'application/pdf'},0),
    ([b'never read'],{'Content-Length':'99999'},0),
    ([b'\xef\xbb\xbf \n%',b'PDF-',b'never read'],{'Content-Type':'text/html'},2),
    ([b'PK\x03\x04zip'],{},1),
    ([b'\x89PNG\r\n\x1a\n'],{},1),
    ([b'a\x00binary'],{},1),
    ([b'\x01'*16],{},1),
    ([b'x'*513,b'x'*512,b'never read'],{'Content-Length':'2'},2),
])
def test_public_guard_rejects_before_decoding_and_closes(chunks,headers,yielded,guarded):
    response=Response(chunks,headers);get=guarded(response)
    assert st.scrapePageText(response.url,maxDownloadBytes=1024,respect_robots_txt=False)==''
    assert response.yielded==yielded and response.text_reads==0 and response.was_closed
    assert get.call_args.kwargs['stream'] is True


@pytest.mark.parametrize('encoding',['utf-8','utf-16'])
def test_guard_preserves_unicode_prose(encoding,guarded):
    prose='Cas suspects: 2 ou 3; décès inconnu. '*30
    body=('<html><body><p>'+prose+'</p></body></html>').encode(encoding)
    response=Response([body],{'Content-Type':'text/html; charset='+encoding});response.encoding=encoding
    guarded(response)
    assert 'décès inconnu' in st.scrapePageText(response.url,maxDownloadBytes=len(body),respect_robots_txt=False)
    assert response.was_closed and response.text_reads==0


def test_response_callbacks_gate_redirect_before_contact(guarded,monkeypatch):
    contacted=[]
    def get(url,**kwargs):
        contacted.append(url);r=Response([],{'Location':'https://blocked.test/x'},302);r.url=url;return r
    monkeypatch.setattr(st.requests,'get',get)
    def before(url):
        if 'blocked.test' in url:raise PermissionError('excluded')
    with pytest.raises(PermissionError):st.fetchPage('https://source.test/go',respect_robots_txt=False,maxDownloadBytes=1024,before_request=before)
    assert contacted==['https://source.test/go']


@pytest.mark.parametrize('finish',['length','max_tokens','max_output_tokens','content_filter'])
def test_incomplete_output_rejected_without_cache_or_provider_control_leak(finish,monkeypatch):
    completion=Mock(return_value=SimpleNamespace(choices=[SimpleNamespace(finish_reason=finish,message=SimpleNamespace(content='SOURCE_ONLY_MARKER'))]))
    monkeypatch.setattr(tb,'completion',completion)
    monkeypatch.setattr(tb,'getModelRoute',lambda _:('openai/local','http://local/v1','dummy'))
    monkeypatch.setattr(tb,'cacheGet',lambda *_:pytest.fail('cache read during bypass'))
    monkeypatch.setattr(tb,'cacheSet',lambda *_:pytest.fail('cache write during bypass'))
    with pytest.raises(ValueError,match='incomplete content'):
        tb.askChatQuestion('source','translate',model='alias',tokens=55,timeout=17,
            extra_params={'require_complete':True,'max_retries':0,'reasoning_effort':'none'},useCache=False,writeCache=False)
    kwargs=completion.call_args.kwargs
    assert kwargs['timeout']==17 and kwargs['max_retries']==0 and kwargs['reasoning_effort']=='none'
    assert 'require_complete' not in kwargs and 'require_complete' not in kwargs.get('extra_body',{})


def test_default_transport_behaviour_is_unchanged(monkeypatch):
    completion=Mock(return_value=SimpleNamespace(choices=[SimpleNamespace(finish_reason='length',message=SimpleNamespace(content='partial'))]))
    monkeypatch.setattr(tb,'completion',completion);monkeypatch.setattr(tb,'getModelRoute',lambda _:('openai/local','http://local/v1','dummy'))
    assert tb.getChatContent([],17,'alias',useCache=False,writeCache=False)=='partial'
    assert 'max_retries' not in completion.call_args.kwargs


def test_complete_output_rule_reaches_an_ingestion_walk(monkeypatch):
    completion=Mock(return_value=SimpleNamespace(choices=[SimpleNamespace(finish_reason='length',message=SimpleNamespace(content='SOURCE_ONLY_MARKER'))]))
    monkeypatch.setattr(tb,'completion',completion);monkeypatch.setattr(tb,'getModelRoute',lambda _:('openai/local','http://local/v1','dummy'))
    graph=tb.buildChatNet(pd.DataFrame([
        dict(type='node',key='Start',fx='pass',persona='Translate.',prompt='[source]',tokens=20,model='alias',
             cache=False,extra_params=json.dumps({'require_complete':True,'max_retries':0}))]),show=False)
    result=tb.walkChatNet(graph,varStore={'source':'SOURCE_ONLY_MARKER'},verbosity=0,useCache=False,writeCache=False,tolerant=True)
    assert not result.get('success') or result.get('errors')
    assert completion.call_count==1
    assert 'Start' not in result or not result['Start']
