"""Behavioural compatibility checks beyond the supplied repair tests."""
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
from tabulairity import core as tb, scrapertools as st
from test_osin_compatibility import Response


def test_real_import_selects_paths_and_reloads_routes(tmp_path):
    selected=tmp_path/'selected';selected.mkdir()
    unrelated=tmp_path/'unrelated';(unrelated/'config').mkdir(parents=True)
    (selected/'env.txt').write_text('TABULAIRITY_REPAIR_PROBE = selected\n')
    (unrelated/'config/environment_args.txt').write_text('TABULAIRITY_REPAIR_PROBE = wrong\n')
    (selected/'config.txt').write_text('g_service_json_path = wrong.json\n')
    primary=selected/'routes.csv'
    primary.write_text('model,route,ip\na,selected,http://localhost:1111/v1\n')
    extra=selected/'extra.csv';extra.write_text('model,route,ip\na,wrong,http://localhost:2222/v1\nb,additional,http://localhost:2222/v1\n')
    env=dict(os.environ,TABULAIRITY_ENV_ARGS_PATH=str(selected/'env.txt'),TABULAIRITY_CONFIG_PATH=str(selected/'config.txt'),TABULAIRITY_SERVICE_ACCOUNT_PATH=str(selected/'service.json'),TABULAIRITY_MODEL_ROUTES_PATH=str(primary),TABULAIRITY_SQLITE_CACHE_PATH=str(selected/'cache.db'))
    code='''import json,os
from pathlib import Path
from tabulairity import core as t
assert os.environ['TABULAIRITY_REPAIR_PROBE']=='selected'
assert t.config['g_service_json_path']==os.environ['TABULAIRITY_SERVICE_ACCOUNT_PATH']
assert t.cacheDatabase==os.environ['TABULAIRITY_SQLITE_CACHE_PATH']
assert not Path(t.cacheDatabase).exists()
assert t.getModelRoute('a')[:2]==('selected','http://localhost:1111/v1')
t.loadModelRoutes(EXTRA)
assert t.getModelRoute('b')[0]=='additional'
Path(os.environ['TABULAIRITY_MODEL_ROUTES_PATH']).write_text('model,route,ip\\na,reloaded,http://localhost:3333/v1\\n')
assert t.getModelRoute('a')[:2]==('reloaded','http://localhost:3333/v1')
print('IMPORT_CONTRACT_OK')
'''.replace('EXTRA',repr(str(extra)))
    p=subprocess.run([sys.executable,'-c',code],env=env,cwd=unrelated,text=True,capture_output=True)
    assert p.returncode==0,p.stderr
    assert 'IMPORT_CONTRACT_OK' in p.stdout


def test_real_import_preserves_relative_defaults(tmp_path):
    env={k:v for k,v in os.environ.items() if not k.startswith('TABULAIRITY_')}
    (tmp_path/'config').mkdir()
    (tmp_path/'config/environment_args.txt').write_text('TABULAIRITY_REPAIR_PROBE = relative\n')
    code="from tabulairity import core as t; import os; assert t.cacheDatabase=='TabulAIrityCache.db'; assert os.environ['TABULAIRITY_REPAIR_PROBE']=='relative'"
    p=subprocess.run([sys.executable,'-c',code],cwd=tmp_path,env=env,capture_output=True,text=True)
    assert p.returncode==0,p.stderr
    assert not (tmp_path/'TabulAIrityCache.db').exists()


def test_callback_failure_closes_response(monkeypatch):
    r=Response([b'ok'])
    st._not_before.clear()
    monkeypatch.setattr(st,'sleep',lambda _:None)
    monkeypatch.setattr(st.requests,'get',lambda *a,**k:r)
    def fail(response): raise RuntimeError('callback failed')
    with pytest.raises(RuntimeError,match='callback failed'):
        st.fetchPage(r.url,respect_robots_txt=False,after_response=fail)
    assert r.was_closed


@pytest.mark.parametrize('rules,expected',[
    ('User-agent: *\nCrawl-delay: 8',8),
    ('User-agent: *\nRequest-rate: 2/30',15),
])
def test_policy_pacing_survives_override(monkeypatch,rules,expected):
    st._robots_cache.clear();st._not_before.clear();st._policy_delays.clear()
    waits=[]
    monkeypatch.setattr(st,'sleep',waits.append)
    def get(url,**kwargs):
        r=Response([rules.encode()] if url.endswith('robots.txt') else [b'ok'])
        r.url=url
        return r
    monkeypatch.setattr(st.requests,'get',get)
    r=st.fetchPage('https://pace.test/a');r.close()
    assert st._policy_delays['https://pace.test']==expected
    r=st.fetchPage('https://pace.test/b',respect_robots_txt=False);r.close()
    assert any(w>expected-1 for w in waits)


def test_long_cooldown_preserves_existing_wait_semantics(monkeypatch):
    st._not_before.clear();st._policy_delays.clear()
    monkeypatch.setattr(st,'monotonic',lambda:100)
    waits=[];monkeypatch.setattr(st,'sleep',waits.append)
    st._not_before['https://cool.test']=220
    monkeypatch.setattr(st.requests,'get',lambda *a,**k:Response([b'ok']))
    r=st.fetchPage('https://cool.test/a',respect_robots_txt=False);r.close()
    assert waits[0]==120


def test_stricter_completion_does_not_replay_partial_cache(monkeypatch):
    calls=[]
    monkeypatch.setattr(tb,'getModelRoute',lambda _:('openai/local','http://local/v1','dummy'))
    def completion(**kw):
        calls.append(kw)
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason='length',message=SimpleNamespace(content='partial'))])
    monkeypatch.setattr(tb,'completion',completion)
    assert tb.askChatQuestion('prompt','persona')=='partial'
    with pytest.raises(ValueError,match='incomplete'):
        tb.askChatQuestion('prompt','persona',require_complete=True)
    assert len(calls)==2
    for kwargs in [{'require_complete':'false'},{'max_retries':-1},{'max_retries':True}]:
        with pytest.raises(ValueError):tb.askChatQuestion('prompt','persona',**kwargs)
    assert len(calls)==2


def test_existing_public_parameters_are_preserved():
    import importlib
    import inspect
    contracts=json.loads(Path(__file__).with_name('public_api_contract.json').read_text())
    for qualified,contract in contracts.items():
        module,name=qualified.split('.')
        fn=getattr(importlib.import_module('tabulairity.'+module),name)
        signature=inspect.signature(fn)
        positional=[p.name for p in signature.parameters.values() if p.kind in (p.POSITIONAL_ONLY,p.POSITIONAL_OR_KEYWORD)]
        assert positional[:len(contract['positional'])]==contract['positional'],qualified
        assert set(contract['keyword_only'])<=signature.parameters.keys(),qualified
