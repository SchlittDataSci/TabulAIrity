import asyncio
import json
import os
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from pathlib import Path
from types import SimpleNamespace

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from tabulairity import core as tb
from tabulairity import gsheetconnector as gs
from tabulairity.runtime import cache_policy

MARKER = 'SYNTHETIC_PRIVATE_SOURCE_7392'


def graph(nodes, edges=(), name='policy-test'):
    rows = [dict(type='node', fx='pass', prompt='', persona='assistant' if node.get('prompt') else '') | node for node in nodes]
    rows += [dict(type='edge', key=f'{a}-{b}', source=a, target=b, fx='null', prompt='') for a,b in edges]
    frame = pd.DataFrame(rows)
    frame.attrs['name'] = name
    g = tb.buildChatNet(frame)
    g.graph['name'] = name
    return g


def rows():
    if not Path(tb.cacheDatabase).exists():
        return []
    with sqlite3.connect(tb.cacheDatabase) as c:
        return c.execute('SELECT * FROM cache_v2').fetchall()


@pytest.mark.parametrize('read', [False, True])
@pytest.mark.parametrize('write', [False, True])
@pytest.mark.parametrize('hit', [False, True])
def test_four_policies_hits_and_misses(read, write, hit, monkeypatch):
    key = 'operation('+MARKER+')'
    if hit:
        assert tb.cacheSet(tb.getHash(key), key, 'old')
    lookups, stores, executions = [], [], []
    original_get, original_set = tb.cacheGet, tb.cacheSet
    monkeypatch.setattr(tb, 'cacheGet', lambda h: lookups.append(h) or original_get(h))
    monkeypatch.setattr(tb, 'cacheSet', lambda *a: stores.append(a) or original_set(*a))
    result = tb.queryToCache(key, lambda: executions.append(1) or 'new', useCache=read, writeCache=write)
    effective_hit = read and hit
    assert result == ('old' if effective_hit else 'new')
    assert bool(executions) == (not effective_hit)
    assert bool(lookups) == read
    assert bool(stores) == (write and not effective_hit)
    assert MARKER not in str(rows())
    if hit or write:
        assert rows()[0][1] == json.dumps('new' if write and not effective_hit else 'old')


def test_no_connections_import_or_bypass(tmp_path, monkeypatch):
    def forbidden():
        raise AssertionError('disabled cache acquired connection')
    monkeypatch.setattr(tb, 'getConnection', forbidden)
    assert tb.queryToCache(MARKER, lambda: MARKER, useCache=False, writeCache=False) == MARKER
    with tb.cachePolicy(useCache=False, writeCache=False):
        assert tb.cacheGet('x') is None
        assert tb.cacheSet('x', MARKER, MARKER) is False
    code = 'import tabulairity.core as t; print("IMPORTED")'
    p = subprocess.run([sys.executable, '-c', code], cwd=tmp_path, capture_output=True, text=True, check=True)
    assert 'IMPORTED' in p.stdout
    assert not list(tmp_path.glob('*.db'))


def test_digest_only_legacy_isolation_expiry_and_error_logging(capsys):
    with sqlite3.connect(tb.cacheDatabase) as c:
        c.execute('CREATE TABLE cache(hash TEXT PRIMARY KEY, query TEXT NOT NULL, response TEXT, timestamp DATETIME)')
        c.execute('INSERT INTO cache VALUES(?,?,?,CURRENT_TIMESTAMP)',(tb.getHash(MARKER), MARKER,json.dumps('legacy')))
    assert tb.queryToCache(MARKER, lambda: 'safe') == 'safe'
    with sqlite3.connect(tb.cacheDatabase) as c:
        assert {r[1] for r in c.execute('PRAGMA table_info(cache_v2)')} == {'hash','response','timestamp'}
        assert c.execute('SELECT query FROM cache').fetchone()[0] == MARKER
        assert MARKER not in str(c.execute('SELECT * FROM cache_v2').fetchall())
        c.execute("UPDATE cache_v2 SET timestamp = datetime('now','-20 days')")
    assert tb.cacheGet(tb.getHash(MARKER)) is None
    assert tb.purgeOldCache() == 1
    assert MARKER not in capsys.readouterr().out


@pytest.mark.parametrize('cell,expected',[(None,None),('',None),(' ',None),(np.nan,None),(pd.NA,None),(True,True),(False,False),('TRUE',True),(' false ',False)])
def test_cells(cell, expected):
    assert graph([dict(key='Start',cache=cell)]).nodes['Start']['cache'] is expected


@pytest.mark.parametrize('cell',['yes','0','1',0,1,[],{}])
def test_bad_cells(cell):
    with pytest.raises(ValueError,match='policy-test.*Start.*row 0'):
        graph([dict(key='Start',cache=cell)])


def test_missing_column_and_global_refresh(monkeypatch):
    assert graph([dict(key='Start')]).nodes['Start']['cache'] is None
    monkeypatch.setattr(tb,'useCache',False)
    assert tb.queryToCache('refresh',lambda:'new') == 'new'
    assert rows()[0][1] == json.dumps('new')
    with tb.cachePolicy(useCache=True):
        assert tb.queryToCache('refresh',lambda:'wrong') == 'new'


@pytest.mark.parametrize('async_mode',[False,True])
def test_siblings_callable_helpers_and_private_diagnostics(async_mode,monkeypatch,capsys):
    events=[]
    def transport(messages,*args,**kwargs):
        text=messages[-1]['content']
        return MARKER if MARKER in text else 'permitted'
    monkeypatch.setattr(tb,'_getChatContentTransport',transport)
    @tb.parallelFx
    def compare(response,variables):
        # Hidden translation is the critical leakage case: outer result is a verdict.
        assert tb.translateOne(MARKER) == MARKER
        assert tb.queryToCache(MARKER,lambda:MARKER,useCache=True,writeCache=True) == MARKER
        return 'yes'
    g=graph([dict(key='Start'),dict(key='Private',prompt=MARKER,cache=False),dict(key='Public',prompt='approved',cache=True)], [('Start','Private'),('Start','Public')])
    g.nodes['Private']['fx']='compare'
    result=tb.walkChatNet(g,{'compare':compare},verbosity=1,runAsync=async_mode,observer=events.append)
    assert result['success'],result['errors']
    assert result['Private']=='yes'
    assert len(rows())==1
    assert MARKER not in str(rows())
    assert MARKER not in str(events)
    assert MARKER not in capsys.readouterr().out
    assert cache_policy.get() is None


@pytest.mark.parametrize('read,write',[(False,True),(True,False),(False,False)])
def test_walk_inherits_independent_switches(read,write,monkeypatch):
    monkeypatch.setattr(tb,'_getChatContentTransport',lambda *a,**k:'safe')
    g=graph([dict(key='Start',prompt='approved',cache=True)])
    lookups=[]
    original=tb.cacheGet
    monkeypatch.setattr(tb,'cacheGet',lambda key:lookups.append(key) or original(key))
    result=tb.walkChatNet(g,verbosity=0,useCache=read,writeCache=write)
    assert result['success']
    assert bool(lookups)==read
    assert bool(rows())==write


@pytest.mark.parametrize('nested_kind',['callable_sync','callable_async','iterable','merged','start_view','serialized'])
def test_nested_policy_propagation(nested_kind,monkeypatch):
    monkeypatch.setattr(tb,'_getChatContentTransport',lambda *a,**k: MARKER)
    child=graph([dict(key='Start',prompt=MARKER,cache=True)])
    parent=graph([dict(key='Start',cache=False)])
    if nested_kind=='callable_sync':
        def nested(response,variables):
            return tb.walkChatNet(child,verbosity=0,useCache=True,writeCache=True)['Start']
        parent.nodes['Start']['fx']='nested'
        fx={'nested':nested}
    elif nested_kind=='callable_async':
        async def nested(response,variables):
            return (await tb.walkChatNetAsync(child,verbosity=0,useCache=True,writeCache=True))['Start']
        parent.nodes['Start']['fx']='nested';fx={'nested':nested}
    elif nested_kind=='iterable':
        parent.nodes['Start'].update(prompt='recall: [1, 2]',fx='expandIterable',fx_params={'chatNet':'child','concurrency':2})
        parent.graph['chatNets']={'child':child};fx={}
    elif nested_kind=='merged':
        parent=tb.nestChatNets(parent,child,'Start');fx={}
    elif nested_kind=='start_view':
        parent=parent.subgraph(['Start']).copy();parent.nodes['Start']['prompt']=MARKER;fx={}
    else:
        parent.nodes['Start']['prompt']=MARKER
        parent=nx.node_link_graph(nx.node_link_data(parent));fx={}
    result=tb.walkChatNet(parent,fx,verbosity=0,runAsync=True,numWorkers=4)
    assert result['success'], result['errors']
    assert not rows()


def test_mixed_concurrent_walks(monkeypatch):
    monkeypatch.setattr(tb,'_getChatContentTransport',lambda *a,**k:MARKER if MARKER in str(a) else 'safe')
    private=graph([dict(key='Start',prompt=MARKER,cache=False)])
    public=graph([dict(key='Start',prompt='approved',cache=True)])
    async def run():
        return await asyncio.gather(*[tb.walkChatNetAsync(private if i%2 else public,verbosity=0) for i in range(20)])
    results=asyncio.run(run())
    assert all(r['success'] for r in results),results
    assert MARKER not in str(rows())
    assert len(rows())==1


def test_private_error_and_invalid_response(monkeypatch,capsys):
    def fail(*a,**k): raise RuntimeError(MARKER)
    monkeypatch.setattr(tb,'_getChatContentTransport',fail)
    events=[]
    result=tb.walkChatNet(graph([dict(key='Start',prompt=MARKER,cache=False)]),observer=events.append)
    assert not result['success']
    assert MARKER not in str(result['errors'])+str(events)+capsys.readouterr().out
    assert not rows()
    assert tb.queryToCache(MARKER,lambda:MARKER+'<unused56>') is None
    assert MARKER not in capsys.readouterr().out
    assert not rows()


def test_provider_payload_and_identity(monkeypatch):
    payloads=[]
    monkeypatch.setattr(tb,'getModelRoute',lambda model: ('openai/test','http://unused','dummy'))
    monkeypatch.setattr(tb,'completion',lambda **kw:payloads.append(kw) or SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='safe'))]))
    params={'writeCache':False,'useCache':False,'cache':False,'respect_robots_txt':False,'reasoning_effort':'none'}
    assert tb.askChatQuestion('approved','assistant',extra_params=params,useCache=False,writeCache=False)=='safe'
    assert not {'writeCache','useCache','cache','respect_robots_txt'} & payloads[0].get('extra_body',{}).keys()
    assert not rows()


def test_ingestion_three_steps_and_downstream_restart(monkeypatch,tmp_path):
    monkeypatch.setattr(tb,'_getChatContentTransport',lambda *a,**k:'approved summary' if 'approve' in str(a) else MARKER)
    ingestion=graph([dict(key='Start',prompt=MARKER,cache=False),dict(key='Draft',prompt='draft [Start]',cache=False),dict(key='Check',prompt='approve [Draft]',cache=False)],[('Start','Draft'),('Draft','Check')])
    result=tb.walkChatNet(ingestion,verbosity=0)
    assert result['success'] and result['Check']=='approved summary'
    assert not rows()
    approved=graph([dict(key='Start',prompt='summarise [approved]',cache=True)])
    result=tb.walkChatNet(approved,varStore={'approved':result['Check']},verbosity=0)
    assert result['success']
    assert len(rows())==1 and MARKER not in str(rows())
    code='''import tabulairity.core as t
import pandas as pd
t.cacheConfig['backend']='sqlite'
t.cacheDatabase=DB

def fail(*a,**k): raise AssertionError('restart did not hit cache')
t._getChatContentTransport=fail
g=t.buildChatNet(pd.DataFrame([dict(type='node',key='Start',fx='pass',persona='assistant',prompt='summarise [approved]',cache=True)]))
r=t.walkChatNet(g,varStore={'approved':'approved summary'},verbosity=0)
assert r['success'],r['errors']
'''.replace('DB',repr(tb.cacheDatabase))
    subprocess.run([sys.executable,'-c',code],check=True,capture_output=True,text=True)


def test_galerts_executor_context(monkeypatch):
    monkeypatch.setattr(tb,'getLanguage',lambda s:'fr')
    monkeypatch.setattr(tb,'_getChatContentTransport',lambda *a,**k:MARKER)
    with tb.cachePolicy(useCache=False,writeCache=False):
        result=gs._translateAlertColumns(pd.DataFrame({'title':[MARKER], 'summary':[MARKER]}))
    assert result.title_translated[0]==MARKER
    assert not rows()


def test_visualization_does_not_retain_private_graph_or_events(monkeypatch):
    from tabulairity import visualization as viz
    monkeypatch.setattr(tb,'_viz_enabled',True)
    monkeypatch.setattr(viz,'_viz_enabled',True)
    monkeypatch.setattr(viz,'_event_log',[])
    monkeypatch.setattr(viz,'_topology_events',{})
    monkeypatch.setattr(tb,'_getChatContentTransport',lambda *a,**k:MARKER)
    g=graph([dict(key='Start',prompt=MARKER,cache=False)])
    result=tb.walkChatNet(g,verbosity=0)
    assert result['success']
    assert MARKER not in str(viz._event_log)+str(viz._topology_events)
    with tb.cachePolicy(useCache=False,writeCache=False):
        viz.viz_emit('custom',{'prompt':MARKER})
    assert MARKER not in str(viz._event_log)


def test_workbench_cache_false_does_not_remove_snapshot_feature(tmp_path):
    from tabulairity.workbench import snapshot_project
    project=tmp_path/'project';project.mkdir()
    (project/'project.json').write_text(json.dumps({'nets':{'ingest':{'nodes':[{'key':'Start','cache':False}]}}}))
    (project/'inputs').mkdir();(project/'inputs'/'raw.txt').write_text(MARKER)
    target=tmp_path/'run'
    snapshot_project(project,target)
    assert (target/'snapshot/inputs/raw.txt').read_text()==MARKER


def test_no_suppression_of_explicit_pipeline_write(monkeypatch):
    saved=[]
    monkeypatch.setattr(tb,'_getChatContentTransport',lambda *a,**k:'approved summary')
    def publish(response,variables):
        saved.append({'approved_summary':response}) # Explicit external write belongs to pipeline.
        return response
    g=graph([dict(key='Start',prompt=MARKER,cache=False)])
    g.nodes['Start']['fx']='publish'
    result=tb.walkChatNet(g,{'publish':publish},verbosity=0)
    assert result['success'] and saved==[{'approved_summary':'approved summary'}]
    assert not rows()


@pytest.mark.parametrize('read',[True,False])
@pytest.mark.parametrize('write',[True,False])
def test_errors_and_tolerant_retries_preserve_policy(read,write):
    attempts=[]
    def operation():
        attempts.append(1)
        if len(attempts)<2:raise RuntimeError(MARKER)
        return 'safe'
    with pytest.raises(RuntimeError,match=MARKER):
        tb.queryToCache(MARKER,operation,useCache=read,writeCache=write)
    assert len(attempts)==1
    attempts.clear()
    assert tb.queryToCache(MARKER,operation,tolerant=True,useCache=read,writeCache=write)=='safe'
    assert len(attempts)==2
    assert bool(rows())==write


def test_workbench_graph_roundtrip_preserves_welded_scope(monkeypatch):
    from tabulairity.workbench import graph_from_network, network_from_graph
    monkeypatch.setattr(tb,'_getChatContentTransport',lambda *a,**k:MARKER)
    parent=graph([dict(key='Start',cache=False)])
    child=graph([dict(key='Start',prompt=MARKER,cache=True)])
    welded=tb.nestChatNets(parent,child,'Start')
    # The workbench serializer itself is useful outside its durable run recorder.
    rebuilt=graph_from_network(network_from_graph(welded))
    assert rebuilt.nodes['Start_Start']['_cache_parents']==('Start',)
    result=tb.walkChatNet(rebuilt,verbosity=0)
    assert result['success'] and not rows()


def test_workbench_recording_is_independent_of_cache_policy(tmp_path):
    from tabulairity.workbench import snapshot_project
    project=tmp_path/'project';project.mkdir()
    (project/'project.json').write_text(json.dumps({'nets':{}}))
    with tb.cachePolicy(writeCache=False):
        snapshot_project(project,tmp_path/'run')
    assert (tmp_path/'run/snapshot/project.json').exists()
