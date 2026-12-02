"""Early expansion must preserve inherited data, gates and failure envelopes."""
import ast
from collections import Counter
from copy import deepcopy
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import pandas as pd
import pytest

from tabulairity import core as tb
from test_nested_throughput import graph


def load_pipeline():
    # Exercise the delivered adapters without importing private production DB,
    # publishing and Google Sheet modules or running the pipeline entrypoint.
    path = Path(__file__).parent / 'fixtures' / 'legacy_pathogen_pipeline.py'
    names = {'_strict_list', '_location_items', '_hosts_allowed', '_nested_fx',
             '_bind_item', '_append_expansion', 'buildNestedPathogenNets',
             '_nested_errors', '_host_result_rows', '_extract_nested_article'}
    tree = ast.parse(path.read_text())
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    import json
    audit = SimpleNamespace(record=lambda *a, **k: None,
                            walk_chat_net=lambda module, net, **kw: module.walkChatNet(
                                net, **{k:v for k,v in kw.items() if not k.startswith('audit_')}))
    scope = dict(tb=tb, pd=pd, deepcopy=deepcopy, NESTED_WORKERS=12,
                 cleanList=json.loads, applyReplacers=lambda v,r:v,
                 locationReplacers={}, _location_key=lambda v:str(v).casefold(),
                 _looks_like_extraction_error=lambda v:not v or str(v).startswith('ERROR'),
                 getCountryName=lambda v:v, au=audit,
                 _model_input_row=lambda row,*a:dict(row),
                 _reduced_context_limit=lambda *a:None,
                 _country_candidate=lambda v:None,
                 _print_extraction_trace=lambda *a:None)
    exec(compile(tree, str(path), 'exec'), scope)
    return SimpleNamespace(**scope)


def pipeline_nets():
    top = graph({'Start': {'prompt':'gate', 'fx':'getYN'},
                 'extract_content': {'prompt':'content'},
                 'extract_locations': {'prompt':'places [extract_content]'},
                 'compounding_factors': {'prompt':'annotation [extract_content]', 'fx':'cleanList'}},
                [('Start','extract_content'), ('extract_content','extract_locations'),
                 ('extract_content','compounding_factors')])
    top['Start']['extract_content'][0]['fx']='isYes'
    loc = graph({'Start': {}, 'sublocation_text': {'prompt':'text [location]'},
                 'species_affected': {'prompt':'species [sublocation_text]'},
                 'extract_country': {'prompt':'country [sublocation_text]'},
                 'score_excerpt': {'prompt':'score [sublocation_text]'}},
                [('Start','sublocation_text'), ('sublocation_text','species_affected'),
                 ('sublocation_text','extract_country'), ('sublocation_text','score_excerpt')])
    host = graph({'Start': {'prompt':'host gate [host_species]', 'fx':'getYN'},
                  'impact': {'prompt':'impact [host_species] [sublocation_text]'}},
                 [('Start','impact')])
    host['Start']['impact'][0]['fx']='isYes'
    return top, loc, host


class PipelineEndpoint:
    def __init__(self, failure=None, gate='yes'):
        self.failure, self.gate = failure, gate
        self.requests = Counter()
        self.events = []
        self.lock = threading.Lock()
    def __call__(self, prompt, persona, **kw):
        with self.lock:
            self.requests[(prompt, persona, repr(sorted(kw.items())))] += 1
            self.events.append(('start',prompt,time.monotonic()))
        try:
            time.sleep(.09 if prompt.startswith(('annotation','score')) else .003)
            if self.failure and prompt.startswith(self.failure):
                raise ValueError('test failure')
            if prompt=='gate': return self.gate
            if prompt.startswith('host gate'): return 'yes'
            if prompt.startswith('places'): return '["A", "B"]'
            if prompt.startswith('species'): return '["humans", "birds"]'
            if prompt.startswith('annotation'): return '["risk"]'
            return prompt
        finally:
            with self.lock: self.events.append(('end',prompt,time.monotonic()))


def conservative(net):
    net = deepcopy(net)
    for node, data in net.nodes(data=True):
        if data.get('fx')=='expandIterable':
            data['fx_params'].pop('inherit_parent',None)
            data['fx_params']['chatNet'] = conservative(data['fx_params']['chatNet'])
            net.graph.setdefault('forced_dependencies',[]).extend(
                (n,node) for n in net if n!=node)
    return net


@pytest.mark.parametrize('failure',[None,'annotation','score','impact','species'])
def test_pipeline_exact_rows_requests_and_retry_parity(monkeypatch, failure):
    pipeline=load_pipeline()
    net, fallback=pipeline.buildNestedPathogenNets(*pipeline_nets())
    reports=[]
    for root in (conservative(net),net):
        endpoint=PipelineEndpoint(failure)
        monkeypatch.setattr(tb,'askChatQuestion',endpoint)
        rows, complete=pipeline._extract_nested_article(
            {'text_en':'article','url':'synthetic'}, SimpleNamespace(name='test',virus='test'),
            (root,fallback),24000)
        reports.append((rows,complete,endpoint))
    assert reports[0][:2]==reports[1][:2]
    assert reports[0][2].requests==reports[1][2].requests
    assert reports[1][1] == (failure is None)
    if failure not in ('impact','species'):
        assert len(reports[1][0])==4
        if failure!='annotation':
            assert all(r['compounding_factors']==['risk'] for r in reports[1][0])
        if failure!='score':
            assert all('score_excerpt' in r for r in reports[1][0])
    if failure is None:
        events=reports[1][2].events
        first_host=min(t for phase,p,t in events if phase=='start' and p.startswith('host gate'))
        last_annotation=max(t for phase,p,t in events if phase=='end' and p.startswith('annotation'))
        assert first_host < last_annotation
        old_events=reports[0][2].events
        assert min(t for phase,p,t in old_events if phase=='start' and p.startswith('host gate')) > max(
            t for phase,p,t in old_events if phase=='end' and p.startswith('annotation'))


def test_pipeline_rejected_gate_never_starts_expansion(monkeypatch):
    pipeline=load_pipeline()
    endpoint=PipelineEndpoint(gate='no')
    monkeypatch.setattr(tb,'askChatQuestion',endpoint)
    net,_=pipeline.buildNestedPathogenNets(*pipeline_nets())
    result=tb.walkChatNet(net,fxStore=pipeline._nested_fx(),runAsync=True,numWorkers=12,verbosity=0)
    assert result['success'] and 'location_rows' not in result
    assert len(endpoint.requests)==1


def joined_graph(child, **params):
    return graph({'Start':{},'late':{'prompt':'late'},
                  'rows':{'prompt':'recall: [1,2]', 'fx':'expandIterable',
                          'fx_params':{'chatNet':child, 'inherit_parent':'join',**params}}},
                 [('Start','late'),('late','rows')])


def test_child_reads_inherited_node_before_dispatch(monkeypatch):
    calls=[]
    monkeypatch.setattr(tb,'askChatQuestion',lambda prompt,*a,**k:calls.append(prompt) or prompt)
    child=graph({'Start':{'prompt':'child [late] [rows_item]'}})
    root=joined_graph(child)
    overlay=tb.buildChatNetDependencies(root)
    assert 'data' in overlay['late']['rows']['kinds']
    result=tb.walkChatNet(root,runAsync=True,numWorkers=4,verbosity=0)
    assert result['success'] and all(r['Start'].startswith('child late') for r in result['rows'])


def test_default_snapshot_still_waits_for_all_ancestors():
    child=graph({'Start':{}})
    root=joined_graph(child)
    root.nodes['rows']['fx_params'].pop('inherit_parent')
    assert 'order' in tb.buildChatNetDependencies(root)['late']['rows']['kinds']


@pytest.mark.parametrize('unsafe',['dynamic','opaque','writer','projection','consumer','override'])
def test_unsafe_join_rejected(unsafe):
    child=graph({'Start':{}})
    root=joined_graph(child)
    if unsafe=='dynamic': child.nodes['Start']['prompt']='recall: [[field]]'
    if unsafe=='opaque': child.nodes['Start']['fx']='unknown'
    if unsafe=='writer': root.nodes['late']['fx']='mergeJson'
    if unsafe=='projection': root.nodes['rows']['fx_params']['output_keys']=['Start']
    if unsafe=='consumer': root.add_edge('rows','late',fx='null')
    if unsafe=='override': root.nodes['rows']['fx_params']['fxStore']={'pass':lambda *a:None}
    with pytest.raises(ValueError,match='inherit_parent=join'):
        tb.walkChatNet(root,runAsync=True,numWorkers=4,verbosity=0)


def test_child_scopes_shadow_late_parent_and_keep_diagnostics(monkeypatch):
    child=graph({'Start':{}, 'late':{'prompt':'recall: child'}},[('Start','late')])
    root=joined_graph(child)
    monkeypatch.setattr(tb,'askChatQuestion',lambda *a,**k:'parent')
    result=tb.walkChatNet(root,runAsync=True,numWorkers=4,verbosity=0)
    assert result['late']=='parent'
    assert all(r['late']=='child' and r['success'] and not r['errors'] for r in result['rows'])


def test_pruned_child_key_is_not_resurrected_by_parent_join(monkeypatch):
    child=graph({'Start':{'prompt':'recall: no'}, 'late':{}},[('Start','late')])
    child['Start']['late'][0]['fx']='isYes'
    monkeypatch.setattr(tb,'askChatQuestion',lambda *a,**k:'parent')
    result=tb.walkChatNet(joined_graph(child),runAsync=True,numWorkers=4,verbosity=0)
    assert result['late']=='parent'
    assert all('late' not in row for row in result['rows'])


@pytest.mark.parametrize('policy',['drop','keep','raise'])
def test_joined_expansion_keeps_failure_policy(monkeypatch,policy):
    child=graph({'Start':{'prompt':'bad [rows_item]'}})
    def endpoint(prompt,*a,**kw):
        if prompt.startswith('bad 2'):raise ValueError('child failed')
        return prompt
    monkeypatch.setattr(tb,'askChatQuestion',endpoint)
    result=tb.walkChatNet(joined_graph(child,on_error=policy,concurrency=2),
                          runAsync=True,numWorkers=4,tolerant=True,verbosity=0)
    assert result['rows_expansion_errors'][0]['item']==2
    if policy=='raise':
        assert not result['success'] and 'rows' not in result
    else:
        assert result['success']
        assert len(result['rows']) == (2 if policy=='keep' else 1)
        assert all(row['late']=='late' for row in result['rows'])
        if policy=='keep':
            assert result['rows'][1]['success'] is False
            assert result['rows'][1]['errors']


def test_failed_required_parent_prevents_child_calls(monkeypatch):
    calls=[]
    def endpoint(prompt,*a,**kw):
        calls.append(prompt)
        raise ValueError('required input failed')
    monkeypatch.setattr(tb,'askChatQuestion',endpoint)
    child=graph({'Start':{'prompt':'child [late]'}})
    result=tb.walkChatNet(joined_graph(child),runAsync=True,numWorkers=4,tolerant=True,verbosity=0)
    assert not result['success'] and 'rows' not in result and calls==['late']


def test_country_fallback_keeps_rows_and_parent_annotations(monkeypatch):
    pipeline=load_pipeline()
    pipeline._extract_nested_article.__globals__['_country_candidate']=lambda v:'Nation' if v else None
    net,fallback=pipeline.buildNestedPathogenNets(*pipeline_nets())
    reports=[]
    for root in (conservative(net),net):
        endpoint=PipelineEndpoint()
        monkeypatch.setattr(tb,'askChatQuestion',endpoint)
        rows,complete=pipeline._extract_nested_article(
            {'text_en':'article','url':'synthetic'},SimpleNamespace(name='test',virus='test'),
            (root,fallback),24000)
        reports.append((rows,complete,endpoint.requests))
    assert reports[0]==reports[1]
    assert reports[1][1] and len(reports[1][0])==6
    assert all(r['compounding_factors']==['risk'] for r in reports[1][0])


def test_pipeline_opaque_callback_retains_conservative_barrier():
    pipeline=load_pipeline()
    top,loc,host=pipeline_nets()
    host.nodes['impact']['fx']='userWriter'
    net,_=pipeline.buildNestedPathogenNets(top,loc,host)
    assert net.nodes['location_rows']['fx_params'].get('inherit_parent') is None
    assert ('compounding_factors','location_rows') in net.graph['forced_dependencies']
