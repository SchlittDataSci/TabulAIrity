from copy import deepcopy
from types import SimpleNamespace
import json

import networkx as nx
import pytest
from tabulairity import core as tb
from tabulairity import scrapertools as st


def graph(nodes, edges):
    g = nx.MultiDiGraph()
    for key, attrs in nodes.items():
        g.add_node(key, prompt='recall: ready', persona='test', model='test',
                   fx='pass', tokens=10, cache=False)
        g.nodes[key].update(attrs)
    for a, b, fx in edges:
        g.add_edge(a, b, fx=fx, prompt='')
    return g


def fork(join=None, gate_fx='isYes'):
    return graph({'Start': {}, 'Gate': {'prompt':'recall: no'},
                  'Producer': {'prompt':'recall: fresh'},
                  'Live': {'prompt':'recall: live'},
                  'Join': join or {'prompt':'recall: [Producer] [Live]'},
                  'Sink': {'prompt':'send [Join]'}},
                 [('Start','Gate','null'), ('Gate','Producer',gate_fx),
                  ('Start','Live','null'), ('Live','Join','null'), ('Join','Sink','null')])


@pytest.mark.parametrize('async_mode', [False, True])
@pytest.mark.parametrize('initial', [{}, {'Producer':'stale','Producer_raw':'stale raw','Producer_prompt':'stale prompt'}])
def test_optional_join_keeps_live_branch_and_discards_stale_outputs(monkeypatch, async_mode, initial):
    calls=[]
    monkeypatch.setattr(tb,'askChatQuestion',lambda p,*a,**kw:calls.append(p) or p)
    before=deepcopy(initial)
    result=tb.walkChatNet(fork(),varStore=initial,runAsync=async_mode,verbosity=0)
    assert result['success'] and result['Join']=='live' and result['Sink']=='send live'
    assert calls==['send live']
    assert all(k not in result for k in ('Producer','Producer_raw','Producer_prompt'))
    assert initial==before


@pytest.mark.parametrize('initial', [{}, {'Producer':'stale'}])
def test_required_nested_input_stays_blocked(monkeypatch, initial):
    child=graph({'Start': {'prompt':'use [Producer]'}}, [])
    g=fork({'prompt':'recall: ["item"]','fx':'expandIterable',
            'fx_params':{'chatNet':child,'inherit_parent':'join'}})
    # Early inherited joins deliberately require leaf expansions.
    g.remove_node('Sink')
    calls=[]
    monkeypatch.setattr(tb,'askChatQuestion',lambda p,*a,**kw:calls.append(p) or p)
    result=tb.walkChatNet(g,varStore=initial,runAsync=True,tolerant=True,verbosity=0)
    assert not result['success'] and 'Join' not in result and not calls
    assert 'Producer' not in result


@pytest.mark.parametrize('field',['model','persona'])
def test_recall_model_and_persona_dependencies_stay_required(monkeypatch, field):
    g=fork({'prompt':'recall: [Producer] [Live]',field:'[Producer]'})
    calls=[]
    monkeypatch.setattr(tb,'askChatQuestion',lambda p,*a,**kw:calls.append(p) or p)
    result=tb.walkChatNet(g,varStore={'Producer':'stale'},runAsync=True,tolerant=True,verbosity=0)
    assert not result['success'] and 'Join' not in result and not calls


@pytest.mark.parametrize('kind',['node','edge'])
def test_failures_are_not_optional_pruning(monkeypatch, kind):
    def fail(*a):raise ValueError('failed')
    g=fork(gate_fx='badEdge' if kind=='edge' else 'isYes')
    fx={'badEdge':fail}
    if kind=='node':g.nodes['Gate']['fx']='badNode';fx['badNode']=fail
    calls=[]
    monkeypatch.setattr(tb,'askChatQuestion',lambda p,*a,**kw:calls.append(p) or p)
    result=tb.walkChatNet(g,varStore={'Producer':'stale'},fxStore=fx,
                          runAsync=True,tolerant=True,verbosity=0)
    assert not result['success'] and 'Join' not in result and not calls


def test_live_producer_overwrites_initial_value(monkeypatch):
    g=fork();g.nodes['Gate']['prompt']='recall: yes'
    monkeypatch.setattr(tb,'askChatQuestion',lambda p,*a,**kw:p)
    result=tb.walkChatNet(g,varStore={'Producer':'stale'},runAsync=True,verbosity=0)
    assert result['success'] and result['Join']=='fresh live'


def test_literal_labels_and_external_variables_are_preserved(monkeypatch):
    g=fork({'prompt':'recall: [Producer] [Live] [external] [yes]'})
    monkeypatch.setattr(tb,'askChatQuestion',lambda p,*a,**kw:p)
    result=tb.walkChatNet(g,varStore={'external':'external value'},runAsync=True,verbosity=0)
    assert result['success'] and result['Join']=='live external value [yes]'


def test_transient_ingestion_does_not_touch_cache_or_emit_source(monkeypatch, tmp_path):
    marker='ORIGINAL_SOURCE_SENTINEL_9344'
    calls=[];events=[]
    def no_storage(*a,**kw):raise AssertionError('Transient processing touched cache storage')
    for name in ('cacheGet','cacheSet','getConnection'):
        monkeypatch.setattr(tb,name,no_storage)
    monkeypatch.setattr(tb,'getModelRoute',lambda _:('openai/test','http://synthetic.test/v1','dummy'))
    def completion(**kw):
        calls.append(kw)
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason='stop',message=SimpleNamespace(content='approved facts'))])
    monkeypatch.setattr(tb,'completion',completion)
    g=graph({'Start':{'prompt':'recall: yes'},
             'translate':{'prompt':'translate [source_text]'},
             'english_source':{'prompt':'recall: [source_text]'},
             'join':{'prompt':'recall: [translate] [english_source]'},
             'write':{'prompt':'extract facts from [join]'}},
            [('Start','translate','isNo'),('Start','english_source','isYes'),
             ('translate','join','null'),('english_source','join','null'),('join','write','null')])
    result=tb.walkChatNet(g,varStore={'source_text':marker,'translate':'OLD_SOURCE_SENTINEL'},
                          runAsync=False,useCache=False,writeCache=False,observer=events.append,verbosity=0)
    assert result['success'] and result['join']==marker and result['write']=='approved facts'
    assert len(calls)==1 and marker in str(calls[0])
    assert 'OLD_SOURCE_SENTINEL' not in str(calls)
    assert marker not in json.dumps(events)
    assert not list(tmp_path.glob('*.sqlite'))


def test_cache_page_in_transient_mode_never_reads_or_writes(monkeypatch):
    marker='ORIGINAL_ARTICLE_SENTINEL_4589'
    def no_storage(*a,**kw):raise AssertionError('Original article reached cache storage')
    for name in ('cacheGet','cacheSet','getConnection'):
        monkeypatch.setattr(tb,name,no_storage)
    monkeypatch.setattr(st,'checkRobots',lambda *a,**kw:None)
    article=st.ArticleText(marker)
    article.final_url='https://synthetic.test/article'
    monkeypatch.setattr(st,'scrapePageText',lambda *a,**kw:article)
    result=tb.cachePage(article.final_url,useCache=False,writeCache=False)
    assert str(result)==marker


def test_cache_page_enabled_is_still_an_original_text_cache(monkeypatch):
    marker='ORIGINAL_ARTICLE_SENTINEL_4589'
    stored=[]
    monkeypatch.setattr(tb,'cacheGet',lambda *a:None)
    monkeypatch.setattr(tb,'cacheSet',lambda *args:stored.append(args))
    monkeypatch.setattr(st,'checkRobots',lambda *a,**kw:None)
    article=st.ArticleText(marker)
    article.final_url='https://synthetic.test/article'
    monkeypatch.setattr(st,'scrapePageText',lambda *a,**kw:article)
    result=tb.cachePage(article.final_url,useCache=True,writeCache=True)
    assert str(result)==marker
    assert len(stored)==1 and stored[0][2]['text']==marker
