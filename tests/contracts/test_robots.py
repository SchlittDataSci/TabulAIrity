from concurrent.futures import ThreadPoolExecutor
import requests
import pytest
from tabulairity import core as tb, scrapertools as st

BODY='<html><body><p>'+('This is ordinary useful article content with enough words to pass validation. '*12)+'</p></body></html>'

def response(url,status=200,body='',headers=None):
    r=requests.Response();r.status_code=status;r.url=url;r._content=body.encode();r.headers.update(headers or {})
    r._content_consumed=True
    return r

@pytest.fixture(autouse=True)
def reset(monkeypatch):
    st._robots_cache.clear();st._host_locks.clear();st._not_before.clear()
    monkeypatch.setattr(st,'sleep',lambda _:None)

@pytest.mark.parametrize('public',[st.scrapePageText,st.fetchPage,tb.scrapePage,tb.cachePage])
@pytest.mark.parametrize('option',[None,True,False])
def test_default_and_explicit(public,option,monkeypatch):
    contacted=[]
    def get(url,**kwargs):
        contacted.append(url)
        assert kwargs['allow_redirects'] is False and kwargs['timeout']==(5,10)
        assert 'TabulAIrity' in kwargs['headers']['User-Agent']
        return response(url,body='User-agent: *\nDisallow: /' if url.endswith('robots.txt') else BODY)
    monkeypatch.setattr(st.requests,'get',get)
    kwargs={} if option is None else {'respect_robots_txt':option}
    if option is False:
        result=public('https://example.test/article',**kwargs)
        assert not any(u.endswith('/robots.txt') for u in contacted)
        assert result.fetch_policy.respect_robots_txt is False
    else:
        with pytest.raises(st.RobotsDenied): public('https://example.test/article',**kwargs)
        assert contacted==['https://example.test/robots.txt']

@pytest.mark.parametrize('option',['false','true',0,1,None,[]])
@pytest.mark.parametrize('public',[st.scrapePageText,st.fetchPage,tb.scrapePage,tb.cachePage])
def test_invalid(public,option,monkeypatch):
    monkeypatch.setattr(st.requests,'get',lambda *a,**k:pytest.fail('invalid policy made request'))
    with pytest.raises(ValueError,match='boolean'): public('https://example.test/a',respect_robots_txt=option)

@pytest.mark.parametrize('status,allowed',[(200,True),(404,True),(410,True),(401,False),(403,False),(429,False),(500,False),(503,False)])
def test_status_handling(status,allowed,monkeypatch):
    contacted=[]
    def get(url,**kwargs):
        contacted.append(url)
        return response(url,status=status,body='User-agent: *\nAllow: /') if url.endswith('robots.txt') else response(url,body=BODY)
    monkeypatch.setattr(st.requests,'get',get)
    if allowed:
        assert st.scrapePageText('https://example.test/a')
    else:
        with pytest.raises(st.RobotsDenied):st.scrapePageText('https://example.test/a')
        assert contacted==['https://example.test/robots.txt']


def test_unreachable_and_robots_cache(monkeypatch):
    contacted=[]
    def get(url,**kwargs):contacted.append(url);raise requests.exceptions.Timeout('timed out')
    monkeypatch.setattr(st.requests,'get',get)
    for _ in range(2):
        with pytest.raises(st.RobotsUnavailable):st.scrapePageText('https://example.test/a')
    assert len(contacted)==1


def test_publisher_redirect_rechecked_and_policy_cache_segregated(monkeypatch):
    contacted=[]
    def get(url,**kwargs):
        contacted.append(url)
        if url=='https://start.test/robots.txt':return response(url,body='User-agent: *\nAllow: /')
        if url=='https://target.test/robots.txt':return response(url,body='User-agent: *\nDisallow: /')
        if url=='https://start.test/a':return response(url,302,headers={'Location':'https://target.test/a'})
        return response(url,body=BODY)
    monkeypatch.setattr(st.requests,'get',get)
    assert tb.cachePage('https://start.test/a',respect_robots_txt=False)
    contacted.clear()
    with pytest.raises(st.RobotsDenied): tb.cachePage('https://start.test/a')
    assert 'https://target.test/a' not in contacted
    assert 'https://target.test/robots.txt' in contacted


def test_cached_redirect_destination_policy_rechecked(monkeypatch):
    deny=[False];contacted=[]
    def get(url,**kwargs):
        contacted.append(url)
        if url.endswith('/robots.txt'):return response(url,body='User-agent: *\n'+('Disallow: /' if deny[0] and 'target' in url else 'Allow: /'))
        if 'start' in url:return response(url,302,headers={'Location':'https://target.test/a'})
        return response(url,body=BODY)
    monkeypatch.setattr(st.requests,'get',get)
    assert tb.cachePage('https://start.test/a')
    deny[0]=True;st._robots_cache.clear();contacted.clear()
    with pytest.raises(st.RobotsDenied): tb.cachePage('https://start.test/a')
    assert contacted==['https://start.test/robots.txt','https://target.test/robots.txt']


def test_robots_redirect_and_concurrent_policies(monkeypatch):
    contacted=[]
    def get(url,**kwargs):
        contacted.append(url)
        if url.endswith('/robots.txt'):return response(url,302,headers={'Location':'https://rules.test/policy'})
        if url.endswith('/policy'):return response(url,body='User-agent: *\nDisallow: /')
        return response(url,body=BODY)
    monkeypatch.setattr(st.requests,'get',get)
    def fetch(option):
        try:return bool(st.scrapePageText('https://example.test/a',respect_robots_txt=option))
        except st.RobotsDenied:return 'denied'
    with ThreadPoolExecutor(2) as pool: results=list(pool.map(fetch,[True,False]*6))
    assert results==['denied',True]*6
    assert contacted.count('https://example.test/a')==6
    assert contacted.count('https://example.test/robots.txt')==1

@pytest.mark.parametrize('option',[False,True])
def test_retry_after_and_throttle_survive_override(option,monkeypatch):
    waits=[];contacted=[]
    monkeypatch.setattr(st,'sleep',waits.append)
    def get(url,**kwargs):
        contacted.append(url)
        if url.endswith('robots.txt'):return response(url,404)
        return response(url,429,headers={'Retry-After':'30'})
    monkeypatch.setattr(st.requests,'get',get)
    for _ in range(2): assert st.scrapePageText('https://example.test/a',respect_robots_txt=option)==''
    assert any(wait>20 for wait in waits)
    assert len([w for w in waits if .5<=w<=1.5])==2

@pytest.mark.parametrize('rules,path,allowed',[
    ('User-agent: *\nDisallow: /\nAllow: /public','/public/page',True),
    ('User-agent: *\nAllow: /a\nDisallow: /a','/a',True),
    ('User-agent: *\nDisallow: /*.pdf$','/a.pdf',False),
    ('User-agent: *\nDisallow: /*.pdf$','/a.pdf/more',True),
    ('User-agent: TabulAIrity\nAllow: /\nUser-agent: TabulAIrity\nDisallow: /private','/private',False),
    ('User-agent: *\nDisallow: /\nUser-agent: TABULAIRITY\nAllow: /','/a',True),
    ('User-agent: *\nDisallow: /a%2fb','/a/b',True),
    ('User-agent: *\nDisallow: /a%2fb','/a%2Fb',False),
    ('User-agent: *\nDisallow: /caf%C3%A9','/café',False),
])
def test_rfc_rule_matching(rules,path,allowed,monkeypatch):
    parser=st._RobotsParser()
    parser.parse(rules.splitlines())
    assert parser.can_fetch('TabulAIrity','https://example.test'+path)==allowed


def test_robots_redirect_limit(monkeypatch):
    contacted=[]
    def get(url,**kwargs):
        contacted.append(url)
        return response(url,302,headers={'Location':url+'x'})
    monkeypatch.setattr(st.requests,'get',get)
    with pytest.raises(st.RobotsUnavailable):st.fetchPage('https://example.test/article')
    assert len(contacted)==6
    assert not any(url.endswith('/article') for url in contacted)
