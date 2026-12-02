"""Real PostgreSQL SQL via native DSN, or PGlite's PostgreSQL WASM engine.

Native: TABULAIRITY_TEST_POSTGRES_DSN='dbname=... host=...' pytest ...
Socketless fallback: TABULAIRITY_PGLITE_MODULE=/abs/node_modules/@electric-sql/pglite/dist/index.js
Use a disposable database; the fixture drops only public.cache_v2 between tests.
"""
import json
import os
import re
import subprocess
from pathlib import Path

import pytest
from tabulairity import core as tb

class EngineConnection:
    """Small DB-API test adapter; production continues to use psycopg2."""
    autocommit = False
    def __init__(self, process): self.process=process; self.bindings=[]
    def cursor(self): return EngineCursor(self)
    def commit(self): pass
    def rollback(self): pass

class EngineCursor:
    def __init__(self, connection): self.connection=connection; self.result=[]; self.rowcount=0
    def execute(self, sql, params=()):
        self.connection.bindings.append((sql, params))
        counter=iter(range(1,100))
        sql=re.sub(r'%s',lambda m:'$'+str(next(counter)),sql)
        p=self.connection.process
        p.stdin.write(json.dumps({'sql':sql,'params':params})+'\n');p.stdin.flush()
        result=json.loads(p.stdout.readline())
        if 'error' in result: raise RuntimeError(result['error'])
        self.result=result['rows'];self.rowcount=result['rowcount']
    def fetchone(self): return self.result.pop(0) if self.result else None
    def fetchall(self): result=self.result;self.result=[];return result
    def close(self): pass

class OneConnectionPool:
    def __init__(self, connection): self.connection=connection;self.acquired=0;self.returned=0
    def getconn(self): self.acquired+=1;return self.connection
    def putconn(self, connection): self.returned+=1

@pytest.fixture(scope='module')
def pg_connection():
    dsn=os.environ.get('TABULAIRITY_TEST_POSTGRES_DSN')
    if dsn:
        import psycopg2
        c=psycopg2.connect(dsn)
        yield c
        c.close()
    elif os.environ.get('TABULAIRITY_PGLITE_MODULE'):
        p=subprocess.Popen(['node', str(Path(__file__).with_name('pglite_bridge.mjs'))],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
        assert json.loads(p.stdout.readline())['ready']
        yield EngineConnection(p)
        p.stdin.close();p.wait(timeout=20)
    else:
        pytest.skip('Set a disposable PostgreSQL DSN or PGlite module path')

@pytest.fixture
def pg(pg_connection,monkeypatch):
    c=pg_connection
    cursor=c.cursor();cursor.execute('DROP TABLE IF EXISTS cache_v2');c.commit();cursor.close()
    monkeypatch.setattr(tb,'cacheConfig',dict(tb.cacheConfig,backend='postgres'))
    pool=OneConnectionPool(c)
    monkeypatch.setattr(tb,'_connectionPool',pool)
    yield c,pool
    c.rollback()

@pytest.mark.parametrize('read',[False,True])
@pytest.mark.parametrize('write',[False,True])
@pytest.mark.parametrize('hit',[False,True])
def test_pg_four_policies(pg,read,write,hit):
    c,pool=pg
    key='SYNTHETIC_PRIVATE_QUERY_4431'
    if hit: assert tb.cacheSet(tb.getHash(key),key,'old')
    baseline=pool.acquired
    executed=[]
    assert tb.queryToCache(key,lambda:executed.append(1) or 'new',useCache=read,writeCache=write)==('old' if read and hit else 'new')
    assert bool(executed)==(not(read and hit))
    assert pool.acquired-baseline == int(read)+int(write and not(read and hit))
    assert pool.acquired==pool.returned
    if hit or read or write:
        cur=c.cursor();cur.execute('SELECT hash,response FROM cache_v2');rows=cur.fetchall();cur.close()
        assert key not in str(rows)
        assert len(rows)==int(hit or write)
    if hasattr(c,'bindings'):
        assert key not in str(c.bindings)


def test_pg_expiry_schema_upsert_and_stats(pg):
    c,pool=pg
    assert tb.cacheSet('digest','PRIVATE_UNSTORED','safe')
    assert tb.cacheSet('digest','PRIVATE_UNSTORED','updated')
    assert tb.cacheGet('digest')=='updated'
    cursor=c.cursor()
    cursor.execute("SELECT column_name FROM information_schema.columns WHERE table_name='cache_v2' ORDER BY column_name")
    assert {row[0] for row in cursor.fetchall()}=={'hash','response','timestamp'}
    cursor.execute("UPDATE cache_v2 SET timestamp = NOW() - INTERVAL '30 days'")
    c.commit();cursor.close()
    assert tb.cacheGet('digest') is None
    assert tb.cacheStats()['total']==1
    assert tb.purgeOldCache()==1
    assert tb.cacheStats()['total']==0
