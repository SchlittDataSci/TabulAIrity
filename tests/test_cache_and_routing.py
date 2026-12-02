import sqlite3
import math
from types import SimpleNamespace
import pandas as pd
import pytest
from tabulairity import core as tb


def test_sqlite_expiry_preserves_fresh_rows(tmp_path, monkeypatch):
    database = tmp_path / "cache.db"
    monkeypatch.setattr(tb, "cacheDatabase", str(database))
    monkeypatch.setitem(tb.cacheConfig, "backend", "sqlite")
    tb.initDbSQLite()
    assert database.exists()  # Explicit initialization creates the versioned store.
    with sqlite3.connect(database) as conn:
        conn.execute(
            "INSERT INTO cache_v2(hash,response,timestamp) VALUES('old','{}',datetime('now','-20 days'))"
        )
        conn.execute(
            "INSERT INTO cache_v2(hash,response,timestamp) VALUES('fresh','{}',datetime('now','-2 days'))"
        )
    assert tb.purgeOldCache(14) == 1
    with sqlite3.connect(database) as conn:
        assert conn.execute("SELECT hash FROM cache_v2").fetchall() == [("fresh",)]


class PgConnection:
    def __init__(self):
        self.autocommit = False
        self.transaction = False
        self.closed_cursor = False
        self.statements = []
        self.rowcount = 3

    def cursor(self):
        return self

    def execute(self, sql, params=None):
        self.statements.append((sql, params, self.autocommit))
        if sql.startswith("VACUUM"):
            assert self.autocommit and not self.transaction, "VACUUM in a transaction"
        else:
            self.transaction = True

    def commit(self):
        self.transaction = False

    def rollback(self):
        self.transaction = False

    def close(self):
        self.closed_cursor = True


def test_pg_expiry_and_optional_vacuum(monkeypatch):
    conn = PgConnection()
    returned = []
    monkeypatch.setitem(tb.cacheConfig, "backend", "postgres")
    monkeypatch.setattr(tb, "getConnection", lambda: conn)
    monkeypatch.setattr(tb, "returnConnection", returned.append)
    assert tb.purgeOldCache(14, True) == 3
    sql, params, _ = conn.statements[0]
    assert "%s * INTERVAL" in sql and params == (14,)
    assert conn.statements[1][0] == "VACUUM ANALYZE cache_v2"
    assert conn.autocommit is False and conn.closed_cursor and returned == [conn]


def test_pg_initialization_does_not_implicitly_purge(monkeypatch):
    calls = []
    monkeypatch.setattr(tb, "_connectionPool", None)
    monkeypatch.setattr(tb, "POSTGRES_AVAILABLE", True)
    monkeypatch.setitem(tb.cacheConfig, "backend", "postgres")
    monkeypatch.setattr(
        tb,
        "psycopg2",
        SimpleNamespace(
            pool=SimpleNamespace(ThreadedConnectionPool=lambda *a, **k: object())
        ),
        raising=False,
    )
    monkeypatch.setattr(tb, "purgeOldCache", lambda days: calls.append(days))
    assert tb.initCachePool({"retentionDays": 14})
    assert calls == []


@pytest.mark.parametrize("days", [-1, float("nan"), float("inf"), True, "14"])
def test_expiry_rejects_invalid_retention(days):
    with pytest.raises(ValueError):
        tb.purgeOldCache(days)


def test_lru_routes_and_exact_namespace(monkeypatch):
    monkeypatch.setattr(
        tb,
        "_modelRoutes",
        pd.DataFrame(
            [
                {
                    "model": "vendor/model",
                    "route": "openai/a",
                    "ip": "http://a/v1",
                    "key_env": "MY_TEST_KEY",
                },
                {
                    "model": "vendor/model",
                    "route": "openai/b",
                    "ip": "http://b/v1",
                    "key_env": "MY_TEST_KEY",
                },
            ]
        ).set_index("model"),
    )
    monkeypatch.setattr(tb, "_routeLastUsed", {})
    monkeypatch.setenv("MY_TEST_KEY", "test-only")
    assert [tb.getModelRoute("vendor/model")[0] for _ in range(4)] == [
        "openai/a",
        "openai/b",
        "openai/a",
        "openai/b",
    ]
    assert tb.getModelRoute("vendor/model")[2] == "test-only"
    with pytest.raises(KeyError):
        tb.getModelRoute("absent")
