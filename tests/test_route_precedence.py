"""The working directory's CSV controls routing, including after later loads."""
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from tabulairity import core as tb


@pytest.fixture
def routing_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name, value in (
        ("_modelRoutes", None), ("_localModelRoutes", None),
        ("_localRoutesStamp", None), ("_routeLastUsed", {}), ("_routeSequence", 0),
    ):
        monkeypatch.setattr(tb, name, value)
    (tmp_path / "config").mkdir()
    return tmp_path


def write_routes(path, *rows):
    pd.DataFrame(rows, columns=["model", "route", "ip", "key", "key_env"]).to_csv(path, index=False)


def test_local_rows_override_later_table_and_retain_lru(routing_dir):
    write_routes(routing_dir / "config/model_routes.csv",
                 ("gemma4:26b", "lm_studio/local-a", "http://a/v1", "local-a-key", ""),
                 ("gemma4:26b", "lm_studio/local-b", "http://b/v1", "local-b-key", ""))
    other = routing_dir / "project.csv"
    write_routes(other,
                 ("gemma4:26b", "ollama/elsewhere", "http://other", "other-key", ""),
                 ("ollama/gemma4:26b", "ollama/also-elsewhere", "http://other", "other-key", ""),
                 ("other-alias", "openai/other", "https://other/v1", "other-key", ""))
    tb.loadModelRoutes(other)
    assert [tb.getModelRoute("ollama/gemma4:26b") for _ in range(4)] == [
        ("lm_studio/local-a", "http://a/v1", "local-a-key"),
        ("lm_studio/local-b", "http://b/v1", "local-b-key"),
    ] * 2
    assert tb.getModelRoute("other-alias") == ("openai/other", "https://other/v1", "other-key")


def test_local_exact_namespaced_alias_precedes_prefix_stripping(routing_dir):
    write_routes(routing_dir / "config/model_routes.csv",
                 ("vendor/model", "openai/exact", "http://local/v1", "", ""),
                 ("model", "openai/unprefixed", "http://local/v1", "", ""))
    assert tb.getModelRoute("vendor/model")[0] == "openai/exact"
    assert tb.getModelRoute("different/model")[0] == "openai/unprefixed"


@pytest.mark.parametrize("base", ["localhost:1234/v1", "127.0.0.1:11434"])
def test_legacy_bare_local_backend_url_defaults_to_http(routing_dir, base):
    write_routes(routing_dir / "config/model_routes.csv",
                 ("model", "lm_studio/local", base, "", ""))
    assert tb.getModelRoute("model")[1] == "http://" + base


def test_remote_sentinel_uses_provider_defaults_and_local_rows_still_win(routing_dir, monkeypatch):
    write_routes(routing_dir / "config/model_routes.csv",
                 ("gemini-2.5-flash-lite", "gemini/gemini-2.5-flash-lite", "remote", "", ""),
                 ("gemma3:12b", "openai/gemma3:12b", "http://localhost:4000/v1", "", ""))
    monkeypatch.setenv("OPENAI_API_KEY", "wrong-provider-key")
    assert tb.getModelRoute("gemini-2.5-flash-lite") == (
        "gemini/gemini-2.5-flash-lite", None, None
    )
    assert tb.getModelRoute("gemma3:12b") == (
        "openai/gemma3:12b", "http://localhost:4000/v1", "wrong-provider-key"
    )
    request = {}
    monkeypatch.setattr(tb, "completion", lambda **kwargs: request.update(kwargs) or SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="ok"), finish_reason="stop")]
    ))
    assert tb.getChatContent([], 20, "gemini-2.5-flash-lite") == "ok"
    assert request["model"] == "gemini/gemini-2.5-flash-lite"
    assert request["api_base"] is None and request["api_key"] is None


def test_local_optional_key_does_not_inherit_other_table_key(routing_dir, monkeypatch):
    write_routes(routing_dir / "config/model_routes.csv",
                 ("model", "openai/local", "http://local/v1", "", "LOCAL_KEY"))
    other = routing_dir / "other.csv"
    write_routes(other, ("model", "ollama/other", "http://other", "other-key", "OTHER_KEY"))
    monkeypatch.setenv("LOCAL_KEY", "local-env-key")
    monkeypatch.setenv("OTHER_KEY", "other-env-key")
    tb.loadModelRoutes(other)
    assert tb.getModelRoute("model") == ("openai/local", "http://local/v1", "local-env-key")


def test_local_file_created_edited_and_removed_after_import(routing_dir):
    with pytest.raises(RuntimeError, match=str(routing_dir)):
        tb.getModelRoute("model")
    path = routing_dir / "config/model_routes.csv"
    write_routes(path, ("model", "openai/first", "http://local/v1", "", ""))
    assert tb.getModelRoute("model")[0] == "openai/first"
    write_routes(path, ("model", "openai/replacement-longer-name", "http://local/v1", "", ""))
    assert tb.getModelRoute("model")[0] == "openai/replacement-longer-name"
    path.unlink()
    with pytest.raises(RuntimeError):
        tb.getModelRoute("model")


def test_working_directory_change_uses_new_local_config(routing_dir, monkeypatch):
    write_routes(routing_dir / "config/model_routes.csv",
                 ("model", "openai/first", "http://first/v1", "", ""))
    assert tb.getModelRoute("model")[0] == "openai/first"
    second = routing_dir / "second"
    (second / "config").mkdir(parents=True)
    write_routes(second / "config/model_routes.csv",
                 ("model", "openai/second", "http://second/v1", "", ""))
    monkeypatch.chdir(second)
    assert tb.getModelRoute("model")[0] == "openai/second"


@pytest.mark.parametrize("contents", [
    "model,route\nmodel,openai/test\n",
    "model,route,ip\nmodel,,http://localhost:1234/v1\n",
    "model,route,ip\nmodel,openai/test,ftp://localhost\n",
])
def test_invalid_local_file_fails_instead_of_using_alternate(routing_dir, contents):
    other = routing_dir / "other.csv"
    write_routes(other, ("model", "ollama/other", "http://other", "", ""))
    tb.loadModelRoutes(other)
    path = routing_dir / "config/model_routes.csv"
    path.write_text(contents)
    with pytest.raises(ValueError, match=str(path)):
        tb.getModelRoute("model")


def test_unchanged_local_file_is_not_reparsed_per_request(routing_dir, monkeypatch):
    write_routes(routing_dir / "config/model_routes.csv",
                 ("model", "openai/local", "http://local/v1", "", ""))
    tb.loadModelRoutes()
    monkeypatch.setattr(pd, "read_csv", lambda *a, **kw: pytest.fail("Reparsed unchanged CSV"))
    assert [tb.getModelRoute("model")[0] for _ in range(10)] == ["openai/local"] * 10


def test_module_cold_import_loads_working_directory_csv(routing_dir):
    path = routing_dir / "config/model_routes.csv"
    write_routes(path, ("gemma4:26b", "lm_studio/from-cwd", "http://localhost:1234/v1", "test-key", ""))
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(tb.__file__).resolve().parent.parent)
    env["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    result = subprocess.run([sys.executable, "-c", """
from tabulairity import core as tb
assert tb.modelName == tb.translationModel == tb.getYNModel == 'gemma4:26b'
assert tb.getModelRoute('gemma4:26b') == ('lm_studio/from-cwd', 'http://localhost:1234/v1', 'test-key')
"""], cwd=routing_dir, env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    assert str(path) in result.stdout
