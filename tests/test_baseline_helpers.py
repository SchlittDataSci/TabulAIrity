"""Regression coverage for the approved pre-Workbench model behavior."""

from copy import deepcopy
from types import SimpleNamespace
import asyncio
import threading
import time

import pandas as pd
import pytest

from tabulairity import core as tb


def completion(content="answer"):
    return SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content=content), finish_reason="stop",
    )])


def test_approved_helper_defaults_and_custom_translation_model(monkeypatch):
    assert tb.translationModel == tb.getYNModel == "gemma4:26b"
    assert tb.translationExtraParams == tb.getYNExtraParams == {"reasoning_effort": "none"}
    seen = []
    monkeypatch.setattr(tb, "askChatQuestion", lambda *args, **kwargs: seen.append(kwargs) or "translated")
    assert tb.translateOne("Bonjour") == "translated"
    assert seen[-1]["model"] == "gemma4:26b"
    assert seen[-1]["extra_params"] == {"reasoning_effort": "none"}
    monkeypatch.setattr(tb, "translationModel", "my-translation-alias")
    monkeypatch.setattr(tb, "translationExtraParams", {"custom": "value"})
    tb.translateOne("Bonjour")
    assert seen[-1]["model"] == "my-translation-alias"
    assert seen[-1]["extra_params"] == {"custom": "value"}


def test_yes_no_helper_honors_configured_model_and_parameters(monkeypatch):
    seen = []
    monkeypatch.setattr(tb, "getYNModel", "my-classifier")
    monkeypatch.setattr(tb, "getYNExtraParams", {"reasoning_effort": "medium"})
    monkeypatch.setattr(tb, "getChatContent", lambda *a, **kw: seen.append((a, kw)) or '"YES"')
    assert tb.getYN("The supplied passage supports the finding") == "yes"
    assert seen[-1][0][2] == "my-classifier"
    assert seen[-1][1]["extra_params"] == {"reasoning_effort": "medium"}


@pytest.mark.parametrize("reply", ["", " ", "maybe", "yes, definitely"])
def test_malformed_yes_no_answer_is_an_error_and_not_cached(monkeypatch, reply):
    writes = []
    monkeypatch.setattr(tb, "getChatContent", lambda *a, **kw: reply)
    monkeypatch.setattr(tb, "cacheSet", lambda *a: writes.append(a))
    with pytest.raises(ValueError, match="Invalid getYN response"):
        tb.getYN("Ambiguous evidence that needs classification")
    assert writes == []


@pytest.mark.parametrize("effort", ["none", "medium"])
def test_standard_reasoning_is_forwarded_once_without_mutating_cden(monkeypatch, effort):
    calls = []
    monkeypatch.setattr(tb, "getModelRoute", lambda name: ("lm_studio/test", "http://localhost:1234/v1", "dummy"))
    monkeypatch.setattr(tb, "completion", lambda **kw: calls.append(kw) or completion())
    params = {"reasoning_effort": effort, "allowed_openai_params": ["reasoning_effort"], "custom": 3}
    original = deepcopy(params)
    assert tb.getChatContent([], 20000, "my-alias", extra_params=params) == "answer"
    request = calls[0]
    assert request["reasoning_effort"] == effort
    assert request["allowed_openai_params"] == ["reasoning_effort"]
    assert request["extra_body"] == {"custom": 3}
    assert request["model"] == "lm_studio/test"
    assert request["max_tokens"] == 20000
    assert "context_length" not in request
    assert params == original


@pytest.mark.parametrize("response", [None, "", "   "])
def test_empty_completion_fails_without_writing_cache(monkeypatch, response):
    writes = []
    monkeypatch.setattr(tb, "getModelRoute", lambda name: ("openai/test", "http://localhost:1234/v1", "dummy"))
    monkeypatch.setattr(tb, "completion", lambda **kw: completion(response))
    monkeypatch.setattr(tb, "cacheSet", lambda *a: writes.append(a))
    with pytest.raises(ValueError, match="empty content"):
        tb.askChatQuestion("Test prompt", "Test persona", model="test")
    assert writes == []


@pytest.mark.parametrize("cached", ["", "  ", None])
def test_empty_old_inference_cache_entry_is_not_replayed(monkeypatch, cached):
    monkeypatch.setattr(tb, "useCache", True)
    monkeypatch.setattr(tb, "cacheGet", lambda *a: cached)
    monkeypatch.setattr(tb, "cacheSet", lambda *a: None)
    calls = []
    result = tb.queryToCache("getChatContent(test)", lambda: calls.append(True) or "fresh")
    assert result == "fresh" and calls == [True]


def test_sheets_translation_deduplicates_and_preserves_rows(monkeypatch):
    pytest.importorskip("gspread")
    pytest.importorskip("feedparser")
    from tabulairity import gsheetconnector as gs
    calls = []
    monkeypatch.setattr(tb, "getLanguage", lambda text: "en" if text == "English" else "fr")
    monkeypatch.setattr(tb, "translateOne", lambda text: calls.append(text) or "translated:" + text)
    data = pd.DataFrame({"title": ["Bonjour", "English", "Bonjour"], "summary": ["Salut", "Bonjour", "English"]})
    result = gs._translateAlertColumns(data)
    assert sorted(calls) == ["Bonjour", "Salut"]
    assert result.title_translated.tolist() == ["translated:Bonjour", "English", "translated:Bonjour"]
    assert result.summary_translated.tolist() == ["translated:Salut", "translated:Bonjour", "English"]
    assert list(result.index) == list(data.index)
    assert data.columns.tolist() == ["title", "summary"]


def test_sheets_translation_uses_eight_workers_and_propagates_failures(monkeypatch):
    pytest.importorskip("gspread")
    pytest.importorskip("feedparser")
    from tabulairity import gsheetconnector as gs
    lock = threading.Lock()
    active = peak = 0
    monkeypatch.setattr(tb, "getLanguage", lambda text: "fr")

    def translate(text):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.02)
        with lock:
            active -= 1
        return text

    monkeypatch.setattr(tb, "translateOne", translate)
    gs._translateAlertColumns(pd.DataFrame({"title": [str(i) for i in range(16)], "summary": [str(i) for i in range(16)]}))
    assert 1 < peak <= 8
    monkeypatch.setattr(tb, "translateOne", lambda text: (_ for _ in ()).throw(RuntimeError("translation failed")))
    with pytest.raises(RuntimeError, match="translation failed"):
        gs._translateAlertColumns(pd.DataFrame({"title": ["fail"], "summary": ["fail"]}))


def test_disabled_self_eval_adds_no_hidden_calls_or_deadlock(monkeypatch):
    calls = []
    events = []
    monkeypatch.setattr(tb, "getYNModel", "classifier")
    monkeypatch.setattr(tb, "getModelRoute", lambda name: ("openai/" + name, "http://localhost:1234/v1", "dummy"))

    def infer(**request):
        calls.append(request)
        messages = request["messages"]
        text = messages[-1]["content"]
        persona = messages[0]["content"] if messages[0]["role"] == "system" else ""
        if "classify text as yes, no or none" in persona:
            answer = "no" if "does not identify" in text else "yes"
        elif "judge whether a response answers" in persona:
            answer = "It directly answers the requested question."
        elif "author of this response" in text:
            answer = "The author does not identify as AI."
        else:
            answer = "Evidence extracted."
        return completion(answer)

    monkeypatch.setattr(tb, "completion", infer)
    graph = tb.buildChatNet(pd.DataFrame([
        {"type": "node", "key": "Start", "fx": "pass", "prompt": "recall: ready"},
        {"type": "node", "key": "extract", "fx": "pass", "prompt": "Extract evidence", "persona": "Evidence analyst", "model": "node-model", "self_eval": True},
        {"type": "edge", "key": "Start-extract", "fx": "null"},
    ]))

    async def run():
        return await asyncio.wait_for(tb.walkChatNetAsync(
            graph, numWorkers=1, verbosity=0, observer=events.append,
        ), 3)

    result = asyncio.run(run())
    assert result["success"] and result["extract"] == "Evidence extracted.", result
    assert len(calls) == 1
    assert len([e for e in events if e["event"] == "inference_start"]) == 1
    assert [c["model"] for c in calls] == ["openai/node-model"]
    assert all(c["reasoning_effort"] == "none" for c in calls if c["model"] == "openai/classifier")


def test_global_default_matches_gemma4_translation_and_yesno():
    from tabulairity import core as tb
    assert tb.modelName == tb.translationModel == tb.getYNModel == "gemma4:26b"
