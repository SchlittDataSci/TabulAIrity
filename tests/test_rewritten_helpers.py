"""Checks for helpers reimplemented in the 1.5 rewrite: same results, new code."""

import hashlib
import random
import re

import pandas as pd
import pytest

import tabulairity.core as tb
import tabulairity.gsheetconnector as gs
import tabulairity.selfimprovement as si


def _reference_extract(text):
    # Match one ordinary character or one complete inner bracket at a time.
    names = set(re.findall(r"\[((?:[^\[\]]|\[[^\[\]]*\])*)\]", text))
    return {n for n in names if n and "," not in n and "\n" not in n}


def test_extract_chat_vars_matches_specification_on_random_text():
    rng = random.Random(7)
    alphabet = "ab [],\n"
    for _ in range(3000):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randrange(0, 30)))
        assert set(tb.extractChatVars(text)) == _reference_extract(text)
    assert sorted(tb.extractChatVars("Hi [name], see [a[b]c] and [x,y] []")) == ["a[b]c", "name"]
    assert set(tb.extractChatVars("[broken [inner] [x\ny] [inner]")) == {"inner"}
    assert tb.extractChatVars(None) == []


def test_chat_question_rejects_legacy_positional_options_before_inference(monkeypatch):
    requests = []

    def reply(messages, tokens, modelName, **kwargs):
        requests.append((messages, tokens, modelName, kwargs.get("temperature")))
        return "ready"

    monkeypatch.setattr(tb, "getChatContent", reply)
    with pytest.raises(TypeError):
        tb.askChatQuestion("prompt", "persona", "alias", False, 100)
    assert requests == []
    result = tb.askChatQuestion("prompt", "persona", "alias", tokens=100, temperature=0.2,
                                useCache=False, writeCache=False)
    assert result == "ready"
    messages, tokens, model, temperature = requests[0]
    assert messages[0] == {"role": "system", "content": "persona"}
    assert (tokens, model, temperature) == (100, "alias", 0.2)


def test_route_models_must_be_passed_by_keyword(monkeypatch):
    requests = []

    def reply(prompt, persona, *, model):
        requests.append(model)
        return "ready"

    monkeypatch.setattr(tb, "askChatQuestion", reply)
    with pytest.raises(TypeError):
        tb.testRoutes("prompt", "persona", True)
    assert requests == []
    assert tb.testRoutes("prompt", "persona", models=["alias"]) == ["alias"]
    assert requests == ["alias"]


def test_get_hash_keeps_existing_cache_keys():
    for query in ("getYN([])", {"a": 1}, 3.5, "héllo"):
        assert tb.getHash(query) == hashlib.md5(str(query).encode("utf-8")).hexdigest()


def test_validity_helpers():
    assert not tb.isValid(None) and not tb.isValid("") and not tb.isValid(float("nan"))
    assert tb.isValid(0) and tb.isValid("x") and tb.isValid([])
    assert tb.validRun(None, "recall: x") and not tb.validRun("", "ask")


def test_query_to_cache_retries_only_when_tolerant(monkeypatch):
    monkeypatch.setattr(tb, "sleep", lambda seconds: None)
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise RuntimeError("try again")
        return "ok"

    monkeypatch.setattr(tb, "_effectiveCachePolicy", lambda: (False, False))
    assert tb.queryToCache("k-tolerant", flaky, tolerant=True, maxAttempts=3) == "ok"
    assert len(calls) == 3
    calls.clear()
    with pytest.raises(RuntimeError):
        tb.queryToCache("k-strict", flaky, tolerant=False, maxAttempts=3)
    assert len(calls) == 1
    calls.clear()
    assert tb.queryToCache("k-short", flaky, tolerant=True, maxAttempts=2) is None
    calls.clear()
    assert tb.queryToCache("k-float", flaky, tolerant=True, maxAttempts=2.5) == "ok"  # ceil(2.5) attempts
    assert len(calls) == 3


def test_compatibility_details():
    import typing
    assert typing.get_type_hints(tb.insertChatVars)["varStore"] is typing.get_type_hints(tb.insertChatVars)["varStore"]
    assert gs.getGALink(x="https://a.example/b&ct=ga") == "https://a.example/b"
    assert gs.stripHTML(x="<i>t</i>") == "t"


def test_alert_link_and_viability_helpers():
    wrapped = "https://www.google.com/url?rct=j&sa=t&url=https://news.example/a/b&ct=ga&cd=1"
    assert gs.getGALink(wrapped) == "https://news.example/a/b"
    assert gs.getGALink("https://x.example/p%20q") == "https://x.example/p"
    assert gs.stripHTML("<b>Bold</b> text") == "Bold text"
    assert not gs.checkViability("short")
    assert not gs.checkViability("x" * 300 + " 404 ")
    assert gs.checkViability("y" * 300)


def test_empty_feed_gives_typed_empty_frame(monkeypatch):
    monkeypatch.setattr(gs.feedparser, "parse", lambda url: {"entries": []})
    frame = gs.feedToDf("https://feeds.example/empty")
    assert frame.empty and list(frame.columns) == ["title", "published", "updated", "summary", "url"]


def test_sheet_values_write_blanks_for_missing():
    values = gs._sheetValues(pd.DataFrame({"a": [1, None], "b": ["x", float("nan")]}))
    assert values[0] == ["a", "b"] and values[2] == ["", ""]


def test_seed_params():
    assert si.getSeedParams(False, "gemma4:26b") == (None, "")
    seed, note = si.getSeedParams(True, "gemma4:26b")
    assert 0 <= seed < 10_000 and note == ""
    seed, note = si.getSeedParams(True, "gemini-2.5-flash")
    assert seed is None and note.startswith("(variation ")


def test_rewrite_prompt_requires_same_variables(monkeypatch):
    replies = iter(["Use [a] only", "Use [a] and [b] carefully"])
    monkeypatch.setattr(si.tb, "askChatQuestion", lambda *args, **kwargs: next(replies))
    monkeypatch.setattr(si, "validatePromptIntent", lambda *args, **kwargs: True)
    prompt, persona = si.rewritePrompt("Use [a] and [b]", "You are careful.", "m", intentPrompt="x")
    assert prompt == "Use [a] and [b] carefully" and persona == "You are careful."


def test_iterate_prompt_keeps_better_rewrites(monkeypatch):
    scores = iter([0.5, 1.0])
    monkeypatch.setattr(si, "getEvaluatorNet", lambda supervisor: object())
    monkeypatch.setattr(si, "_runTrial", lambda *args: si._Trial(next(scores), 0.1, ["wrong"]))
    monkeypatch.setattr(si, "rewritePrompt", lambda *args, **kwargs: ("better [q]", "persona 2"))
    monkeypatch.setattr(si, "summarizeErrors", lambda *args: "diagnosis")
    history = si.iteratePrompt("start [q]", "persona 1", pd.DataFrame({"q": [1]}), "m", depth=5, intent="i")
    assert list(history["iteration"]) == [0, 1]
    assert history.iloc[-1]["prompt"] == "better [q]" and history.iloc[-1]["score"] == 1.0
