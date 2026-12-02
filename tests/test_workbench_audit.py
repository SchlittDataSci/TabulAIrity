"""Requirements audit: output values, file safety, role choice and run provenance."""
import copy
import io
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import threading

import pytest

from tabulairity.workbench import (
    Workbench, atomic_json, check_project, default_project, discover_backends, draft_baseline, read_json, read_project,
    recommend_roles, save_project, snapshot_project,
)
from test_workbench import Backend
from test_workbench_drafting import worker


@pytest.fixture
def project(tmp_path):
    app = Workbench(tmp_path / "projects")
    created = app.create("Audit")
    return app, created["id"], created["project"], app.project(created["id"])


def test_invalid_input_import_does_not_corrupt_existing_file(project):
    app, identifier, doc, root = project
    original = (root / "inputs/catalog.json").read_bytes()
    with pytest.raises(ValueError):
        app.upload(identifier, "catalog.json", "input", '{"broken":')
    assert (root / "inputs/catalog.json").read_bytes() == original
    assert read_project(root)["input"] == doc["input"]
    app.upload(identifier, "catalog.json", "input", '[{"text":"new"}]')
    backups = list((root / "history").glob("*/inputs/catalog.json"))
    assert len(backups) == 1 and backups[0].read_bytes() == original


def test_cden_import_preserves_collision_and_clears_previous_output(project):
    app, identifier, doc, root = project
    original = copy.deepcopy(doc["nets"]["main"])
    incoming = {"nodes": [{"key": "Start", "prompt": "recall: actual", "fx": "pass", "tokens": 1}], "edges": []}
    imported = app.upload(identifier, "main.json", "cden", json.dumps(incoming))["project"]
    assert imported["nets"]["main"] == original
    assert imported["entry"] == "main_2" and imported["output_node"] == ""
    run, _ = worker(root, "imported", "run", {})
    rows = [json.loads(line) for line in (run / "table.jsonl").read_text().splitlines()]
    assert all(row["Start"] == "actual" for row in rows)
    assert all("titles" not in row for row in rows)


@pytest.mark.parametrize("value", [{"unrelated": "JSON"}, {"nodes": [], "edges": {}}, {"nodes": [], "edges": ["Start-output"]}])
def test_invalid_json_network_shape_cannot_break_project_loading(project, value):
    app, identifier, _, root = project
    before = read_project(root)
    with pytest.raises(ValueError, match="CDEN (nodes|edges)"):
        app.upload(identifier, "invalid.json", "cden", json.dumps(value))
    assert read_project(root) == before


def test_stale_output_selection_is_an_error_instead_of_empty_export(project):
    _, _, doc, root = project
    doc["output_node"] = "absent"
    report = check_project(doc, root)
    assert not report["valid"]
    assert "output node" in report["errors"][0]["message"]


def test_unused_python_is_not_imported_by_builtin_sample(project):
    app, identifier, doc, root = project
    marker = root / "should-not-exist"
    source = f'from pathlib import Path\nPath({str(marker)!r}).write_text("imported")\ndef clean(response, chatVars):\n    return response\nCHAT_FX = {{"clean":clean}}\n'
    app.upload(identifier, "custom.py", "fx", source)
    _, status = worker(root, "builtin", "run", {})
    assert status["rows"] == 3 and not marker.exists()


def test_function_test_returns_visible_result_and_imports_module_once(project):
    app, identifier, _, root = project
    marker = root / "imports"
    source = f'from pathlib import Path\np=Path({str(marker)!r})\np.write_text((p.read_text() if p.exists() else "")+"x")\ndef trim(response, chatVars):\n    return response.strip()\nCHAT_FX={{"trim":trim}}\n'
    app.upload(identifier, "trim.py", "fx", source)
    run, status = worker(root, "function", "fx_test", {"fx": "trim", "text": "  value  ", "variables": {}, "trust_fx": True})
    assert marker.read_text() == "x"
    assert status["rows"] == 1
    assert json.loads((run / "table.jsonl").read_text())["result"] == "value"


def test_broken_function_test_is_reported_as_failed(project):
    from tabulairity.workbench import _run_worker
    app, identifier, _, root = project
    app.upload(identifier, "bad.py", "fx", 'def bad(response, chatVars):\n    raise ValueError("broken cleaner")\nCHAT_FX={"bad":bad}\n')
    run = root / "runs/broken"
    snapshot_project(root, run)
    _run_worker(root, run, "fx_test", {"fx": "bad", "text": "test", "trust_fx": True}, threading.Event(), threading.Event(), threading.BoundedSemaphore(1))
    status = read_json(run / "status.json")
    assert status["status"] == "failed" and "broken cleaner" in status["error"]


def test_draft_application_is_persistent_and_idempotent(project):
    app, identifier, _, root = project
    atomic_json(root / "runs/proposal/draft.json", {"name": "fresh", "network": {
        "nodes": [{"key": "Start", "prompt": "recall: ready", "fx": "pass"}], "edges": []}})
    first = app.apply_draft(identifier, "proposal")
    second = Workbench(app.root).apply_draft(identifier, "proposal")
    assert second["already_applied"]
    assert second["applied_network"] == first["applied_network"] == "fresh"
    assert "fresh_2" not in second["project"]["nets"]
    assert read_json(root / "runs/proposal/applications.json")["artifact"]["applied_network"] == "fresh"


def test_revision_does_not_replace_python_edited_since_its_snapshot(project):
    app, identifier, _, root = project
    original = 'def clean(response, chatVars):\n    return response.strip()\nCHAT_FX={"clean":clean}\n'
    app.upload(identifier, "clean.py", "fx", original)
    snapshot_project(root, root / "runs/proposal")
    atomic_json(root / "runs/proposal/draft.json", {"filename": "clean.py", "code": original.replace("strip", "lower")})
    (root / "fx/clean.py").write_text(original + "# my newer work\n")
    with pytest.raises(ValueError, match="changed after"):
        app.apply_draft(identifier, "proposal")
    assert "# my newer work" in (root / "fx/clean.py").read_text()


def test_revision_preview_uses_the_original_snapshot(project):
    _, _, doc, root = project
    snapshot_project(root, root / "runs/source")
    original = doc["nets"]["book"]["nodes"][1]["prompt"]
    doc["nets"]["book"]["nodes"][1]["prompt"] = "newer user edit"
    save_project(root, doc)
    baseline = draft_baseline(root, "review", {"run_id": "source", "target_network": "book"})
    assert baseline["nodes"]["title"]["prompt"] == original


def test_public_scores_precede_fallback_and_malformed_scores_are_rejected(project):
    app, identifier, _, _ = project
    routes = [{"model": "gemma4:26b"}, {"model": "better-known-variant"}]
    rankings = [{"model": "better-known-variant", "score": 50, "source": "https://example.org/benchmark", "date": "2026-10-16"}]
    assert recommend_roles(routes, rankings)["assistant"] == "better-known-variant"
    assert "assistant" not in recommend_roles([{"model": "one"}, {"model": "two"}], [])
    with pytest.raises(ValueError, match="finite"):
        app.upload(identifier, "scores.json", "rankings", json.dumps([rankings[0] | {"score": float("nan")}]))


def test_discovered_gemma_variants_keep_distinct_aliases(monkeypatch):
    variants = ["google/gemma-4-26b-a4b-qat", "google/gemma-4-26b-a4b-q4"]
    monkeypatch.setattr("tabulairity.workbench.urlopen", lambda *a, **kw: io.BytesIO(json.dumps({"data": [{"id": n} for n in variants]}).encode()))
    found = discover_backends([{"kind": "lmstudio", "url": "http://127.0.0.1:1234"}])
    assert [r["model"] for r in found["routes"]] == variants
    assert "assistant" not in recommend_roles(found["routes"], [])


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("automatic", [False, True])
def test_supervisor_route_and_review_target_are_correct(project, legacy, automatic):
    app, identifier, doc, root = project
    host = ThreadingHTTPServer(("127.0.0.1", 0), Backend)
    host.requests = []
    thread = threading.Thread(target=host.serve_forever, daemon=True)
    thread.start()
    try:
        doc.update(entry="article_triage", input="inputs/triage.csv", output_node="")
        doc["settings"].update(assistant="writer", supervisor="critic", auto_review=automatic)
        doc["routes"] = [{"model": alias, "route": "openai/" + model, "ip": f"http://127.0.0.1:{host.server_port}/v1"}
                         for alias, model in [("writer", "writer-model"), ("critic", "critic-model")]]
        if legacy:
            doc["nets"]["workbench_review"]["nodes"][0]["model"] = "[assistant_model]"
        save_project(root, doc)
        extraction, _ = worker(root, "source", "run", {})
        if automatic:
            draft = read_json(extraction / "draft.json")
        else:
            # Changing the current entry must not redirect a revision from the
            # historical run to an unrelated current graph.
            doc["entry"], doc["output_node"] = "book", ""
            save_project(root, doc)
            review, _ = worker(root, "review", "review", {"run_id": "source"})
            draft = read_json(review / "draft.json")
        assert host.requests[-1]["model"] == "critic-model"
        assert draft["run_id"] == "source"
        assert draft["target_network"] == "article_triage"
        assert read_project(root)["nets"]["workbench_review"]["nodes"][0]["model"] == ("[assistant_model]" if legacy else "[supervisor_model]")
    finally:
        host.shutdown(); host.server_close(); thread.join()
