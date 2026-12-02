"""First-use content, safe upgrades, and executable synthetic examples."""

import json
import threading

import pytest

from tabulairity.workbench import (
    Workbench, _run_worker, read_json, read_jsonl, read_project,
    save_project, snapshot_project,
)


def test_first_workspace_is_created_once_and_existing_project_is_preserved(tmp_path):
    app = Workbench(tmp_path)
    first = app.starter()
    root = app.project(first["id"])
    assert app.starter()["id"] == first["id"]
    assert len(list(tmp_path.glob("*/project.json"))) == 1
    doc = read_project(root)
    assert sum(n["pool"] == "internal" for n in doc["nets"].values()) == 4
    assert sum(n["pool"] == "samples" for n in doc["nets"].values()) == 6
    doc["nets"]["main"]["nodes"][0]["prompt"] = "recall: my edited start"
    save_project(root, doc)
    before = (root / "project.json").read_bytes()
    app.starter()
    assert (root / "project.json").read_bytes() == before


@pytest.mark.parametrize("name,expected_rows", [
    ("main", 3), ("article_triage", 2), ("nested_groups", 3),
])
def test_each_bundled_example_runs_without_a_model(tmp_path, name, expected_rows):
    app = Workbench(tmp_path)
    created = app.create(name)
    root = app.project(created["id"])
    doc = created["project"]
    example = doc["nets"][name]
    doc.update(entry=name, input=example["example_input"], output_node=example["example_output_node"])
    save_project(root, doc)
    run = root / "runs/sample"
    snapshot_project(root, run)
    _run_worker(root, run, "run", {}, threading.Event(), threading.Event(), threading.BoundedSemaphore(2))
    status = read_json(run / "status.json")
    assert status["status"] == "completed", status
    assert status["rows"] == expected_rows
    assert status["inference_calls"] == 0
    results = read_jsonl(run / "results.jsonl")
    assert all(row["result"]["success"] for row in results), results
    rows = read_jsonl(run / "table.jsonl")
    if name == "article_triage":
        assert rows[0]["included"] == "Synthetic report included for review"
        assert "excluded" not in rows[0]
        assert rows[1]["excluded"] == "Excluded by the synthetic relevance label"
        assert "included" not in rows[1]
    else:
        assert [row["title"] for row in rows] == ["Coastal birds", "Historic maps", "Garden design"]


def test_adding_bundled_cdens_preserves_collisions_inputs_and_configuration(tmp_path):
    app = Workbench(tmp_path)
    created = app.create("Existing research")
    root = app.project(created["id"])
    doc = created["project"]
    # An older project can have its own CDENs using the same short names.
    doc["nets"] = {name: doc["nets"][name] for name in ("main", "book")}
    for net in doc["nets"].values():
        net["pool"] = "user"
    doc["nets"]["book"]["nodes"][1]["prompt"] = "recall: user-owned"
    doc["settings"].update(assistant="custom", supervisor="custom", workers=7)
    doc["workbench_workflows"] = {"review": "main"}
    doc["routes"] = [{"model": "custom", "route": "openai/custom", "ip": "http://localhost:1234/v1"}]
    original_nets = json.loads(json.dumps(doc["nets"]))
    save_project(root, doc)
    saved = read_project(root)
    original_config = {key: saved[key] for key in ("entry", "input", "output_node", "routes", "settings")}
    (root / "run.py").write_text("# my edited project launcher\n")
    (root / "inputs/catalog.json").write_text('[{"text":"my input"}]')
    added = app.add_bundled(created["id"])
    result = added["project"]
    assert result["nets"]["main"] == original_nets["main"]
    assert result["nets"]["book"] == original_nets["book"]
    assert {key: result[key] for key in original_config} == original_config
    assert result["workbench_workflows"]["review"] == "main"
    assert result["nets"]["bundled_main"]["nodes"][1]["fx_params"]["chatNet"] == "bundled_book"
    assert result["nets"]["bundled_main"]["example_input"] == "inputs/bundled_catalog.json"
    assert (root / "inputs/catalog.json").read_text() == '[{"text":"my input"}]'
    assert (root / "inputs/bundled_catalog.json").is_file()
    assert (root / "run.py").read_text() == "# my edited project launcher\n"
    second = app.add_bundled(created["id"])
    assert second["added"] == []
    assert second["project"] == result
