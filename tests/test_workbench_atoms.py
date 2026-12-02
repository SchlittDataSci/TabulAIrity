"""Atom isolation contracts and complete executions, not implementation snapshots."""
from copy import deepcopy
import json
from pathlib import Path
import threading
import zipfile

import pytest

from tabulairity import core as tb
from tabulairity.workbench import (Workbench, _run_worker, check_project, default_project,
    discover_backends, graph_from_network, normalize_routes, read_json, read_project, save_project, snapshot_project)
from tabulairity import workbench_atoms as atoms


def simple_project():
    doc = default_project("Atom tests")
    doc.update(entry="main", output_node="", nets={"main": {"pool": "user", "nodes": [
        {"key": "Start", "fx": "pass", "prompt": "recall: ready", "persona": "", "tokens": 1}], "edges": []}})
    return doc


def echo_atom():
    return {"schema_version": 1, "kind": "cden_atom", "title": "Preserve data", "version": 1,
        "entry": "echo", "inputs": {"payload": {"label": "Input"}}, "outputs": {"result": "Start"},
        "networks": {"echo": {"nodes": [{"key": "Start", "fx": "atom_input", "prompt": "recall: [payload]",
            "persona": "", "tokens": 1, "fx_params": {"mode": "variable", "variable": "payload"}}], "edges": []}}}


def execute(doc, variables=None):
    graphs = {name: graph_from_network(net) for name, net in doc["nets"].items()}
    return tb.walkChatNet(graphs[doc["entry"]], fxStore=atoms.RUNTIME_FX,
        varStore=variables or {}, chatNets=graphs, verbosity=0)


@pytest.mark.parametrize("value", ["literal [unbound] [text]", {"age": 7, "tags": ["a", "b"]}, [1, {"x": None}], False, 0, None])
def test_two_instances_preserve_types_and_brackets_without_collisions(value):
    original = simple_project(); atom = echo_atom(); baseline = deepcopy((original, atom))
    first = atoms.insert_atom(original, "main", atom, "Start", "block", {"payload": {"mode": "literal", "value": value}})
    second = atoms.insert_atom(first["project"], "main", atom, first["instance"], "block", {"payload": {"mode": "variable", "variable": first["instance"]}})
    result = execute(second["project"], {"text": "must not replace literal placeholders"})
    assert result["success"], result.get("errors")
    assert second["instance"] == "block_2"
    assert result["block"] == result["block_2"] == value
    assert (original, atom) == baseline
    one, two = second["project"]["nets"]["main"]["atom_instances"]
    assert not set(one["members"]) & set(two["members"])


def test_reserved_generated_keys_and_input_variables_allocate_a_new_namespace():
    doc = simple_project()
    doc["nets"]["main"]["nodes"] += [{"key": "x__Start_raw", "fx": "pass", "prompt": "recall: keep", "tokens": 1}]
    doc["nets"]["main"]["edges"] += [{"source": "Start", "target": "x__Start_raw", "fx": "null"}]
    got = atoms.insert_atom(doc, "main", echo_atom(), "Start", "x", {"payload": {"mode": "variable", "variable": "x_2_raw"}})
    assert got["instance"] == "x_3"
    result = execute(got["project"], {"x_2_raw": "external"})
    assert result["success"] and result["x_3"] == "external" and result["x__Start_raw"] == "keep"


def test_incoming_edge_variable_cannot_overwrite_a_parent_step():
    doc = simple_project()
    node = {"key": "Start-copy__payload", "fx": "pass", "prompt": "recall: protected", "x": 123, "y": 456, "note": "keep metadata"}
    doc["nets"]["main"]["nodes"].append(node)
    doc["nets"]["main"]["edges"].append({"source": "Start", "target": node["key"], "fx": "null", "note": "edge metadata"})
    result = atoms.insert_atom(doc, "main", echo_atom(), "Start", "copy", {"payload": {"mode": "literal", "value": "separate"}})
    assert result["instance"] == "copy_2"
    assert next(n for n in result["project"]["nets"]["main"]["nodes"] if n["key"] == node["key"]) == node
    assert execute(result["project"])[node["key"]] == "protected"


def test_missing_input_is_a_visible_failure():
    got = atoms.insert_atom(simple_project(), "main", echo_atom(), "Start", "missing", {"payload": {"mode": "variable", "variable": "absent"}})
    result = execute(got["project"])
    assert not result["success"]
    assert "missing" not in result
    assert "missing" in str(result["errors"])


def test_nested_atom_private_registries_and_parent_item_references():
    doc = default_project("Catalog")
    atom = atoms.from_network(doc, "main", "Titles", "titles")
    target = simple_project()
    for index in range(2):
        target = atoms.insert_atom(target, "main", atom, "Start", "catalog", {"text": {"mode": "literal", "value": ["Alpha", "Beta"]}})["project"]
    result = execute(target)
    assert result["success"], result.get("errors")
    assert [x["title"] for x in result["catalog"]] == ["Alpha", "Beta"]
    assert result["catalog_2"] == result["catalog"]
    groups = target["nets"]["main"]["atom_instances"]
    assert not set(groups[0]["networks"]) & set(groups[1]["networks"])
    for group in groups:
        child = target["nets"][group["networks"][0]]
        assert f"[{group['key']}__titles_item]" in child["nodes"][1]["prompt"]


def test_two_level_flattened_atom_preserves_its_final_fields():
    doc = default_project("Two levels")
    atom = atoms.from_network(doc, "nested_groups", "Groups", "groups")
    assert atom["output_fields"] == {"result": ["title"]}
    got = atoms.insert_atom(simple_project(), "main", atom, "Start", "groups", {"text": {"mode": "literal", "value": [["Alpha", "Beta"], ["Gamma"]]}})
    result = execute(got["project"])
    assert result["success"], result.get("errors")
    assert result[got["instance"]] == [{"title": "Alpha"}, {"title": "Beta"}, {"title": "Gamma"}]


def test_edges_raw_and_model_references_are_renamed():
    atom = echo_atom()
    atom["outputs"] = {"result": "last"}
    net = atom["networks"]["echo"]
    net["nodes"] += [{"key": "last", "fx": "pass", "prompt": "recall: [Start_raw] [Start-last]", "model": "[Start]", "persona": "", "tokens": 1}]
    net["edges"] += [{"source": "Start", "target": "last", "fx": "null", "prompt": "[Start_prompt]"}]
    got = atoms.insert_atom(simple_project(), "main", atom, "Start", "copy", {"payload": {"mode": "literal", "value": "data"}})["project"]
    net = got["nets"]["main"]
    last = next(n for n in net["nodes"] if n["key"] == "copy__last")
    assert last["model"] == "[copy__Start]"
    assert last["prompt"] == "recall: [copy__Start_raw] [copy__Start-copy__last]"
    assert execute(got)["success"]


@pytest.mark.parametrize("defect", ["writer", "dynamic", "generated_collision", "undeclared", "missing_child"])
def test_unisolatable_atoms_fail_before_project_changes(defect):
    atom = echo_atom(); node = atom["networks"]["echo"]["nodes"][0]
    if defect == "writer": node["fx"] = "mergeJson"
    if defect == "dynamic": node["prompt"] = "recall: [[payload]]"
    if defect == "generated_collision":
        atom["networks"]["echo"]["nodes"].append({"key": "Start_raw", "fx": "pass", "prompt": "recall: x"})
        atom["networks"]["echo"]["edges"].append({"source": "Start", "target": "Start_raw", "fx": "null"})
    if defect == "undeclared": node["prompt"] = "recall: [undeclared]"
    if defect == "missing_child": node.update(fx="expandIterable", fx_params={"chatNet": "absent"})
    original = simple_project(); before = deepcopy(original)
    with pytest.raises(ValueError):
        atoms.insert_atom(original, "main", atom, "Start", "copy", {"payload": {"mode": "literal", "value": "x"}})
    assert original == before


def test_multiple_outputs_remain_structured():
    atom = echo_atom(); atom["outputs"] = {"first": "Start", "second": "Start"}
    got = atoms.insert_atom(simple_project(), "main", atom, "Start", "copy", {"payload": {"mode": "literal", "value": {"a": 1}}})
    assert execute(got["project"])["copy"] == {"first": {"a": 1}, "second": {"a": 1}}


def test_library_round_trip_and_project_export(tmp_path):
    app = Workbench(tmp_path); created = app.create("Round trip"); identifier = created["id"]; root = app.project(identifier)
    imported = app.upload(identifier, "portable.json", "atom", json.dumps(echo_atom()))["project"]
    assert imported["atoms"]["portable"] == echo_atom()
    assert (root / "atoms/portable.json").exists()
    app.upload(identifier, "portable.json", "atom", json.dumps(echo_atom()))
    assert "portable_2" in read_project(root)["atoms"]
    with zipfile.ZipFile(app.export(identifier)) as archive:
        assert json.loads(archive.read("atoms/portable.json")) == echo_atom()
        assert "improve_prompt" in json.loads(archive.read("project.json"))["atoms"]


def test_missing_input_column_is_found_before_an_atom_run(tmp_path):
    app = Workbench(tmp_path); created = app.create("Missing column"); root = app.project(created["id"])
    doc = atoms.insert_atom(created["project"], "main", echo_atom(), "Start", "copy", {"payload": {"mode": "variable", "variable": "not_a_column"}})["project"]
    report = check_project(doc, root)
    assert not report["valid"] and "not_a_column" in str(report["errors"])


def test_composite_atom_can_be_saved_and_reused_with_its_bindings():
    doc = simple_project()
    doc = atoms.insert_atom(doc, "main", echo_atom(), "Start", "inner", {"payload": {"mode": "variable", "variable": "patient age"}})["project"]
    compound = atoms.from_network(doc, "main", "Reusable composite", "inner")
    got = atoms.insert_atom(simple_project(), "main", compound, "Start", "outer", {"patient age": {"mode": "literal", "value": {"years": 42}}})
    result = execute(got["project"])
    assert result["success"] and result["outer"] == {"years": 42}


def test_input_port_derived_variable_collision_is_rejected():
    atom = echo_atom(); atom["inputs"]["payload_raw"] = {"label": "Second"}
    with pytest.raises(ValueError, match="collide"):
        atoms.validate_atom(atom)


def test_routes_accept_core_forms_and_preserve_provider_routes():
    rows = [{"model": "google", "route": "gemini/gemini-2.5-pro", "ip": "REMOTE", "key_env": "GEMINI_API_KEY"},
            {"model": "local", "route": "openai/any-model", "ip": "localhost:1234/v1"}]
    normal = normalize_routes(rows)
    assert normal[0]["route"] == rows[0]["route"] and normal[0]["ip"] == "remote"
    assert normal[1]["ip"] == "http://localhost:1234/v1"
    assert rows[0]["ip"] == "REMOTE"


@pytest.mark.parametrize("address", ["", "http:///oops", "ftp://localhost:1234", "http://local host:1234", "localhost:abc", "localhost:0"])
def test_bad_route_addresses_remain_rejected(address):
    with pytest.raises(ValueError): normalize_routes([{"model": "x", "route": "gemini/model", "ip": address}])


def test_route_import_is_project_owned_and_does_not_assume_gemma(tmp_path):
    app = Workbench(tmp_path); created = app.create("Routes"); identifier = created["id"]
    assert created["project"]["routes"] == []
    assert created["project"]["settings"]["assistant"] == ""
    doc = app.upload(identifier, "my.csv", "routes", "model,route,ip,key_env\ngoogle,gemini/gemini-2.5-pro,remote,GEMINI_API_KEY\n")["project"]
    assert doc["settings"]["assistant"] == "google"
    assert doc["routes"][0]["ip"] == "remote"
    assert app.create("Other")["project"]["routes"] == []


def test_discovery_reports_each_invalid_backend_instead_of_losing_all_results():
    found = discover_backends([{"kind": "lmstudio", "url": "localhost:bad"}, {"kind": "wrong", "url": "localhost:1"}])
    assert len(found["probes"]) == 2 and all(p["error"] and p["status"] == "unavailable" for p in found["probes"])


def test_ambient_routes_cannot_override_project_or_leak_into_empty_project(tmp_path, monkeypatch):
    app = Workbench(tmp_path / "projects"); created = app.create("Isolation"); root = app.project(created["id"])
    ambient = tmp_path / "launch"; (ambient / "config").mkdir(parents=True)
    (ambient / "config/model_routes.csv").write_text("model,route,ip\ngoogle,openai/wrong,http://wrong:9999/v1\n")
    monkeypatch.chdir(ambient)
    for configured in (True, False):
        doc = read_project(root)
        doc["routes"] = [{"model": "google", "route": "gemini/gemini-2.5-pro", "ip": "remote"}] if configured else []
        save_project(root, doc)
        run = root / "runs" / str(configured); snapshot_project(root, run)
        seen = []
        def ask(query, persona, model, **kwargs):
            seen.append(tb.getModelRoute(model))
            return "ready"
        monkeypatch.setattr(tb, "askChatQuestion", ask)
        _run_worker(root, run, "route_test", {"models": ["google"]}, threading.Event(), threading.Event(), threading.BoundedSemaphore(1))
        assert Path.cwd() == ambient
        if configured:
            assert seen[0][0:2] == ("gemini/gemini-2.5-pro", None)
        else:
            assert not seen or "wrong" not in str(seen)
        assert "wrong" not in (run / "snapshot/config/model_routes.csv").read_text()


def test_prompt_atom_exact_request_and_four_stages():
    atom = atoms.bundled_atoms()["improve_prompt"]
    atoms.validate_atom(atom)
    assert atom["authoring_request"].startswith("I need you to draft me a CDEN that improves prompts.")
    steps = [n for n in atom["networks"][atom["entry"]]["nodes"] if n.get("persona")]
    assert [n["key"] for n in steps] == ["analyse", "draft", "critique", "revise"]
    assert "[critique]" in steps[-1]["prompt"]
    assert all(n["model"] == "[assistant_model]" for n in steps)
    assert "context_length" not in json.dumps(atom)
