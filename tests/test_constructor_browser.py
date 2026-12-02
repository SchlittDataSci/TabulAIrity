"""Visible constructor failure, evidence download, retry, application and execution."""
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import threading

import pytest

from tabulairity.workbench import Handler, read_json, read_project
from test_workbench_constructor import ConstructorBackend, DRAFT, MALFORMED, project

pytestmark = pytest.mark.skipif(not os.environ.get("BROWSER_EXECUTABLE"), reason="Set BROWSER_EXECUTABLE for real-browser checks")


def test_constructor_failure_diagnostics_and_fresh_retry(tmp_path):
    from playwright.sync_api import sync_playwright
    model = ThreadingHTTPServer(("127.0.0.1", 0), ConstructorBackend)
    model.requests, model.responses = [], [MALFORMED, MALFORMED, MALFORMED, json.dumps(DRAFT)]
    app, identifier, _ = project(tmp_path, model, "ollama_chat")
    root = app.project(identifier)
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler); server.app = app
    for host in (model, server): threading.Thread(target=host.serve_forever, daemon=True).start()
    errors = []
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(executable_path=os.environ["BROWSER_EXECUTABLE"], headless=True,
                args=["--no-sandbox", "--disable-dev-shm-usage", "--disable-gpu", "--no-zygote", "--single-process"])
            page = browser.new_page(viewport={"width":1440,"height":1000}, accept_downloads=True)
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(f"http://127.0.0.1:{server.server_port}")
            page.locator("#workspace").wait_for()
            page.locator("#construct-network").click()
            page.locator("#assistant-request").fill("Copy [text] into a CDEN with no inference.")
            page.locator("#assistant-output-limit").fill("8192")
            page.locator("#dialog-submit").click()
            page.wait_for_function("document.querySelector('#run-status').textContent.startsWith('failed')", timeout=30000)
            assert "No valid CDEN after 2 attempts" in page.locator("#job-message").inner_text()
            with page.expect_download() as download:
                page.locator("#constructor-diagnostics").click()
            evidence = json.loads(Path(download.value.path()).read_text())
            assert len(evidence["attempts"]) == 2
            assert evidence["attempts"][0]["raw"] == MALFORMED
            assert evidence["attempts"][0]["column"] > 1
            failed_run = page.locator("#run-select").input_value()
            page.locator("#job-retry").click()
            assert page.locator("#assistant-output-limit").input_value() == "8192"
            assert page.locator("#assistant-request").input_value() == "Copy [text] into a CDEN with no inference."
            page.locator("#dialog-submit").click()
            page.wait_for_function("document.querySelector('#run-select').value !== " + json.dumps(failed_run))
            page.wait_for_function("document.querySelector('#run-status').textContent==='completed'", timeout=30000)
            assert len(model.requests) == 4
            assert all(item["request"]["options"]["num_predict"] == 8192 for item in model.requests)
            assert "copy_text" not in read_project(root)["nets"]
            good_run = page.locator("#run-select").input_value()
            good_evidence = read_json(root / "runs" / good_run / "constructor-attempts.json")
            assert good_evidence["attempts"][-1]["valid"]
            page.locator("#job-review").click()
            page.get_by_role("button", name="Add CDEN and open", exact=True).click()
            page.wait_for_function("document.querySelector('#network-select').value==='copy_text'")
            page.locator('[data-view="graph"]').click()
            page.locator("#graph-run").click()
            page.wait_for_function("document.querySelector('#run-select').value !== " + json.dumps(good_run))
            page.wait_for_function("document.querySelector('#run-status').textContent==='completed'", timeout=30000)
            assert "Coastal birds" in page.locator("#results-table").inner_text()
            assert not errors, errors
            report = {"status":"passed", "method":"Chromium, native Ollama HTTP fixture and spawned workers; no live Gemma inference",
                "checks":["Malformed syntax fails after two visible attempts", "Diagnostics retain full raw text and syntax location", "Retry preserves request and output budget", "Fresh repair receives the failed response", "Draft applies only on request and executes correctly"], "javascript_errors":errors}
            if os.environ.get("CONSTRUCTOR_BROWSER_REPORT"):
                Path(os.environ["CONSTRUCTOR_BROWSER_REPORT"]).write_text(json.dumps(report,indent=2)+"\n")
            browser.close()
    finally:
        for process, paused, stopped in app.processes.values():
            stopped.set(); paused.clear(); process.join(timeout=4)
            if process.is_alive(): process.terminate(); process.join(timeout=3)
        for host in (server, model): host.shutdown(); host.server_close()
