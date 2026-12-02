"""Optional real-browser smoke test: BROWSER_EXECUTABLE=/path/to/chrome pytest."""

import json
import os
from pathlib import Path
import threading
from http.server import ThreadingHTTPServer

import pytest
from tabulairity.workbench import Workbench, Handler
from test_workbench import Backend

pytestmark = pytest.mark.skipif(
    not os.environ.get("BROWSER_EXECUTABLE"),
    reason="Set BROWSER_EXECUTABLE for real-browser checks",
)


def test_gui_build_batch_pause_results_review_fx_and_export(tmp_path):
    from playwright.sync_api import sync_playwright

    app = Workbench(tmp_path / "projects")
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.app = app
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    backend = ThreadingHTTPServer(("127.0.0.1", 0), Backend)
    backend.requests = []
    backend_thread = threading.Thread(target=backend.serve_forever, daemon=True)
    backend_thread.start()
    errors = []
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(
                executable_path=os.environ["BROWSER_EXECUTABLE"],
                headless=True,
                args=[
                    "--no-sandbox",
                    "--disable-dev-shm-usage",
                    "--use-gl=angle",
                    "--use-angle=swiftshader",
                    "--disable-features=Vulkan",
                    "--no-zygote",
                    "--single-process",
                ],
            )
            page = browser.new_page(
                viewport={"width": 1440, "height": 1024}, accept_downloads=True
            )
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(f"http://127.0.0.1:{server.server_port}")
            page.locator("#workspace").wait_for(state="visible")
            assert page.locator('#cden-pools [data-pool="internal"] button').count() == 4
            assert page.locator('#cden-pools [data-pool="samples"] button').count() == 6
            page.locator("#new-project").click()
            page.locator("#new-project-title").fill("Browser catalog")
            page.locator("#dialog-submit").click()
            page.locator("#dialog").wait_for(state="hidden")
            page.locator("#workspace").wait_for(state="visible")
            project_id = page.locator("#project-select").input_value()
            assert project_id
            assert page.locator("#network-select optgroup").count() == 3
            page.locator("#network-select").select_option("workbench_prompt")
            assert page.locator("#internal-warning").is_visible()
            assert page.locator("#graph-world .node").count() == 8
            page.locator("#network-select").select_option("main")
            page.locator('[data-node="titles"]').press("Enter")
            assert page.locator("#expand-net").input_value() == "book"
            page.locator("#expand-policy").select_option("keep")
            page.locator("#save-project").click()
            page.locator("#layout-graph").click()
            page.locator('[data-view="inputs"]').click()
            paths = []
            for name, text in [
                (
                    "Daily_Report_01.csv",
                    'text\n"[""Bird guides"", ""Garden books""]"\n',
                ),
                ("Daily_Report_02.csv", 'text\n"[""Maps""]"\n'),
            ]:
                path = tmp_path / name
                path.write_text(text)
                paths.append(str(path))
            page.locator("#input-file").set_input_files(paths)
            page.wait_for_function(
                "document.querySelector('#input-info').textContent.includes('Daily_Report_02')"
            )
            page.locator("#input-pattern").fill("Daily_Report_*.csv")
            page.locator("#set-input-pattern").click()
            page.wait_for_function(
                "document.querySelector('#input-info').textContent.includes('Daily_Report_01') && document.querySelector('#input-info').textContent.includes('Daily_Report_02')"
            )
            page.locator('[data-view="runs"]').click()
            page.locator("#run-start").click()
            page.wait_for_function(
                "document.querySelector('#run-select').value.length>0"
            )
            page.locator("#run-pause").click()
            page.wait_for_function(
                "document.querySelector('#run-status').textContent==='paused'"
            )
            page.locator("#run-resume").click()
            page.wait_for_function(
                "document.querySelector('#run-status').textContent==='completed'",
                timeout=25000,
            )
            assert page.locator("#results-table tbody tr").count() == 3
            assert page.locator("#run-stats").inner_text().startswith("0")
            extraction_run = page.locator("#run-select").input_value()
            page.locator('[data-flag="0"]').click()
            page.locator("#flag-reason").fill(
                "Check the synthetic title against the input"
            )
            page.locator("#dialog-submit").click()
            page.wait_for_function(
                "document.querySelector('[data-flag=\"0\"]').textContent==='Flagged'"
            )
            with page.expect_download() as download_info:
                page.locator("#export-csv").click()
            download = download_info.value
            csv_path = tmp_path / "output.csv"
            download.save_as(csv_path)
            assert "Bird guides" in csv_path.read_text()
            page.locator('[data-run-tab="transcript"]').click()
            assert page.locator("#transcript details").count() > 0
            page.locator("#transcript details").first.locator("summary").click()
            assert page.locator("#transcript pre").count() > 0
            page.locator('[data-view="models"]').click()
            page.locator("#add-route").click()
            for field, value in [
                ("model", "gemma4:26b"),
                ("route", "openai/mock-model"),
                ("ip", f"http://127.0.0.1:{backend.server_port}/v1"),
            ]:
                page.locator(f'#routes-table input[data-field="{field}"]').fill(value)
            page.locator("#save-project").click()
            page.locator('[data-view="review"]').click()
            page.locator("#review-run").select_option(extraction_run)
            page.locator("#supervisor-review").click()
            page.wait_for_function(
                "document.querySelector('#run-select').value !== "
                + json.dumps(extraction_run)
            )
            page.wait_for_function(
                "document.querySelector('#run-status').textContent==='completed'",
                timeout=25000,
            )
            page.locator('[data-view="review"]').click()
            page.wait_for_function(
                "document.querySelector('#draft-list').textContent.includes('Reviewed')",
                timeout=10000,
            )
            page.locator('[data-view="fx"]').click()
            page.locator("#new-fx").click()
            page.locator("#fx-code").fill(
                'def trim(response, chatVars):\n    return response.strip()\n\nCHAT_FX={"trim":trim}\n'
            )
            page.locator("#save-fx").click()
            page.locator("#fx-save-name").fill("cleaners.py")
            page.locator("#dialog-submit").click()
            page.wait_for_function(
                "document.querySelector('#test-fx-name').value==='trim'"
            )
            page.locator("#trust-fx").check()
            previous_run = page.locator("#run-select").input_value()
            page.locator("#test-fx").click()
            page.wait_for_function(
                "document.querySelector('#run-select').value !== "
                + json.dumps(previous_run)
            )
            page.wait_for_function(
                "document.querySelector('#run-status').textContent==='completed'",
                timeout=25000,
            )
            page.locator('[data-view="graph"]').click()
            page.screenshot(path=str(tmp_path / "desktop.png"), full_page=True)
            # Mobile layout keeps all controls accessible without a desktop wrapper.
            page.set_viewport_size({"width": 390, "height": 844})
            assert page.locator('[data-view="graph"]').is_visible()
            assert page.evaluate(
                "document.documentElement.scrollWidth <= window.innerWidth"
            )
            page.screenshot(path=str(tmp_path / "mobile.png"), full_page=True)
            page.set_viewport_size({"width": 1440, "height": 1024})
            with page.expect_download() as download_info:
                page.locator("#export-project").click()
            assert download_info.value.suggested_filename.endswith(".zip")
            assert errors == []
            Path(os.environ.get("UI_QA_OUTPUT", str(tmp_path))).mkdir(
                parents=True, exist_ok=True
            )
            for name in ("desktop.png", "mobile.png"):
                import shutil

                destination = Path(os.environ.get("UI_QA_OUTPUT", str(tmp_path))) / name
                if destination.resolve() != (tmp_path / name).resolve():
                    shutil.copy2(tmp_path / name, destination)
            browser.close()
    finally:
        for process, paused, stopped in app.processes.values():
            stopped.set()
            paused.clear()
            process.join(timeout=5)
            if process.is_alive():
                process.terminate()
                process.join()
        server.shutdown()
        server.server_close()
        thread.join()
        backend.shutdown()
        backend.server_close()
        backend_thread.join()
