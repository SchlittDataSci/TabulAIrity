const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { chromium } = require("playwright");
const output =
  process.env.TABULAIRITY_QA_OUTPUT || path.resolve("validation/usability");
fs.mkdirSync(output, { recursive: true });
const checks = [],
  errors = [],
  httpErrors = [],
  metrics = {};
(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.BROWSER_EXECUTABLE,
    headless: true,
    args: [
      "--no-sandbox",
      "--disable-dev-shm-usage",
      "--disable-gpu",
      "--no-zygote",
      "--single-process",
    ],
  });
  const page = await browser.newPage({
    viewport: { width: 1440, height: 1000 },
    acceptDownloads: true,
  });
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("response", (r) => {
    if (r.status() >= 400)
      httpErrors.push({ url: r.url(), status: r.status() });
  });
  const click = async (id) => page.locator("#" + id).click();
  const submit = async () => {
    await click("dialog-submit");
    await page.locator("#dialog").waitFor({ state: "hidden" });
  };
  const view = async (name) => page.locator(`[data-view="${name}"]`).click();
  const network = async (name) =>
    page.locator("#network-select").selectOption(name);
  const complete = async () => {
    await page.waitForFunction(
      () => document.querySelector("#run-status").textContent === "completed",
      {},
      { timeout: 30000 },
    );
  };
  try {
    await page.goto(process.env.TABULAIRITY_QA_URL);
    await page.locator("#workspace").waitFor();
    metrics.desktopGraph = await page.locator("#graph").boundingBox();
    assert.ok(metrics.desktopGraph.y < 450);
    assert.ok(metrics.desktopGraph.y + metrics.desktopGraph.height < 1000);
    await page.screenshot({ path: path.join(output, "editor-desktop.png") });
    const preview = (await page.content())
      .replace(/<script[^>]*>[\s\S]*?<\/script>/g, "")
      .replace(
        '<link rel="stylesheet" href="/style.css">',
        "<style>" +
          fs.readFileSync(
            path.join(__dirname, "../tabulairity/web/style.css"),
            "utf8",
          ) +
          "</style>",
      )
      .replace(
        "</body>",
        '<div style="position:fixed;bottom:12px;right:16px;z-index:200;padding:8px 12px;background:#fff;border:1px solid #d6cbdf;border-radius:5px;font:12px system-ui;color:#54346f">Appearance preview · controls inactive</div></body>',
      );
    fs.writeFileSync(
      path.join(output, "Workbench-Theme-Preview.html"),
      preview,
    );
    await page.locator("#cden-library summary").click();
    for (const [pool, count] of [
      ["user", 0],
      ["samples", 6],
      ["internal", 4],
    ])
      assert.equal(
        await page.locator(`[data-pool="${pool}"] .pool-network`).count(),
        count,
      );
    await page.locator("#library-search").fill("triage");
    assert.equal(await page.locator(".pool-network:visible").count(), 1);
    await page.locator("#library-search").fill("");
    await page.locator('.pool-network[data-network="nested_groups"]').click();
    assert.equal(
      await page.locator("#cden-library").getAttribute("open"),
      null,
    );
    await click("use-example");
    await page
      .locator("#input-info")
      .filter({ hasText: "groups.json" })
      .waitFor();
    await view("graph");
    await page.locator('[data-node="groups"]').press("Enter");
    assert.equal(
      await page.locator("#expand-net").inputValue(),
      "nested_group",
    );
    await click("open-nested");
    assert.equal(
      await page.locator("#network-select").inputValue(),
      "nested_group",
    );
    await network("nested_groups");
    await click("graph-run");
    await complete();
    assert.equal(await page.locator("#results-table tbody tr").count(), 3);
    checks.push(
      "Find a sample, navigate into a nested CDEN, run two-level nesting, and inspect 3 output rows",
    );

    await view("graph");
    await click("new-network");
    await page.locator("#new-network-name").fill("manual_workflow");
    await submit();
    await click("add-node");
    await page.locator("#new-node-name").fill("extract_value");
    await submit();
    assert.equal(await page.locator("#graph-world .node").count(), 2);
    assert.equal(await page.locator("#graph-world .edge").count(), 1);
    await page.locator("#inspect-prompt").fill("recall: [text]");
    await page.locator("#inspect-persona").fill("");
    await click("validate-graph");
    await page
      .locator("#validation-report")
      .filter({ hasText: "Ready to run" })
      .waitFor();
    await page.locator(".edge-hit").press("Enter");
    await click("delete-selection");
    await click("validate-graph");
    await page
      .locator("#validation-report")
      .filter({ hasText: "Connect these nodes to Start" })
      .waitFor();
    await click("undo-edit");
    assert.equal(await page.locator("#graph-world .edge").count(), 1);
    await click("redo-edit");
    assert.equal(await page.locator("#graph-world .edge").count(), 0);
    await click("undo-edit");
    await page.locator('[data-node="extract_value"]').press("Space");
    await click("delete-selection");
    assert.equal(await page.locator("#graph-world .node").count(), 1);
    await click("undo-edit");
    assert.equal(await page.locator("#graph-world .node").count(), 2);
    await page.locator('[data-node="Start"]').press("Enter");
    assert.equal(await page.locator("#delete-selection").isDisabled(), true);
    await click("add-edge");
    await page.locator("#edge-from").selectOption("extract_value");
    await page.locator("#edge-to").selectOption("Start");
    await click("dialog-submit");
    assert.match(await page.locator("#dialog-error").innerText(), /cycle/);
    await click("dialog-cancel");
    await click("save-project");
    await click("graph-run");
    await complete();
    assert.ok((await page.locator("#results-table tbody tr").count()) > 0);
    assert.match(
      await page.locator("#results-table").innerText(),
      /Coastal birds/,
    );
    assert.doesNotMatch(
      await page.locator("#results-table").innerText(),
      /undefined/,
    );
    checks.push(
      "Create a CDEN, auto-connect a node, edit, validate, reject a cycle, undo/redo connection and node deletion, protect Start, save and run",
    );

    await view("graph");
    await click("construct-network");
    assert.equal(await page.locator("#assistant-kind").inputValue(), "cden");
    assert.equal(
      await page.locator("#assistant-node-label").isVisible(),
      false,
    );
    await page
      .locator("#assistant-request")
      .fill("Create a workflow that returns the input text.");
    await click("dialog-submit");
    assert.match(
      await page.locator("#dialog-error").innerText(),
      /Add a route/,
    );
    await click("assistant-model-settings");
    assert.equal(await page.locator("#dialog").isVisible(), false);
    await click("add-route");
    for (const [field, value] of Object.entries({
      model: "gemma4:26b",
      route: "openai/mock-model",
      ip: process.env.TABULAIRITY_QA_MODEL_URL,
    }))
      await page.locator(`#routes-table [data-field="${field}"]`).fill(value);
    await click("save-project");
    await view("graph");
    await click("construct-network");
    assert.match(
      await page.locator("#assistant-request").inputValue(),
      /returns the input text/,
    );
    await submit();
    await complete();
    await page.locator("#job-review").waitFor();
    await click("job-review");
    await page.getByRole("button", { name: "Add CDEN and open" }).click();
    await page.waitForFunction(
      () =>
        document.querySelector("#network-select").value ===
        "generated_workflow",
    );
    assert.equal(await page.locator("#graph-world .node").count(), 2);
    assert.equal(await page.locator("#graph-world .edge").count(), 1);
    await click("validate-graph");
    await page
      .locator("#validation-report")
      .filter({ hasText: "Ready to run" })
      .waitFor();
    await click("graph-run");
    await complete();
    assert.ok((await page.locator("#results-table tbody tr").count()) > 0);
    assert.match(
      await page.locator("#results-table").innerText(),
      /Coastal birds/,
    );
    assert.doesNotMatch(
      await page.locator("#results-table").innerText(),
      /undefined/,
    );
    checks.push(
      "Constructor: missing-route recovery preserves request; real HTTP model fixture produces a draft; review, apply, open, validate and execute it",
    );

    await view("graph");
    await click("construct-network");
    await submit();
    await complete();
    await click("job-review");
    await page
      .getByRole("button", { name: "Add CDEN and open" })
      .first()
      .click();
    await page.waitForFunction(
      () =>
        document.querySelector("#network-select").value ===
        "generated_workflow_2",
    );
    assert.equal(
      await page
        .locator('#network-select option[value="generated_workflow"]')
        .count(),
      1,
    );
    checks.push(
      "Applying a second generated CDEN with the same name preserves the first and opens the new copy",
    );

    await network("main");
    await page.locator('[data-node="titles"]').press("Enter");
    await page.locator("#inspector details summary").click();
    await page.locator("#inspect-extra").fill("{broken");
    await page.locator("#inspect-extra").press("Tab");
    await page.locator("#inspect-json-error").waitFor();
    await click("save-project");
    await page
      .locator("#toast")
      .filter({ hasText: "Correct the invalid JSON" })
      .waitFor();
    await page.locator("#inspect-extra").fill("{}");
    await page.locator("#inspect-extra").press("Tab");
    await click("save-project");
    const projectId = await page.locator("#project-select").inputValue();
    const [download] = await Promise.all([
      page.waitForEvent("download"),
      click("export-project"),
    ]);
    await download.saveAs(path.join(output, "study-project.zip"));
    await page.reload();
    await page.locator("#workspace").waitFor();
    assert.equal(
      await page
        .locator('#network-select option[value="generated_workflow_2"]')
        .count(),
      1,
    );
    checks.push(
      "Invalid JSON is identified next to the field; correction saves; exported and reloaded projects retain constructed CDENs",
    );
    await view("fx");
    await click("new-fx");
    const code =
      'def tidy(response, chatVars):\n    return response.strip()\n\nCHAT_FX={"tidy":tidy}\n';
    await page.locator("#fx-code").fill(code);
    await view("inputs");
    await view("fx");
    assert.equal(await page.locator("#fx-code").inputValue(), code);
    await click("save-fx");
    await page.locator("#fx-save-name").fill("tidy.py");
    await submit();
    checks.push(
      "Function edits survive navigation to another view and save as an importable module",
    );
    await view("graph");
    await network("main");

    for (const size of [
      { width: 1280, height: 800 },
      { width: 1024, height: 768 },
      { width: 390, height: 844 },
    ]) {
      await page.setViewportSize(size);
      await view("graph");
      await click("fit-graph");
      const overflow = await page.evaluate(
        () => document.documentElement.scrollWidth > innerWidth + 2,
      );
      assert.equal(overflow, false, `horizontal overflow at ${size.width}`);
      await page.screenshot({
        path: path.join(output, `editor-${size.width}.png`),
        fullPage: true,
      });
      const graphBox = await page.locator("#graph").boundingBox();
      if (size.width >= 851)
        assert.ok(
          graphBox.y + graphBox.height < size.height,
          `graph below fold at ${size.width}`,
        );
      metrics["viewport" + size.width] = {
        graph: graphBox,
        horizontalOverflow: overflow,
      };
    }
    await page.emulateMedia({ reducedMotion: "reduce" });
    await page.setViewportSize({ width: 1440, height: 1000 });
    await click("layout-graph");
    await page.locator('[data-node="titles"]').press("Enter");
    await page.screenshot({ path: path.join(output, "editor-final.png") });
    checks.push(
      "Layouts at 1440, 1280, 1024 and 390 pixels; keyboard node/connection selection; reduced-motion arrangement",
    );
    assert.deepEqual(errors, []);
    assert.deepEqual(httpErrors, []);
    const report = {
      status: "passed",
      method:
        "Scripted real Chromium task study with deterministic local HTTP model responses; no human participants and no real-model quality evaluation.",
      checks,
      metrics,
      errors,
      httpErrors,
      projectId,
    };
    fs.writeFileSync(
      path.join(output, "study-results.json"),
      JSON.stringify(report, null, 2),
    );
    console.log(JSON.stringify(report, null, 2));
  } catch (error) {
    await page.screenshot({
      path: path.join(output, "failure.png"),
      fullPage: true,
    });
    fs.writeFileSync(
      path.join(output, "failure.json"),
      JSON.stringify({ error: error.stack, errors, httpErrors }, null, 2),
    );
    throw error;
  } finally {
    await browser.close();
  }
})().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
