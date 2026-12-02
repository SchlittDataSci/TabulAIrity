const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { chromium } = require("playwright");
const output =
  process.env.TABULAIRITY_QA_OUTPUT ||
  path.resolve("validation/acceptance-browser");
fs.mkdirSync(output, { recursive: true });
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
  const errors = [],
    checks = [];
  page.on("pageerror", (e) => errors.push(e.message));
  const click = (id) => page.locator("#" + id).click();
  const view = (name) => page.locator(`[data-view="${name}"]`).click();
  try {
    await page.goto(process.env.TABULAIRITY_QA_URL);
    await page.locator("#workspace").waitFor();
    await view("fx");
    await click("new-fx");
    const source =
      'def newly_drafted(response, chatVars):\n    return response.lower()\nCHAT_FX={"newly_drafted":newly_drafted}\n';
    await page.locator("#fx-code").fill(source);
    await view("inputs");
    await view("fx");
    assert.equal(await page.locator("#fx-code").inputValue(), source);
    checks.push(
      "A new unsaved function survives navigation even when saved modules exist",
    );

    await view("models");
    await page.locator("#assistant-model").selectOption("gemma4:26b");
    const scores = [
      {
        model: "better-variant",
        score: 50,
        source: "https://example.org/benchmark",
        date: "2026-10-16",
      },
    ];
    await page.locator("#rankings-file").setInputFiles({
      name: "scores.json",
      mimeType: "application/json",
      buffer: Buffer.from(JSON.stringify(scores)),
    });
    await page.waitForFunction(
      () =>
        document.querySelector("#supervisor-model").value === "better-variant",
    );
    assert.equal(
      await page.locator("#assistant-model").inputValue(),
      "gemma4:26b",
    );
    await page
      .getByText("Model selection and public scores", { exact: true })
      .click();
    await click("recommend-roles");
    await page.waitForFunction(
      () =>
        document.querySelector("#assistant-model").value === "better-variant",
    );
    checks.push(
      "Supplied exact-alias rankings set automatic roles and retain a manual role until suggested defaults are explicitly requested",
    );

    await view("graph");
    await click("construct-network");
    await page.locator("#assistant-guide summary").click();
    await page
      .locator("#assistant-guide-text")
      .filter({ hasText: "Nested CDENs" })
      .waitFor();
    await page
      .locator("#assistant-request")
      .fill("Create a CDEN that returns the input text.");
    await click("dialog-submit");
    await page.locator("#dialog").waitFor({ state: "hidden" });
    await page.waitForFunction(
      () => document.querySelector("#run-status").textContent === "completed",
      {},
      { timeout: 30000 },
    );
    await click("job-review");
    const link = page
      .getByRole("link", { name: "Download drafting context" })
      .first();
    const [contextDownload] = await Promise.all([
      page.waitForEvent("download"),
      link.click(),
    ]);
    const context = JSON.parse(
      fs.readFileSync(await contextDownload.path(), "utf8"),
    );
    assert.equal(Object.keys(context.context.examples[0].networks).length, 6);
    assert.ok(context.prompt.includes("CDEN authoring guide"));
    await page
      .getByRole("button", { name: "Add CDEN and open" })
      .first()
      .click();
    await page.waitForFunction(
      () =>
        document.querySelector("#network-select").value ===
        "generated_workflow",
    );
    await click("graph-run");
    await page.waitForFunction(
      () => document.querySelector("#run-status").textContent === "completed",
      {},
      { timeout: 30000 },
    );
    assert.match(
      await page.locator("#results-table").innerText(),
      /Coastal birds/,
    );
    await page.reload();
    await page.locator("#workspace").waitFor();
    await view("review");
    assert.equal(
      await page
        .getByRole("button", { name: "Add CDEN and open" })
        .first()
        .isDisabled(),
      true,
    );
    checks.push(
      "Guide is readable in the drafter; actual drafting context is downloadable; applied graph exports real values; application remains recorded after reload",
    );

    await view("runs");
    const assistantRun = await page
      .locator("#run-select option")
      .filter({ hasText: " · assistant · " })
      .first()
      .getAttribute("value");
    await page.locator("#run-select").selectOption(assistantRun);
    await click("job-retry");
    assert.equal(
      await page.locator("#assistant-request").inputValue(),
      "Create a CDEN that returns the input text.",
    );
    await click("dialog-cancel");
    await page.locator("#run-select").selectOption("long-evidence");
    await page.locator('[data-run-tab="transcript"]').click();
    await page
      .locator("#transcript details")
      .first()
      .locator("summary")
      .click();
    assert.match(
      await page.locator("#transcript details").first().innerText(),
      /FULL_RESPONSE_END/,
    );
    const [full] = await Promise.all([
      page.waitForEvent("download"),
      click("download-transcript"),
    ]);
    const lines = fs
      .readFileSync(await full.path(), "utf8")
      .trim()
      .split("\n");
    assert.equal(lines.length, 750);
    for (let i = 0; i < 30; i++) {
      const last = await page.locator("#transcript").textContent();
      if (last.includes("evidence-749")) break;
      const prior = await page.locator("#transcript").textContent();
      await click("more-transcript");
      await page.waitForFunction(
        (old) =>
          document.querySelector("#transcript").textContent &&
          document.querySelector("#transcript").textContent !== old,
        prior,
      );
    }
    assert.match(
      await page.locator("#transcript").textContent(),
      /evidence-749/,
    );
    assert.ok((await page.locator("#transcript details").count()) <= 240);
    await page.locator('[data-run-tab="results"]').click();
    await click("results-next");
    await page
      .locator("#results-table")
      .filter({ hasText: "row-119" })
      .waitFor();
    await page.locator('[data-flag="0"]').click();
    assert.deepEqual(
      await page.locator("#flag-node option").allTextContents(),
      ["Start", "titles"],
    );
    await page.locator("#flag-node").selectOption("titles");
    await page.locator("#flag-reason").fill("Check this original run node");
    await click("dialog-submit");
    await page.locator("#dialog").waitFor({ state: "hidden" });
    checks.push(
      "All 750 transcript records remain accessible, a 20,000-character response is intact, result pagination reaches row 120, and flag targets come from the historical run",
    );
    await view("inputs");
    const large = {
      nodes: Array.from({ length: 200 }, (_, i) => ({
        key: i ? "step_" + i : "Start",
        prompt: "recall: value",
        persona: "",
        fx: "pass",
        tokens: 1,
      })),
      edges: Array.from({ length: 199 }, (_, i) => ({
        source: i ? "step_" + i : "Start",
        target: "step_" + (i + 1),
        fx: "null",
      })),
    };
    await page.locator("#cden-file").setInputFiles({
      name: "large.json",
      mimeType: "application/json",
      buffer: Buffer.from(JSON.stringify(large)),
    });
    await page.waitForFunction(
      () => document.querySelector("#network-select").value === "large",
    );
    await view("graph");
    assert.equal(await page.locator("#graph-world .node").count(), 200);
    await click("layout-graph");
    await page.locator('[data-node="step_199"]').press("Enter");
    assert.equal(await page.locator("#inspector h2").innerText(), "step_199");
    await click("validate-graph");
    await page
      .locator("#validation-report")
      .filter({ hasText: "Ready to run" })
      .waitFor();
    checks.push(
      "A synthetic 200-node graph imports, renders, arranges, validates, and supports keyboard selection",
    );
    assert.deepEqual(errors, []);
    const report = {
      status: "passed",
      checks,
      errors,
      method:
        "Real Chromium and actual backend with deterministic HTTP model fixture; no semantic LLM evaluation.",
    };
    fs.writeFileSync(
      path.join(output, "acceptance-results.json"),
      JSON.stringify(report, null, 2),
    );
    console.log(JSON.stringify(report, null, 2));
  } catch (e) {
    fs.writeFileSync(
      path.join(output, "failure.json"),
      JSON.stringify({ error: e.stack, errors }, null, 2),
    );
    await page.screenshot({
      path: path.join(output, "failure.png"),
      fullPage: true,
    });
    throw e;
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
