const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { chromium } = require("playwright");
const output =
  process.env.TABULAIRITY_QA_OUTPUT || path.resolve("validation/atoms-browser");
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
  const save = async () => {
    const response = page.waitForResponse(
      (r) =>
        r.request().method() === "PUT" && /\/api\/projects\//.test(r.url()),
    );
    await click("save-project");
    await response;
    await page.waitForFunction(
      () => document.querySelector("#save-state").textContent === "Saved",
    );
  };
  const submit = async () => {
    await click("dialog-submit");
    await page.locator("#dialog").waitFor({ state: "hidden" });
  };
  const doc = async () => {
    const id = await page.locator("#project-select").inputValue();
    return (
      await (
        await page.request.get(
          process.env.TABULAIRITY_QA_URL + "/api/projects/" + id,
        )
      ).json()
    ).project;
  };
  const finish = () =>
    page.waitForFunction(
      () => document.querySelector("#run-status").textContent === "completed",
      {},
      { timeout: 40000 },
    );
  const add = async (name, variable) => {
    await click("add-atom");
    await click("dialog-submit");
    await page.locator("#atom-instance").waitFor();
    await page.locator("#atom-instance").fill(name);
    await page.locator("#atom-value-0").fill(variable);
    await submit();
  };
  try {
    await page.goto(process.env.TABULAIRITY_QA_URL);
    await page.locator("#workspace").waitFor();
    let initial = await doc();
    assert.deepEqual(initial.routes, []);
    assert.equal(initial.settings.assistant, "");
    await view("atoms");
    assert.equal(await page.locator("[data-atom]").count(), 1);
    assert.match(
      await page.locator("[data-atom]").innerText(),
      /4 model steps/,
    );
    await page
      .getByRole("button", { name: "Inspect steps", exact: true })
      .click();
    assert.match(await page.locator("#dialog").innerText(), /analyse/);
    await submit();
    checks.push(
      "Empty routes and model roles; prompt atom exposes four inspectable stages",
    );
    await view("models");
    await click("discover-open");
    const rows = page.locator("#endpoint-table tbody tr");
    while ((await rows.count()) > 1)
      await rows.last().locator(".endpoint-remove").click();
    await rows.first().locator(".endpoint-kind").selectOption("lmstudio");
    await rows
      .first()
      .locator(".endpoint-url")
      .fill(process.env.TABULAIRITY_QA_BACKEND);
    await submit();
    assert.equal(
      await page.locator("#assistant-model").inputValue(),
      "fixture-model",
    );
    await save();
    const beforeTrial = await doc();
    checks.push(
      "Backend discovery works with a bare host and port; no preferred model injected",
    );
    await view("atoms");
    await page.getByRole("button", { name: "Try atom", exact: true }).click();
    await page
      .locator("#atom-try-0")
      .fill("Summarise [text] as JSON. Browser trial " + Date.now());
    await submit();
    await finish();
    assert.match(
      await page.locator("#results-table").innerText(),
      /preserve uncertainty/,
    );
    assert.match(await page.locator("#run-stats").innerText(), /4/);
    assert.deepEqual((await doc()).nets, beforeTrial.nets);
    checks.push(
      "Atom trial returns final revision, records model calls, and leaves the working graph unchanged",
    );
    await view("graph");
    await click("new-network");
    await page.locator("#new-network-name").fill("laboratory");
    await submit();
    await add("improve_prompt", "text");
    assert.equal(await page.locator("#graph-world .node").count(), 2);
    await click("undo-edit");
    assert.equal(await page.locator("#graph-world .node").count(), 1);
    await click("redo-edit");
    assert.equal(await page.locator("#graph-world .node").count(), 2);
    await click("atom-toggle");
    assert.equal(await page.locator("#graph-world .node").count(), 8);
    await page.screenshot({ path: path.join(output, "atom-expanded.png") });
    await click("atom-toggle");
    await add("improve_prompt", "improve_prompt");
    assert.equal(await page.locator("#graph-world .node").count(), 3);
    assert.match(
      await page.locator("#inspector").innerText(),
      /improve_prompt_2/,
    );
    await save();
    let inserted = await doc();
    assert.equal(inserted.nets.laboratory.atom_instances.length, 2);
    const groups = inserted.nets.laboratory.atom_instances;
    assert.equal(
      groups[0].members.some((x) => groups[1].members.includes(x)),
      false,
    );
    await page.screenshot({ path: path.join(output, "atom-collapsed.png") });
    checks.push(
      "Insert twice, inspect internals, collapse, undo and redo; internal names never collide",
    );
    await view("inputs");
    await page.locator("#input-file").setInputFiles({
      name: "one.txt",
      mimeType: "text/plain",
      buffer: Buffer.from(
        "Summarise [text] as JSON. Chained trial " + Date.now(),
      ),
    });
    await view("graph");
    await page.locator("#network-select").selectOption("laboratory");
    await click("graph-run");
    await finish();
    assert.match(
      await page.locator("#results-table").innerText(),
      /preserve uncertainty/,
    );
    checks.push("Two chained atoms run as an ordinary CDEN using a text input");
    await view("graph");
    await page.locator('[data-node="improve_prompt_2"]').focus();
    await page.keyboard.press("Enter");
    await click("atom-remove");
    assert.equal(await page.locator("#graph-world .node").count(), 2);
    await click("undo-edit");
    assert.equal(await page.locator("#graph-world .node").count(), 3);
    await view("models");
    await page.locator("#routes-file").setInputFiles({
      name: "google.csv",
      mimeType: "text/csv",
      buffer: Buffer.from(
        "model,route,ip,key_env\ngoogle,gemini/gemini-2.5-pro,remote,GEMINI_API_KEY\n",
      ),
    });
    await page.waitForFunction(
      () =>
        document.querySelector('#routes-table input[data-field="model"]')
          ?.value === "google",
    );
    assert.equal(
      await page.locator('#routes-table input[data-field="ip"]').inputValue(),
      "remote",
    );
    checks.push(
      "Remove and undo an atom; import a Gemini remote route through the visible file control",
    );
    await view("graph");
    await page.locator("#network-select").selectOption("main");
    await page.locator(".network-actions > summary").click();
    await click("save-atom");
    await page.locator("#atom-save-name").fill("catalog_atom");
    await page.locator("#atom-save-title").fill("Catalog atom");
    await page.locator("#atom-save-output").selectOption("titles");
    await submit();
    await page
      .locator('[data-atom="catalog_atom"]')
      .getByRole("button", { name: "Insert into CDEN", exact: true })
      .click();
    await page.locator("#atom-instance").fill("catalog_block");
    await page.locator("#atom-value-0").fill("text");
    await submit();
    await save();
    const nestedDoc = await doc();
    const privateName = nestedDoc.nets.main.atom_instances[0].networks[0];
    assert.equal(
      await page
        .locator(`#network-select option[value="${privateName}"]`)
        .count(),
      0,
    );
    await click("atom-toggle");
    await page.locator('[data-node="catalog_block__titles"]').focus();
    await page.keyboard.press("Enter");
    await click("open-nested");
    assert.equal(
      await page.locator("#network-select").inputValue(),
      privateName,
    );
    await page.locator("#network-select").selectOption("main");
    assert.equal(
      await page
        .locator(`#network-select option[value="${privateName}"]`)
        .count(),
      0,
    );
    checks.push(
      "Save a nested CDEN as an atom, insert it, and inspect its private helper without cluttering the CDEN selector",
    );
    await view("atoms");
    await page.setViewportSize({ width: 900, height: 900 });
    await page.screenshot({ path: path.join(output, "atoms-compact.png") });
    assert.ok(await page.locator("[data-atom]").first().isVisible());
    assert.deepEqual(errors, []);
    fs.writeFileSync(
      path.join(output, "report.json"),
      JSON.stringify({ checks, errors, passed: true }, null, 2),
    );
    console.log(JSON.stringify({ checks, errors, passed: true }, null, 2));
  } catch (error) {
    await page.screenshot({ path: path.join(output, "failure.png") });
    fs.writeFileSync(
      path.join(output, "report.json"),
      JSON.stringify(
        { checks, errors, error: String(error), passed: false },
        null,
        2,
      ),
    );
    throw error;
  } finally {
    await browser.close();
  }
})().catch((error) => {
  console.error(error);
  process.exit(1);
});
