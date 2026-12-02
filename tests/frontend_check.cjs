const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { JSDOM, VirtualConsole } = require('jsdom');
const source = process.env.TABULAIRITY_QA_ASSETS || path.join(__dirname, '../tabulairity/web');
const output = process.env.TABULAIRITY_QA_OUTPUT || path.resolve('qa-results');
fs.mkdirSync(output, { recursive: true });
const base = process.env.TABULAIRITY_QA_URL || 'http://127.0.0.1:8765';
const errors = [];
const requests = [];
const checks = [];
const consoleOutput = new VirtualConsole();
consoleOutput.on('jsdomError', error => {
  if (!error.message.includes('Not implemented: navigation')) errors.push(error.message);
});
const dom = new JSDOM(fs.readFileSync(path.join(source, 'index.html'), 'utf8'), {
  url: base, runScripts: 'outside-only', pretendToBeVisual: true,
  virtualConsole: consoleOutput,
});
const w = dom.window;
const $ = id => w.document.getElementById(id);
w.fetch = async (url, options = {}) => {
  const response = await fetch(new URL(url, base), options);
  requests.push({ url: String(url), status: response.status, method: options.method || 'GET' });
  return response;
};
w.structuredClone = structuredClone;
w.ResizeObserver = class { observe() {} disconnect() {} };
w.HTMLDialogElement.prototype.showModal = function () { this.setAttribute('open', ''); };
w.HTMLDialogElement.prototype.close = function () { this.removeAttribute('open'); };
Object.defineProperty(w.HTMLElement.prototype, 'clientWidth', { get() { return 900; } });
Object.defineProperty(w.HTMLElement.prototype, 'clientHeight', { get() { return 570; } });
Object.defineProperty(w.SVGElement.prototype, 'clientWidth', { get() { return 900; } });
Object.defineProperty(w.SVGElement.prototype, 'clientHeight', { get() { return 570; } });
w.addEventListener('error', event => errors.push(event.message));
const pause = ms => new Promise(resolve => setTimeout(resolve, ms));
async function waitFor(test, label, timeout = 20000) {
  const deadline = Date.now() + timeout;
  while (Date.now() < deadline) {
    if (test()) return;
    await pause(30);
  }
  throw new Error('Timed out: ' + label + '; toast=' + $('toast').textContent);
}
function change(id, value) {
  $(id).value = value;
  $(id).dispatchEvent(new w.Event('change', { bubbles: true }));
}
async function click(id) {
  const element = $(id);
  assert.ok(element, 'Missing control: ' + id);
  if (element.onclick) await element.onclick(new w.MouseEvent('click', { bubbles: true }));
  else element.click();
}
async function submit() {
  await $('dialog-form').onsubmit({ preventDefault() {} });
  assert.equal($('dialog').open, false, $('toast').textContent);
}
function view(name) { w.document.querySelector(`[data-view="${name}"]`).click(); }
function snapshot(name) {
  const clone = w.document.documentElement.cloneNode(true);
  clone.querySelectorAll('script').forEach(element => element.remove());
  clone.querySelectorAll('link[rel="stylesheet"]').forEach(element => element.remove());
  const style = w.document.createElement('style');
  style.textContent = fs.readFileSync(path.join(source, 'style.css'), 'utf8');
  clone.querySelector('head').append(style);
  fs.writeFileSync(path.join(output, `qa-${name}.html`), '<!doctype html>' + clone.outerHTML);
}

(async () => {
  try {
    await w.eval('(async () => { "use strict";\n' + fs.readFileSync(path.join(source, 'app.js'), 'utf8') + '\n})()');
    await waitFor(() => requests.some(r => r.url === '/api/projects'), 'initial project list');
    await waitFor(() => !$('workspace').hidden && $('cden-pools').children.length === 3, 'first-launch example workspace');
    assert.equal(w.document.querySelectorAll('[data-pool="internal"] .pool-network').length, 4);
    assert.equal(w.document.querySelectorAll('[data-pool="samples"] .pool-network').length, 6);
    assert.equal(w.document.querySelectorAll('[data-pool="user"] .pool-network').length, 0);
    checks.push('first launch opens the example workspace with all three visible pools');
    await click('new-project');
    $('new-project-title').value = 'Completion QA';
    await submit();
    assert.equal($('workspace').hidden, false);
    const id = $('project-select').value;
    assert.ok(id);
    assert.equal($('network-select').querySelectorAll('optgroup').length, 3);
    change('network-select', 'workbench_prompt');
    assert.equal($('internal-warning').hidden, false);
    assert.equal($('graph-world').querySelectorAll('.node').length, 8);
    change('network-select', 'main');
    assert.equal($('auto-review').checked, false);
    checks.push('project creation; three pools; internal warning; review defaults off');
    snapshot('graph');
    change('network-select', 'workbench_prompt');
    await click('duplicate-internal');
    $('duplicate-name').value = 'my_prompt_improver';
    await submit();
    assert.equal($('internal-warning').hidden, true);
    assert.equal(w.document.querySelectorAll('[data-pool="user"] .pool-network').length, 1);
    await click('save-project');
    const saved = await (await fetch(`${base}/api/projects/${id}`)).json();
    assert.equal(saved.project.workbench_workflows.prompt, 'workbench_prompt');
    assert.equal(saved.project.nets.workbench_prompt.pool, 'internal');
    assert.equal(saved.project.nets.my_prompt_improver.pool, 'user');
    checks.push('internal CDEN warning and duplication keep the GUI workflow mapped to its original');

    for (const [name, expectedRows] of [['nested_groups', 3], ['article_triage', 2]]) {
      w.document.querySelector(`.pool-network[data-network="${name}"]`).click();
      assert.equal($('network-select').value, name);
      await click('use-example');
      await waitFor(() => $('input-info').textContent.includes(name === 'nested_groups' ? 'groups.json' : 'triage.csv'), 'sample input preview');
      view('runs');
      await click('run-start');
      await waitFor(() => $('run-status').textContent === 'completed', name + ' sample run');
      assert.equal($('results-table').querySelectorAll('tbody tr').length, expectedRows);
      assert.match($('run-stats').textContent, /^0/);
    }
    checks.push('visible example selection configures real inputs and runs two-level nesting and conditional branches without models');
    view('graph');
    change('network-select', 'main');
    await click('use-example');
    view('graph');
    await click('add-bundled');
    const refreshed = await (await fetch(`${base}/api/projects/${id}`)).json();
    assert.equal(refreshed.project.nets.my_prompt_improver.pool, 'user');
    assert.equal(Object.keys(refreshed.project.nets).length, 11);
    checks.push('adding bundled CDENs preserves user copies and creates no duplicate defaults');

    for (const name of ['join_source', 'join_target']) {
      await click('new-network');
      $('new-network-name').value = name;
      await submit();
    }
    await click('weld-net');
    $('weld-up').value = 'join_target';
    $('weld-node').value = 'Start';
    $('weld-down').value = 'join_source';
    await submit();
    assert.equal($('graph-world').querySelectorAll('.node').length, 2);
    change('network-select', 'main');
    checks.push('GUI CDEN creation and graph welding through the real backend');

    view('inputs');
    await waitFor(() => $('input-info').textContent.includes('catalog.json'), 'input preview');
    Object.defineProperty($('input-file'), 'files', { configurable: true, value: [
      { name: 'Daily_Report_01.csv', text: async () => 'text\n"[""Bird guides"", ""Garden books""]"\n' },
      { name: 'Daily_Report_02.csv', text: async () => 'text\n"[""Maps""]"\n' },
    ] });
    await $('input-file').onchange({ target: $('input-file') });
    $('input-pattern').value = 'Daily_Report_*.csv';
    await click('set-input-pattern');
    assert.match($('input-info').textContent, /Daily_Report_01.*Daily_Report_02/);
    checks.push('batch upload and sorted glob input preview');

    view('runs');
    await click('run-start');
    const extraction = $('run-select').value;
    assert.ok(extraction);
    await click('run-pause');
    assert.equal($('run-status').textContent, 'paused');
    await click('run-resume');
    await waitFor(() => $('run-status').textContent === 'completed', 'extraction run');
    assert.equal($('results-table').querySelectorAll('tbody tr').length, 3);
    assert.match($('run-stats').textContent, /^0/);
    const flag = $('results-table').querySelector('[data-flag="0"]');
    flag.click();
    $('flag-reason').value = 'Verify the title against the supplied synthetic input';
    await submit();
    assert.equal($('results-table').querySelector('[data-flag="0"]').textContent, 'Flagged');
    const csv = await fetch(`${base}/api/projects/${id}/runs/${extraction}/csv`);
    assert.equal(csv.status, 200);
    assert.match(await csv.text(), /Bird guides/);
    w.document.querySelector('[data-run-tab="transcript"]').click();
    assert.ok($('transcript').querySelectorAll('details').length > 0);
    checks.push('pause/resume; completed extraction; three result rows; statistics; flags; CSV; transcript');
    snapshot('results');

    view('models');
    await click('add-route');
    for (const [field, value] of Object.entries({model:'gemma4:26b',route:'openai/mock-model',ip:process.env.TABULAIRITY_QA_MODEL_URL || 'http://127.0.0.1:8766/v1'})) {
      const fieldElement = $('routes-table').querySelector(`[data-field="${field}"]`);
      fieldElement.value = value;
      fieldElement.dispatchEvent(new w.Event('input', { bubbles: true }));
    }
    await click('save-project');
    view('review');
    await waitFor(() => $('review-run').querySelectorAll('option').length > 0, 'review run selector');
    $('review-run').value = extraction;
    await click('supervisor-review');
    await waitFor(() => $('run-status').textContent === 'completed', 'supervisor run');
    view('review');
    await waitFor(() => $('draft-list').textContent.includes('Reviewed'), 'review summary');
    checks.push('editable routing; supervisor transport; explicit empty-review summary');
    snapshot('review');

    view('fx');
    await click('new-fx');
    $('fx-code').value = 'def trim(response, chatVars):\n    return response.strip()\n\nCHAT_FX={"trim":trim}\n';
    await click('save-fx');
    $('fx-save-name').value = 'cleaners.py';
    await submit();
    assert.equal($('test-fx-name').value, 'trim');
    $('trust-fx').checked = true;
    await click('test-fx');
    await waitFor(() => $('run-status').textContent === 'completed', 'chatFX test');
    checks.push('Python module editing, saving, explicit trust, and execution');
    const exported = await fetch(`${base}/api/projects/${id}/export`);
    assert.equal(exported.status, 200);
    fs.writeFileSync(path.join(output, 'qa-project.zip'), Buffer.from(await exported.arrayBuffer()));
    checks.push('editable project ZIP export');
    assert.deepEqual(errors, []);
    assert.deepEqual(requests.filter(r => r.status >= 400), []);
    const report = {status:'passed',environment:'JavaScript DOM integration with the real local Python backend; not a browser layout test',checks,requests:requests.length,project:id,extraction,errors};
    fs.writeFileSync(path.join(output, 'frontend-check.json'), JSON.stringify(report, null, 2));
    console.log(JSON.stringify(report, null, 2));
  } finally { dom.window.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
