const assert = require('node:assert/strict');
const { mkdirSync, readFileSync, writeFileSync } = require('node:fs');
const { createHash } = require('node:crypto');
const path = require('node:path');
const { chromium, devices } = require('playwright');

const url = process.env.CHAOSBF_URL ?? 'http://127.0.0.1:3000/';
const evidence = process.env.CHAOSBF_EVIDENCE;
const wasmPath = path.resolve(__dirname, '../www/chaosbf_wasm.wasm');
const shippedHash = createHash('sha256').update(readFileSync(wasmPath)).digest('hex');
if (evidence) mkdirSync(evidence, { recursive: true });

async function check(browser, device, label) {
  const context = await browser.newContext({ ...device, serviceWorkers: 'block' });
  const page = await context.newPage();
  const errors = [];
  const moduleHashes = [];
  page.setDefaultTimeout(10000);
  page.setDefaultNavigationTimeout(10000);
  page.on('response', async response => {
    if (response.url().endsWith('/chaosbf_wasm.wasm') && response.ok()) {
      try {
        moduleHashes.push(createHash('sha256').update(await response.body()).digest('hex'));
      } catch (error) {
        errors.push(`Could not hash served module: ${error.message}`);
      }
    }
  });
  page.on('worker', worker => worker.on('close', () => {}));
  page.on('pageerror', error => errors.push(error.message));
  await page.addInitScript(() => {
    const RealWorker = window.Worker;
    window.simMessages = [];
    window.Worker = class extends RealWorker {
      constructor(...args) {
        super(...args);
        this.addEventListener('message', ({ data }) => window.simMessages.push(data));
      }
    };
  });

  const status = text => page.waitForFunction(expected =>
    document.querySelector('#status').textContent.startsWith(expected), text);
  const field = id => page.locator('#' + id);
  const click = id => device?.hasTouch ? field(id).tap() : field(id).click();
  const step = async () => Number(await field('m_step').textContent());
  const screenshot = async name => {
    if (evidence) await page.screenshot({ path: `${evidence}/${label}-${name}.png`, fullPage: true });
  };

  let unblock;
  const pending = new Promise(resolve => { unblock = resolve; });
  await page.route('**/chaosbf_wasm.wasm', async route => {
    await pending;
    if (process.env.CHAOSBF_BLOCK_WASM === '1') await route.abort('failed');
    else await route.continue();
  });
  try {
  await page.goto(url);
  await status('Initializing');
  assert.ok(await field('btnStart').isDisabled());
  await field('seed').fill('0');
  await field('code').fill('+{');
  await field('energy').fill('8');
  await page.evaluate(() => {
    for (let i = 0; i < 10; i++) document.querySelector('#btnReset').click();
  });
  unblock();
  if (process.env.CHAOSBF_BLOCK_WASM === '1') {
    await status('Error');
    throw new Error('INTENTIONAL_FAILURE: missing module reported by worker');
  }
  await status('Ready');
  await page.waitForFunction(() => simMessages.some(m => m.type === 'frame'));
  await page.waitForTimeout(100);
  assert.ok(moduleHashes.length > 0, 'worker must load the served module');
  assert.ok(moduleHashes.every(hash => hash === shippedHash), 'served WASM differs from committed binary');
  assert.equal(await step(), 0);
  assert.equal(await field('m_branchRate').textContent(), '—');
  assert.equal(await field('m_acceptance').textContent(), '—');
  assert.deepEqual(await page.evaluate(() => simMessages.filter(m => m.type === 'frame').map(m => m.generation)), [11]);
  await screenshot('startup');

  await click('btnStart');
  await status('Halted · Energy exhausted');
  const terminal = await page.evaluate(() => {
    const frames = simMessages.filter(m => m.generation === 11 && m.type === 'frame');
    return { count: frames.length, metrics: frames.at(-1).metrics, tape: [...frames.at(-1).frame] };
  });
  assert.ok(terminal.metrics.step > 0 && terminal.metrics.step < 100);
  assert.equal(terminal.count, 2);
  await screenshot('halt');
  await page.waitForTimeout(180);
  assert.equal(await step(), terminal.metrics.step);
  assert.equal(await page.evaluate(() => simMessages.filter(m => m.generation === 11 && m.type === 'frame').length), 2);

  await click('btnReset');
  await status('Ready');
  await click('btnStart');
  await status('Halted');
  const replay = await page.evaluate(() => simMessages.filter(m => m.type === 'frame').at(-1));
  delete replay.metrics.ticksPerSecond;
  delete terminal.metrics.ticksPerSecond;
  assert.deepEqual(replay.metrics, terminal.metrics);
  assert.deepEqual([...Object.values(replay.frame)], terminal.tape);

  await field('code').fill('');
  await click('btnReset');
  await status('Halted · Empty program');
  assert.equal(await step(), 0);

  for (const preset of ['soup', 'replicator', 'critical', 'learner']) {
    const button = page.locator(`[data-preset="${preset}"]`);
    await (device?.hasTouch ? button.tap() : button.click());
    await status('Ready');
    assert.equal(await step(), 0);
    await click('btnStart');
    await status('Halted');
    assert.ok(await step() > 0);
  }

  for (const side of [1, 256, 257]) {
    await field('gridSize').fill(String(side));
    await field('code').fill('>');
    await click('btnReset');
    await status(side <= 256 ? 'Ready' : 'Error');
    if (side <= 256) assert.equal(await field('canvas').evaluate(canvas => canvas.width), side);
  }

  await field('gridSize').fill('64');
  await field('energy').fill('0');
  await field('temp').fill('0');
  await click('btnReset');
  await status('Halted · Energy exhausted');
  assert.equal(await field('m_t').textContent(), '0.00');
  assert.equal(await field('m_f').textContent(), '0.0');

  await field('code').fill('>');
  await field('energy').fill('10000000');
  await click('btnReset');
  await status('Ready');
  await click('btnStart');
  await status('Running');
  await page.waitForFunction(() => Number(document.querySelector('#m_step').textContent) >= 1000);
  await page.waitForTimeout(1500);
  assert.ok(await step() > 1000);
  assert.match(await field('activity').textContent(), /0 changed/);
  assert.match(await field('fps').textContent(), /VM ticks\/s \d+ · Render FPS \d+/);
  await screenshot('sustained');
  await click('btnStop');
  await status('Paused');
  const paused = await step();
  await page.waitForTimeout(150);
  assert.equal(await step(), paused);
  await click('btnStart');
  await page.waitForFunction(previous => Number(document.querySelector('#m_step').textContent) > previous, paused);

  await page.evaluate(() => {
    for (let i = 0; i < 10; i++) document.querySelector('#btnReset').click();
  });
  await status('Ready');
  await page.waitForTimeout(180);
  assert.equal(await step(), 0);
  const latestGeneration = await page.evaluate(() => simMessages.filter(m => m.type === 'frame').at(-1).generation);
  await page.waitForTimeout(250);
  assert.deepEqual(await page.evaluate(generation => {
    const messages = simMessages;
    const lastReset = messages.findLastIndex(m => m.type === 'frame' && m.generation === generation);
    return messages.slice(lastReset + 1).filter(m => m.generation < generation).map(m => m.generation);
  }, latestGeneration), []);
  await screenshot('reset');
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth));
  assert.deepEqual(errors, []);
  console.log(`SHA-256 ${shippedHash}`);
  console.log(`${label} Chromium ${browser.version()}: all browser checks passed, early seed-zero run halted at tick ${terminal.metrics.step}, paused at tick ${paused}`);
  } catch (error) {
    if (evidence) {
      await page.screenshot({ path: `${evidence}/${label}-failure.png`, fullPage: true }).catch(() => {});
      writeFileSync(`${evidence}/${label}-failure.json`, JSON.stringify({
        error: String(error), pageErrors: errors, moduleHashes,
      }, null, 2));
    }
    throw error;
  } finally {
    unblock();
    await context.close();
  }
}

(async () => {
  const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_BIN, timeout: 15000 });
  console.log(`Node ${process.version}; Playwright ${require('playwright/package.json').version}; Chromium ${browser.version()}; committed module SHA-256 ${shippedHash}`);
  try {
    await check(browser, { viewport: { width: 1280, height: 900 } }, 'desktop');
    await check(browser, devices['iPhone 13'], 'iphone-13-emulation');
  } finally {
    await browser.close();
  }
})().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
