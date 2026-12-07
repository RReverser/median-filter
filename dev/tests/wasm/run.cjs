// Checks the JavaScript bindings in Chromium against native results.
//
// Usage: node dev/tests/wasm/run.cjs <cases directory> [--no-relaxed-simd],
// from the repository root, after `pnpm build` and writing the cases with
// `cargo run --release --bin wasm_cases`. Chromium has relaxed SIMD, so
// `--no-relaxed-simd` makes the feature detection say it hasn't, to test the
// build without it. Needs the packages in `package.json`, and Google Chrome.
const http = require('node:http');
const fs = require('node:fs');
const path = require('node:path');
const { chromium } = require('playwright');

const root = path.resolve(__dirname, '../../..');
const cases = path.relative(root, path.resolve(process.argv[2]));
const relaxed = !process.argv.includes('--no-relaxed-simd');
const detect = '/node_modules/wasm-feature-detect/dist/esm/index.js';
const types = { '.html': 'text/html', '.js': 'text/javascript', '.wasm': 'application/wasm', '.json': 'application/json' };

// Serves the repository with cross-origin isolation, which the module's
// shared memory needs.
const server = http.createServer((request, response) => {
  const file = path.join(root, decodeURIComponent(new URL(request.url, 'http://x').pathname));
  if (!file.startsWith(root) || !fs.existsSync(file) || !fs.statSync(file).isFile()) {
    response.writeHead(404).end();
    return;
  }
  response.writeHead(200, {
    'Content-Type': types[path.extname(file)] ?? 'application/octet-stream',
    'Cross-Origin-Opener-Policy': 'same-origin',
    'Cross-Origin-Embedder-Policy': 'require-corp',
  });
  fs.createReadStream(file).pipe(response);
});

(async () => {
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  const browser = await chromium.launch({ channel: 'chrome' });
  const page = await browser.newPage();
  page.on('pageerror', (error) => console.log('page error:', error.message));
  if (!relaxed) {
    await page.route(`**${detect}`, (route) =>
      route.fulfill({
        contentType: 'text/javascript',
        body: `export * from '${detect}?real'; export const relaxedSimd = async () => false;`,
      }),
    );
  }
  // Which build the worker loads, to check the detection's choice.
  const builds = new Set();
  page.context().on('request', (request) => {
    const build = new URL(request.url()).pathname.match(/^\/(pkg|pkg-relaxed)\/median_filter\.js$/);
    if (build) builds.add(build[1]);
  });
  await page.goto(`http://127.0.0.1:${server.address().port}/dev/tests/wasm/index.html?cases=/${cases}`);
  const result = await page
    .waitForFunction(() => window.results, null, { timeout: 10 * 60 * 1000 })
    .then((handle) => handle.jsonValue());
  await browser.close();
  server.close();

  if (result.error) throw new Error(result.error);
  const expected = relaxed ? 'pkg-relaxed' : 'pkg';
  console.log(`cross-origin isolated: ${result.isolated}, ${result.threads} threads, loaded ${[...builds]}`);
  if (builds.size !== 1 || !builds.has(expected)) throw new Error(`expected only ${expected} to load`);
  let failed = 0;
  for (const { name, ok, ms } of result.results) {
    if (!ok) failed++;
    console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}${ms === null ? '' : `  ${ms.toFixed(1)} ms`}`);
  }
  if (failed) throw new Error(`${failed} of ${result.results.length} cases differ from the native results`);
})().catch((error) => {
  console.error(error.message);
  process.exit(1);
});
