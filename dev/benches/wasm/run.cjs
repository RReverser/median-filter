// Times the JavaScript bindings in Chromium: `percentileFilter` at the
// median, with relaxed SIMD and without.
//
// Usage: node dev/benches/wasm/run.cjs <output.json>, from the repository
// root, after `pnpm build`. Writes the median milliseconds per run on
// `dev/examples/rincon.png`, as RGBA `ImageData`, at each radius. Needs the
// packages in `package.json`, and Google Chrome.
const http = require('node:http');
const fs = require('node:fs');
const path = require('node:path');
const { chromium } = require('playwright');

const radii = [3, 5, 10, 25, 50, 100];
const runs = 11;
// Chart series names, and the filter and build each times.
const series = {
  relaxed: 'percentileFilter:relaxed',
  simd128: 'percentileFilter:simd128',
};
const root = path.resolve(__dirname, '../../..');
const types = { '.html': 'text/html', '.js': 'text/javascript', '.wasm': 'application/wasm', '.png': 'image/png' };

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
  const query = `radii=${radii}&runs=${runs}&series=${Object.values(series)}`;
  await page.goto(`http://127.0.0.1:${server.address().port}/dev/benches/wasm/index.html?${query}`);
  const result = await page
    .waitForFunction(() => window.results, null, { timeout: 60 * 60 * 1000, polling: 1000 })
    .then((handle) => handle.jsonValue());
  await browser.close();
  server.close();
  if (result.error) throw new Error(result.error);
  console.log(`${result.threads} threads`);
  const times = {};
  for (const [name, key] of Object.entries(series)) {
    times[name] = result.results[key];
    console.log(`${key}: ${times[name].map((t, i) => `r=${radii[i]} ${t.toFixed(1)} ms`).join(', ')}`);
  }
  fs.writeFileSync(process.argv[2], JSON.stringify({ radii, panels: { 'RGBA ImageData': times } }, null, 2) + '\n');
})().catch((error) => {
  console.error(error.message);
  process.exit(1);
});
